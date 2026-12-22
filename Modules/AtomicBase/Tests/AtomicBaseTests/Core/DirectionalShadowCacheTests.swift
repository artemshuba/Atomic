import XCTest
@testable import AtomicBase

/// The directional cascades keep their texels while the camera moves: windows on a world-fixed grid
/// stored wrapped (``DirectionalShadowWindow``), a planner that redraws only what it cannot vouch for
/// (``DirectionalShadowCache``), and a picture that stays what drawing every cascade whole produced.
final class DirectionalShadowCacheTests: XCTestCase {
    private typealias GridRect = DirectionalShadowWindow.GridRect

    private let sunDirection = Vector3(-0.4, -0.8, -0.3)

    private func window(origin: SIMD2<Int>, anchor: SIMD2<Int>? = nil, size: Int = 8) -> DirectionalShadowWindow {
        DirectionalShadowWindow(lightDirection: DirectionalShadowFitting.sanitizedDirection(sunDirection),
                                unitsPerTexel: 0.5, mapSize: size, origin: origin, depthRange: -40...60,
                                anchor: anchor)
    }

    private func box(_ x: Float, _ y: Float, _ z: Float, size: Float = 1) -> AxisAlignedBoundingBox {
        AxisAlignedBoundingBox(min: Vector3(x, y, z), max: Vector3(x + size, y + size, z + size))
    }

    // MARK: - Windows

    func testAnUnwrappedWindowIsOneRectangleAtTheTexturesCorner() {
        let window = window(origin: SIMD2(13, -5))
        XCTAssertEqual(window.textureRects(of: window.gridRect),
                       [.init(grid: window.gridRect, x: 0, y: 0)])
        XCTAssertEqual(window.wrapOffset, .zero)
    }

    func testAWrappedWindowCoversEveryTexelOnceWhereTheTorusPutsIt() {
        let size = 8
        let window = window(origin: SIMD2(13, -5), anchor: SIMD2(0, 0), size: size)
        let pieces = window.textureRects(of: window.gridRect)
        XCTAssertEqual(pieces.count, 4)
        var covered = [Int](repeating: 0, count: size * size)

        for piece in pieces {
            for (rowOffset, row) in piece.grid.rows.reversed().enumerated() {
                for (columnOffset, column) in piece.grid.columns.enumerated() {
                    let x = piece.x + columnOffset, y = piece.y + rowOffset
                    covered[y * size + x] += 1
                    XCTAssertEqual(x, ((column % size) + size) % size)
                    XCTAssertEqual(y, ((-1 - row) % size + size) % size)
                }
            }
        }
        XCTAssertEqual(covered, [Int](repeating: 1, count: size * size))
    }

    /// The shader's lookup (window uv plus the wrap offset, repeating) and the draw of each piece put a
    /// world point on the same texel.
    func testTheShadersLookupFindsTheTexelThePieceWasDrawnInto() {
        let size = 8
        let window = window(origin: SIMD2(13, -5), anchor: SIMD2(2, 7), size: size)
        let points = [Vector3(8, 1, -2), Vector3(5.3, 4.2, 1.1), Vector3(9.9, 0.2, 3.7)]

        for point in points {
            let clip = window.viewProjection * Vector4(point.x, point.y, point.z, 1)
            guard abs(clip.x) < 1, abs(clip.y) < 1 else { continue }
            var uv = SIMD2<Float>(clip.x * 0.5 + 0.5, 0.5 - clip.y * 0.5) + window.wrapOffset
            uv -= uv.rounded(.down)
            let sampled = SIMD2<Int>(Int(uv.x * Float(size)), Int(uv.y * Float(size)))

            let drawn = window.textureRects(of: window.gridRect).compactMap { piece -> SIMD2<Int>? in
                let p = window.viewProjection(of: piece.grid) * Vector4(point.x, point.y, point.z, 1)
                guard abs(p.x) < 1, abs(p.y) < 1 else { return nil }
                return SIMD2(piece.x + Int((p.x * 0.5 + 0.5) * Float(piece.width)),
                             piece.y + Int((0.5 - p.y * 0.5) * Float(piece.height)))
            }
            XCTAssertEqual(drawn, [sampled], "point \(point)")
        }
    }

    func testABoxsFootprintIsTheTexelsUnderItsShadowWithAMargin() {
        let window = window(origin: SIMD2(-100, -100), size: 256)
        let footprint = window.gridRect(covering: box(2, 0, 3, size: 2))
        XCTAssertFalse(footprint.isEmpty)
        let view = window.view
        for corner in box(2, 0, 3, size: 2).corners {
            let p = view * Vector4(corner.x, corner.y, corner.z, 1)
            XCTAssertTrue(footprint.columns.contains(Int((p.x / 0.5).rounded(.down))))
            XCTAssertTrue(footprint.rows.contains(Int((p.y / 0.5).rounded(.down))))
        }
        XCTAssertTrue(window.gridRect(covering: box(5000, 0, 0)).isEmpty, "a box off the window has no footprint")
    }

    // MARK: - Fitting

    func testWrappedCascadesKeepTheirGridAndAnchorWhileTheCameraPans() throws {
        let casters = AxisAlignedBoundingBox(min: Vector3(-60, 0, -60), max: Vector3(60, 12, 60))
        var history = DirectionalShadowFitting.CascadeHistory()
        var windows: [[DirectionalShadowWindow]] = []

        for step in 0..<6 {
            let eye = Vector3(Float(step) * 0.7, 2, 10)
            let view = Matrix4x4.lookAt(eye: eye, target: eye + Vector3(0, -0.2, -1), up: Vector3(0, 1, 0))
            let projection = Matrix4x4.perspective(fovY: 1.0, aspect: 1.5, near: 0.1, far: 200)
            let layout = DirectionalShadowFitting.fitCascades(
                inverseViewProjection: (projection * view).inverse, cameraNear: 0.1, cameraFar: 200, reach: 80,
                casterBounds: casters, lightDirection: sunDirection, mapSize: 1024, count: 3, lambda: 0.5,
                wraps: true, history: &history)
            windows.append(layout.windows)
        }

        let first = windows[0], last = try XCTUnwrap(windows.last)
        XCTAssertEqual(first.count, 3)
        for cascade in 0..<3 {
            XCTAssertTrue(first[cascade].sharesTexels(with: last[cascade]), "cascade \(cascade) kept its grid")
            XCTAssertEqual(first[cascade].anchor, first[cascade].origin)
        }
        XCTAssertNotEqual(first[0].origin, last[0].origin, "the near cascade's window moved with the camera")
    }

    func testDepthRangesKeepTheirValueWhileTheNeededOneFits() {
        let kept = DirectionalShadowFitting.stableDepthRange(0...10, previous: nil)
        XCTAssertEqual(kept, -2.5...12.5)
        XCTAssertEqual(DirectionalShadowFitting.stableDepthRange(1...11, previous: kept), kept)
        XCTAssertNotEqual(DirectionalShadowFitting.stableDepthRange(1...14, previous: kept), kept)
        XCTAssertNotEqual(DirectionalShadowFitting.stableDepthRange(0...1, previous: kept), kept,
                          "a range far larger than needed re-fits smaller")
    }

    // MARK: - Planning

    func testAStillWindowOverStillCastersDrawsNothing() {
        var cache = DirectionalShadowCache()
        let window = window(origin: SIMD2(0, 0), size: 64)
        let casters = [DirectionalShadowCache.Caster(key: 1, signature: 7, bounds: box(0, 0, 0))]

        let first = cache.plan(windows: [window], casters: casters, clipPlane: .zero, reuses: true)
        XCTAssertEqual(first, [[window.gridRect]])
        let second = cache.plan(windows: [window], casters: casters, clipPlane: .zero, reuses: true)
        XCTAssertEqual(second, [[]])
    }

    func testAPanningWindowDrawsTheStripsItNewlyCovers() {
        var cache = DirectionalShadowCache()
        let start = window(origin: SIMD2(0, 0), size: 64)
        var moved = start
        moved.origin = SIMD2(3, -2)

        _ = cache.plan(windows: [start], casters: [], clipPlane: .zero, reuses: true)
        let rects = cache.plan(windows: [moved], casters: [], clipPlane: .zero, reuses: true)[0]
        XCTAssertEqual(Set(rects.map { "\($0)" }), Set([
            GridRect(columns: 64..<67, rows: -2..<62),
            GridRect(columns: 3..<64, rows: -2..<0)
        ].map { "\($0)" }))
        XCTAssertEqual(rects.reduce(0) { $0 + $1.texelCount }, 3 * 64 + 61 * 2)
    }

    func testAChangedCasterRedrawsItsOldAndNewFootprints() {
        var cache = DirectionalShadowCache()
        let window = window(origin: SIMD2(-64, -64), size: 128)
        let before = [DirectionalShadowCache.Caster(key: 1, signature: 1, bounds: box(0, 0, 0)),
                      DirectionalShadowCache.Caster(key: 2, signature: 1, bounds: box(10, 0, 0))]
        var after = before
        after[1] = DirectionalShadowCache.Caster(key: 2, signature: 2, bounds: box(12, 0, 0))

        _ = cache.plan(windows: [window], casters: before, clipPlane: .zero, reuses: true)
        let rects = cache.plan(windows: [window], casters: after, clipPlane: .zero, reuses: true)[0]
        let expected = window.gridRect(covering: box(10, 0, 0)).bounds(with: window.gridRect(covering: box(12, 0, 0)))
        XCTAssertFalse(rects.isEmpty)
        XCTAssertTrue(rects.allSatisfy { !$0.intersection(expected).isEmpty })
        XCTAssertLessThan(rects.reduce(0) { $0 + $1.texelCount }, window.gridRect.texelCount / 20)
    }

    func testWhatTheCacheCannotVouchForDrawsWhole() {
        let window = window(origin: SIMD2(0, 0), size: 64)
        let caster = DirectionalShadowCache.Caster(key: 1, signature: 1, bounds: box(0, 0, 0))
        func replan(_ change: (inout DirectionalShadowCache) -> [[GridRect]]) -> [[GridRect]] {
            var cache = DirectionalShadowCache()
            _ = cache.plan(windows: [window], casters: [caster], clipPlane: .zero, reuses: true)
            return change(&cache)
        }

        XCTAssertEqual(replan { $0.plan(windows: [window], casters: [caster], clipPlane: SIMD4(0, 1, 0, 0), reuses: true) },
                       [[window.gridRect]], "a new section cut")
        XCTAssertEqual(replan { $0.plan(windows: [window], casters: [caster], clipPlane: .zero, reuses: false) },
                       [[window.gridRect]], "reuse off")
        let unbounded = DirectionalShadowCache.Caster(key: 1, signature: 2, bounds: nil)
        XCTAssertEqual(replan { $0.plan(windows: [window], casters: [unbounded], clipPlane: .zero, reuses: true) },
                       [[window.gridRect]], "a changed caster without bounds")
        var deeper = window
        deeper.depthRange = -41...60
        XCTAssertEqual(replan { $0.plan(windows: [deeper], casters: [caster], clipPlane: .zero, reuses: true) },
                       [[deeper.gridRect]], "a new depth range")
        XCTAssertEqual(replan { cache in
            cache.invalidate(cascade: 0)
            return cache.plan(windows: [window], casters: [caster], clipPlane: .zero, reuses: true)
        }, [[window.gridRect]], "a slice that was not drawn")
    }

    func testCasterChangesListAppearingGoingAndChangedCasters() {
        let a = DirectionalShadowCache.Caster(key: 1, signature: 1, bounds: box(0, 0, 0))
        let b = DirectionalShadowCache.Caster(key: 2, signature: 1, bounds: box(5, 0, 0))
        let c = DirectionalShadowCache.Caster(key: 3, signature: 1, bounds: box(9, 0, 0))
        var bMoved = b
        bMoved.signature = 9
        bMoved.bounds = box(6, 0, 0)

        XCTAssertEqual(DirectionalShadowCache.changes(from: [a, b], to: [a, b]), .none)
        let changes = DirectionalShadowCache.changes(from: [a, b], to: [bMoved, c])
        XCTAssertFalse(changes.isUnbounded)
        XCTAssertEqual(Set(changes.bounds.map { "\($0)" }),
                       Set([box(0, 0, 0), box(5, 0, 0), box(6, 0, 0), box(9, 0, 0)].map { "\($0)" }))
    }

    /// A scene built again draws the same things from new nodes: only what differs is drawn again.
    func testCastersThatComeBackUnderNewKeysAreNoChange() {
        let before = (0..<4).map {
            DirectionalShadowCache.Caster(key: UInt64($0), signature: $0 / 2, bounds: box(Float($0) * 5, 0, 0))
        }
        var after = before
        for index in after.indices {
            after[index].key += 100
        }
        XCTAssertEqual(DirectionalShadowCache.changes(from: before, to: after), .none)

        after[3].bounds = box(40, 0, 0)
        let changes = DirectionalShadowCache.changes(from: before, to: after)
        XCTAssertEqual(Set(changes.bounds.map { "\($0)" }), Set([box(15, 0, 0), box(40, 0, 0)].map { "\($0)" }))
        XCTAssertFalse(DirectionalShadowCache.changes(from: before, to: Array(after.dropLast())).bounds.isEmpty)
    }

    /// Thousands of casters change at once when a host builds another scene: joining them must not hold up a frame.
    func testMergingManyRectanglesStaysCheapAndCoversThemAll() {
        let rects = (0..<4000).map { index in
            let column = index % 80 * 7, row = index / 80 * 9
            return GridRect(columns: column..<(column + 2), rows: row..<(row + 3))
        }
        let start = ContinuousClock.now
        let merged = DirectionalShadowCache.merged(rects)
        XCTAssertLessThan(ContinuousClock.now - start, .milliseconds(200))
        XCTAssertLessThanOrEqual(merged.count, DirectionalShadowCache.maxRectsPerCascade)
        XCTAssertTrue(rects.allSatisfy { rect in merged.contains { $0.intersection(rect) == rect } })
    }

    func testMergingJoinsOnlyRectanglesThatCostNoMoreTogether() {
        let strip = GridRect(columns: 0..<4, rows: 0..<64)
        let band = GridRect(columns: 4..<64, rows: 0..<3)
        XCTAssertEqual(DirectionalShadowCache.merged([strip, band]).count, 2, "an L of strips stays two")
        let overlapping = GridRect(columns: 2..<6, rows: 0..<64)
        XCTAssertEqual(DirectionalShadowCache.merged([strip, overlapping]), [GridRect(columns: 0..<6, rows: 0..<64)])
        let scattered = (0..<20).map { GridRect(columns: $0 * 10..<($0 * 10 + 1), rows: 0..<1) }
        XCTAssertEqual(DirectionalShadowCache.merged(scattered).count, 1, "too many rectangles join into their bounds")
    }
}

/// A camera panning over a field of casters: cascades that keep their texels draw a fraction of the
/// map and show the picture drawing every cascade whole shows.
@MainActor
final class DirectionalShadowCacheRenderTests: XCTestCase {
    private func makeScene(post: Mesh = Primitives.cube(size: 1)) -> (Scene, Node) {
        let scene = Scene(environment: SceneEnvironment(
            background: .color(Vector3(0.4, 0.5, 0.6), colorEncoding: .linear),
            ambientLight: .color(Vector3(0.12, 0.12, 0.14))
        ))
        let camera = scene.addCamera(position: Vector3(0, 6, 8), lookAt: Vector3(0, 0, -12), fov: 60,
                                     near: 0.1, far: 120)
        let sun = scene.addLight(name: "Sun", type: .directional, color: Vector3(1, 0.95, 0.9), intensity: 3,
                                 castsShadows: true, position: Vector3(30, 40, 10))
        sun.lookAt(target: .zero)
        scene.addMesh(name: "Ground", mesh: Primitives.plane(width: 240, depth: 240),
                      material: BasicMaterial(color: Vector3(0.5, 0.55, 0.5)), castsShadows: false)
        let material = BasicMaterial(color: Vector3(0.7, 0.4, 0.25), roughness: 0.7)
        for x in stride(from: -40, through: 40, by: 5) {
            for z in stride(from: -60, through: 10, by: 5) {
                let node = scene.addMesh(name: "Post", mesh: post, material: material)
                node.position = Vector3(Float(x), 1.5, Float(z))
                node.scale = Vector3(0.6, 3, 0.6)
            }
        }
        return (scene, camera)
    }

    /// A host that builds its scene again after an edit hands over new nodes with the meshes it had: the maps keep
    /// what they hold but where the edit was, and show it.
    func testASceneBuiltAgainDrawsOnlyWhatChangedAndTheSamePicture() async throws {
        let size = CGSize(width: 192, height: 128)
        let post = Primitives.cube(size: 1)
        let cached = try MetalRenderer()
        cached.stillsReuseCascadeTexels = true
        let (before, firstCamera) = makeScene(post: post)
        _ = await cached.renderImage(scene: before, camera: firstCamera, size: size, supersampleFactor: 1)

        let (after, camera) = makeScene(post: post)
        let moved = try XCTUnwrap(after.root.children.first {
            $0.name == "Post" && $0.position.x == 0 && $0.position.z == -5
        })
        moved.position.x += 1.5
        let keptImage = await cached.renderImage(scene: after, camera: camera, size: size, supersampleFactor: 1)
        let stats = cached.lastOffscreenRasterStats
        let wholeImage = await (try MetalRenderer()).renderImage(scene: after, camera: camera, size: size,
                                                                 supersampleFactor: 1)

        let kept = try XCTUnwrap(keptImage), whole = try XCTUnwrap(wholeImage)
        let differing = zip(kept.rgba8Pixels, whole.rgba8Pixels).filter { abs(Int($0) - Int($1)) > 2 }.count
        XCTAssertLessThanOrEqual(differing, kept.rgba8Pixels.count / 1000)
        let mapSize = cached.shadowSettings.mapSize
        let drawn = Double(stats.shadowCascadeDrawnTexelCount)
            / Double(mapSize * mapSize * cached.activeDirectionalCascades.count)
        XCTAssertGreaterThan(drawn, 0)
        XCTAssertLessThan(drawn, 0.25)
    }

    func testAPanningCameraDrawsAFractionOfTheMapsAndTheSamePicture() async throws {
        let size = CGSize(width: 192, height: 128)
        let (scene, camera) = makeScene()
        let cached = try MetalRenderer()
        cached.stillsReuseCascadeTexels = true
        let fresh = try MetalRenderer()
        var drawnFractions: [Double] = []

        for step in 0..<5 {
            camera.position = Vector3(Float(step) * 0.4, 6, 8 - Float(step) * 0.3)
            let keptImage = await cached.renderImage(scene: scene, camera: camera, size: size, supersampleFactor: 1)
            let stats = cached.lastOffscreenRasterStats
            let wholeImage = await fresh.renderImage(scene: scene, camera: camera, size: size, supersampleFactor: 1)
            let kept = try XCTUnwrap(keptImage), whole = try XCTUnwrap(wholeImage)
            let mapSize = cached.shadowSettings.mapSize
            let allTexels = Double(mapSize * mapSize * cached.activeDirectionalCascades.count)
            drawnFractions.append(Double(stats.shadowCascadeDrawnTexelCount) / allTexels)

            let differing = zip(kept.rgba8Pixels, whole.rgba8Pixels).filter { abs(Int($0) - Int($1)) > 2 }.count
            XCTAssertLessThanOrEqual(differing, kept.rgba8Pixels.count / 1000,
                                     "step \(step): kept cascades must show what whole ones show")
        }

        XCTAssertEqual(drawnFractions[0], 1, accuracy: 1e-9, "the first frame draws every cascade whole")
        for fraction in drawnFractions.dropFirst() {
            XCTAssertLessThan(fraction, 0.25, "a panning frame draws only the newly covered strips: \(drawnFractions)")
        }
    }
}

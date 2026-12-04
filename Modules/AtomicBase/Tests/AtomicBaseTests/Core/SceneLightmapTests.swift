import Metal
import simd
import XCTest
@testable import AtomicBase

/// The scene lightmap (`RendererLightmapSettings`): indirect light baked into the walls, floor and ceiling
/// by ray tracing, carrying the sun's bounce and the sky through openings without leaking through walls.
///
/// The room of `ProbeVolumeTests`: 4 × 4 × 2.5 m, 20 cm thick walls, a red floor, white walls and ceiling,
/// the sun through a window in the east wall onto the floor. Sky occlusion takes the ambient out of the
/// room, so without the lightmap the ceiling — which no direct light reaches — stays black. Every box is
/// built in world metres and carries lightmap charts.
@MainActor
final class SceneLightmapTests: XCTestCase {
    private static let imageSize = CGSize(width: 48, height: 48)
    /// Few samples keep the tests quick; the bounce is already there after the warm-up.
    private static let samplesPerTexel = 16
    /// Coarse texels keep the atlas small.
    private static let texelSize: Float = 0.1
    /// The sheltered scale the exposure test sets: 1.5 EV.
    private static let shelteredScale: Float = 2.83
    /// A sun and a lamp this bright keep the ceiling below white at that scale, so it shows.
    private static let dimSunIntensity: Float = 0.6
    private static let dimLampIntensity: Float = 0.5
    /// Triangles of a cube: two to each of its six faces.
    private static let cubeTriangles = 12

    override func setUp() async throws {
        guard MTLCreateSystemDefaultDevice()?.supportsRaytracing == true else {
            throw XCTSkip("The lightmap bake traces through hardware ray tracing.")
        }
    }

    // MARK: - Light

    func testTheSunsBounceLightsTheCeilingInTheFloorsColour() async throws {
        let without = try await renderCeiling(lightmap: false, window: true)
        let with = try await renderCeiling(lightmap: true, window: true)

        XCTAssertLessThan(without.red, 4, "without the lightmap nothing reaches the ceiling")
        XCTAssertGreaterThan(with.red, 20, "the sunlit floor lights the ceiling")
        XCTAssertGreaterThan(with.red, with.green * 1.3, "the bounce takes the red floor's colour")
    }

    func testLightDoesNotLeakIntoAClosedRoom() async throws {
        let open = try await renderCeiling(lightmap: true, window: true)
        let closed = try await renderCeiling(lightmap: true, window: false)

        XCTAssertLessThan(closed.red, open.red * 0.1, "light outside the walls must not reach the room")
    }

    func testTheBakeStopsOnceSettledAndRestartsWhenTheSunMoves() async throws {
        let renderer = try makeRenderer(lightmap: true)
        let (scene, camera, sun) = makeRoom(window: true)

        _ = await renderer.renderImage(scene: scene, camera: camera, size: Self.imageSize, supersampleFactor: 1)
        let settled = renderer.lightmapSweepCountForTesting
        _ = await renderer.renderImage(scene: scene, camera: camera, size: Self.imageSize, supersampleFactor: 1)
        let unchanged = renderer.lightmapSweepCountForTesting
        sun.lookAt(target: sun.position + Vector3(-1, -1.2, 0.3))
        _ = await renderer.renderImage(scene: scene, camera: camera, size: Self.imageSize, supersampleFactor: 1)

        XCTAssertGreaterThanOrEqual(settled, Self.samplesPerTexel, "a still runs the whole bake before it shades")
        XCTAssertEqual(unchanged, settled, "a settled lightmap costs no sweeps")
        XCTAssertGreaterThan(renderer.lightmapSweepCountForTesting, settled, "a new sun restarts the bake")
    }

    /// A host that builds its scene again makes the same walls as new meshes: they keep their place in the
    /// atlas and their light, and only a wall that changed lays the atlas out again.
    func testTheSameShellBuiltAgainKeepsItsLayout() async throws {
        let renderer = try makeRenderer(lightmap: true)
        let (first, firstCamera, _) = makeRoom(window: true)
        _ = try await renderCeiling(renderer: renderer, scene: first, camera: firstCamera)
        let layouts = renderer.lightmapLayoutCountForTesting

        let (rebuilt, camera, _) = makeRoom(window: true)
        let kept = try await renderCeiling(renderer: renderer, scene: rebuilt, camera: camera)
        let keptLayouts = renderer.lightmapLayoutCountForTesting
        let (edited, editedCamera, _) = makeRoom(window: false)
        _ = try await renderCeiling(renderer: renderer, scene: edited, camera: editedCamera)

        XCTAssertEqual(keptLayouts, layouts, "the same walls as new meshes keep the layout")
        XCTAssertGreaterThan(kept.red, 20, "and their light")
        XCTAssertGreaterThan(renderer.lightmapLayoutCountForTesting, keptLayouts, "a changed wall lays it out again")
    }

    /// An editor hover gives a piece of furniture its own brightened material: that must not restart the bake.
    func testGivingFurnitureItsOwnMaterialDoesNotRestartTheBake() async throws {
        let renderer = try makeRenderer(lightmap: true)
        let (scene, camera, _) = makeRoom(window: true)
        let chair = scene.addMesh(name: "Chair", mesh: Primitives.cube(size: 0.5), material: Self.white,
                                  position: Vector3(0, 0.25, 0))
        _ = await renderer.renderImage(scene: scene, camera: camera, size: Self.imageSize, supersampleFactor: 1)
        let settled = renderer.lightmapSweepCountForTesting

        chair.getComponent(MeshComponent.self)?.material = BasicMaterial(
            color: Vector3(0.95, 0.95, 0.95), colorEncoding: .linear, specularStrength: 0.12, roughness: 0.9)
        _ = await renderer.renderImage(scene: scene, camera: camera, size: Self.imageSize, supersampleFactor: 1)

        XCTAssertEqual(renderer.lightmapSweepCountForTesting, settled, "a material swap alone costs no sweeps")
    }

    /// A host whose interior exposure stands for the daylight scales the lamps' layers apart: under a roof
    /// a lamp's bounce keeps its own scale while the sky and the sun take the exposure.
    func testUnderARoofTheLampsKeepTheirOwnScale() async throws {
        func ceiling(window: Bool, lamp: Bool, sheltered: Float, lamps: Float?) async throws -> Float {
            let renderer = try makeRenderer(lightmap: true, shelteredIntensity: sheltered,
                                            shelteredLampIntensity: lamps)
            let (scene, camera, sun) = makeRoom(window: window)
            sun.getComponent(LightComponent.self)?.intensity = Self.dimSunIntensity
            if lamp {
                scene.addLight(name: "Lamp", type: .point, intensity: Self.dimLampIntensity, range: 6,
                               castsShadows: true, position: Vector3(0, 0.6, 0))
            }
            return try await renderCeiling(renderer: renderer, scene: scene, camera: camera).green
        }

        let lampPlain = try await ceiling(window: false, lamp: true, sheltered: 1, lamps: nil)
        let lampApart = try await ceiling(window: false, lamp: true, sheltered: Self.shelteredScale, lamps: 1)
        let lampAlike = try await ceiling(window: false, lamp: true, sheltered: Self.shelteredScale, lamps: nil)
        let sunPlain = try await ceiling(window: true, lamp: false, sheltered: 1, lamps: nil)
        let sunApart = try await ceiling(window: true, lamp: false, sheltered: Self.shelteredScale, lamps: 1)

        XCTAssertGreaterThan(lampPlain, 8, "the lamp's bounce lights the ceiling")
        XCTAssertEqual(lampApart, lampPlain, accuracy: 2, "the lamps keep their own scale")
        // The lamp also lights the ceiling directly, which no lightmap scale touches.
        XCTAssertGreaterThan(lampAlike, lampPlain + 15, "without one they take the sheltered scale")
        XCTAssertGreaterThan(sunApart, sunPlain * 1.5, "the sun's bounce takes the sheltered scale")
    }

    // MARK: - Layers

    /// The environment's and the sun's layers hold the daylight; a lamp's layer is masked apart.
    func testTheLampsLayersAreMaskedApartFromTheDaylight() {
        var layers = LightmapLayers(count: 4)
        let sun = RenderLight(type: .directional, position: .zero, direction: Vector3(0, -1, 0),
                              color: Vector3(1, 1, 1), intensity: 3, range: 10)
        let lamp = RenderLight(type: .point, position: Vector3(0, 1, 0), direction: Vector3(0, -1, 0),
                               color: Vector3(1, 1, 1), intensity: 2, range: 5)
        _ = layers.assign(lights: [lamp, sun])

        XCTAssertEqual(layers.lampMask, 0b100, "the sun takes layer 1, the lamp layer 2")
    }

    /// Each light has a layer of its own, shown at its colour and intensity: dimming, recolouring or
    /// switching a lamp off and on again is a new weight, not a bake.
    func testALampDimmedRecolouredOrSwitchedOffCostsNoSweeps() async throws {
        let renderer = try makeRenderer(lightmap: true)
        let (scene, camera, _) = makeRoom(window: false)
        let lamp = scene.addLight(name: "Lamp", type: .point, intensity: 2, range: 6, castsShadows: true,
                                  position: Vector3(0, 0.6, 0))
        let light = try XCTUnwrap(lamp.getComponent(LightComponent.self))
        let full = try await renderCeiling(renderer: renderer, scene: scene, camera: camera)
        let settled = renderer.lightmapSweepCountForTesting

        light.intensity = 1
        let dimmed = try await renderCeiling(renderer: renderer, scene: scene, camera: camera)
        light.color = Vector3(1, 0.2, 0.2)
        let red = try await renderCeiling(renderer: renderer, scene: scene, camera: camera)
        lamp.removeFromParent()
        let off = try await renderCeiling(renderer: renderer, scene: scene, camera: camera)
        scene.root.addChild(lamp)
        let on = try await renderCeiling(renderer: renderer, scene: scene, camera: camera)

        XCTAssertGreaterThan(full.green, 20, "the lamp's bounce lights the ceiling")
        XCTAssertLessThan(dimmed.green, full.green * 0.85, "half the lamp is a darker ceiling")
        XCTAssertGreaterThan(red.red, red.green * 2, "a red lamp bounces red")
        XCTAssertLessThan(off.green, 4, "no lamp, no light in the closed room")
        XCTAssertEqual(on.red, red.red, accuracy: 2, "the lamp comes back as it was")
        XCTAssertEqual(renderer.lightmapSweepCountForTesting, settled, "weights alone cost no sweeps")
    }

    /// A lamp's bulbs share one layer, so a lamp of two bulbs dimmed as a whole costs no sweeps even when
    /// the layers leave room for one lamp only (the environment's, the sun's and one more).
    /// A picture taken while editing draws with what the lightmap holds and leaves its bake to the frames; a
    /// still a person asks for settles it first.
    func testAStillCanLeaveTheBakeToTheFrames() async throws {
        let renderer = try makeRenderer(lightmap: true)
        let (scene, camera, _) = makeRoom(window: true)

        let quick = await renderer.renderImage(scene: scene, camera: camera, size: Self.imageSize,
                                               options: RenderImageOptions(settlesGatheredLight: false))
        XCTAssertNotNil(quick)
        XCTAssertEqual(renderer.lightmapSweepCountForTesting, 0, "the quick picture bakes nothing")

        _ = await renderer.renderImage(scene: scene, camera: camera, size: Self.imageSize, options: RenderImageOptions())
        XCTAssertGreaterThan(renderer.lightmapSweepCountForTesting, 0, "a still settles the bake")
    }

    /// A lamp's shade takes a new material at each step of its brightness. While the lamp's layer bakes, only the
    /// shade's triangles are packed again for the traced scene, not the room's.
    func testANewMaterialOnOneObjectPacksOnlyItsTriangles() async throws {
        let renderer = try makeRenderer(lightmap: true)
        let (scene, camera, _) = makeRoom(window: false)
        let lamp = scene.addLight(name: "Lamp", type: .point, intensity: 2, range: 6, castsShadows: true,
                                  position: Vector3(0, 0.6, 0))
        let shade = scene.addMesh(name: "Shade", mesh: Primitives.cube(size: 0.3), material: Self.white,
                                  position: Vector3(0, 0.6, 0.6))
        _ = try await renderCeiling(renderer: renderer, scene: scene, camera: camera)
        let packed = renderer.lightmapPackedTriangleCountForTesting
        let sweeps = renderer.lightmapSweepCountForTesting

        shade.getComponent(MeshComponent.self)?.material = BasicMaterial(
            color: Vector3(0.9, 0.8, 0.6), colorEncoding: .linear, specularStrength: 0.1, roughness: 0.8)
        lamp.position = Vector3(0.4, 0.6, 0)
        _ = try await renderCeiling(renderer: renderer, scene: scene, camera: camera)

        XCTAssertGreaterThan(packed, Self.cubeTriangles, "the first bake packs the whole room")
        XCTAssertGreaterThan(renderer.lightmapSweepCountForTesting, sweeps, "the moved lamp's layer bakes again")
        XCTAssertEqual(renderer.lightmapPackedTriangleCountForTesting - packed, Self.cubeTriangles,
                       "only the shade is packed again")
    }

    func testTheBulbsOfOneLampShareALayer() async throws {
        let renderer = try makeRenderer(lightmap: true, maxLayers: 3)
        let (scene, camera, _) = makeRoom(window: false)
        let bulbs = [Vector3(-0.15, 0.6, 0), Vector3(0.15, 0.6, 0)].map { position in
            scene.addLight(name: "Bulb", type: .point, intensity: 1, range: 6, position: position)
        }
        let lit = try await renderCeiling(renderer: renderer, scene: scene, camera: camera)
        let settled = renderer.lightmapSweepCountForTesting

        for bulb in bulbs {
            bulb.getComponent(LightComponent.self)?.intensity = 0.5
        }
        let dimmed = try await renderCeiling(renderer: renderer, scene: scene, camera: camera)

        XCTAssertLessThan(dimmed.green, lit.green * 0.85, "the dimmed lamp lights the ceiling less")
        XCTAssertEqual(renderer.lightmapSweepCountForTesting, settled, "one weight for the lamp, no sweeps")
    }

    /// With more lights than layers the last layer holds the rest at their own colours, so a change to one
    /// of them bakes that layer again.
    func testALampBeyondTheLayersBakesAgainWhenDimmed() async throws {
        let renderer = try makeRenderer(lightmap: true, maxLayers: 2)
        let (scene, camera, _) = makeRoom(window: false)
        scene.addLight(name: "Lamp A", type: .point, intensity: 2, range: 6, position: Vector3(-1.2, 0.6, 0))
        let second = scene.addLight(name: "Lamp B", type: .point, intensity: 2, range: 6,
                                    position: Vector3(1.2, 0.6, 0))
        _ = try await renderCeiling(renderer: renderer, scene: scene, camera: camera)
        let settled = renderer.lightmapSweepCountForTesting

        second.getComponent(LightComponent.self)?.intensity = 1
        _ = try await renderCeiling(renderer: renderer, scene: scene, camera: camera)

        XCTAssertGreaterThan(renderer.lightmapSweepCountForTesting, settled, "a grouped lamp re-bakes its group")
    }

    // MARK: - Charts and layout

    func testChartsLayEachFaceFlatAtItsSizeWithoutOverlap() throws {
        let mesh = Self.box(size: Vector3(2, 1, 0.5)).withLightmapCharts(gap: 0.1)

        XCTAssertTrue(mesh.isLightmapped)
        var charts: [(lower: SIMD2<Float>, upper: SIMD2<Float>)] = []
        var index = 0
        while index + 2 < mesh.indices.count {
            let corners = (0..<3).map { mesh.vertices[Int(mesh.indices[index + $0])] }
            let uv = corners.map { SIMD2<Float>($0.uv1.x, $0.uv1.y) }
            let world = corners.map { SIMD3<Float>($0.position.x, $0.position.y, $0.position.z) }
            let flatArea = abs((uv[1] - uv[0]).x * (uv[2] - uv[0]).y - (uv[1] - uv[0]).y * (uv[2] - uv[0]).x) / 2
            let worldArea = simd_length(simd_cross(world[1] - world[0], world[2] - world[0])) / 2
            XCTAssertEqual(flatArea, worldArea, accuracy: 1e-4, "charts keep the surface's size")
            let lower = simd_min(simd_min(uv[0], uv[1]), uv[2])
            let upper = simd_max(simd_max(uv[0], uv[1]), uv[2])
            if let chart = charts.firstIndex(where: { all($0.lower .<= upper) && all(lower .<= $0.upper) }) {
                charts[chart].lower = simd_min(charts[chart].lower, lower)
                charts[chart].upper = simd_max(charts[chart].upper, upper)
            } else {
                charts.append((lower, upper))
            }
            index += 3
        }

        XCTAssertEqual(charts.count, 6, "one chart per face")
    }

    func testTheLayoutGrowsItsTexelsToFitTheAtlas() throws {
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 5, 30), lookAt: Vector3(0, 0, 0), fov: 60)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        scene.addMesh(name: "Slab", mesh: Self.box(size: Vector3(40, 0.2, 40)).withLightmapCharts(),
                      material: Self.white)
        let submission = SceneRenderCollector().collect(scene: scene, camera: camera)
        let snapshot = SceneRenderSnapshot(submission: submission, camera: camera)

        let keys = snapshot.items.map {
            LightmapAtlasLayout.ChartKey(content: LightmapAtlasLayout.contentKey(of: $0),
                                         world: LightmapAtlasLayout.worldKey($0.worldMatrix))
        }
        let layout = try XCTUnwrap(LightmapAtlasLayout.make(items: snapshot.items, keys: keys, texelSize: 0.02,
                                                            maxSize: 1024))

        XCTAssertLessThanOrEqual(max(layout.width, layout.height), 1024)
        XCTAssertGreaterThan(layout.texelSize, 0.02)
        XCTAssertFalse(layout.texels.isEmpty)
    }

    // MARK: - Fixture

    private static let white = BasicMaterial(color: Vector3(0.8, 0.8, 0.8), colorEncoding: .linear,
                                             specularStrength: 0, roughness: 1)
    private static let red = BasicMaterial(color: Vector3(0.8, 0.15, 0.15), colorEncoding: .linear,
                                           specularStrength: 0, roughness: 1)

    /// A box of `size` metres around the origin, built in metres so its charts are too.
    private static func box(size: Vector3) -> Mesh {
        let cube = Primitives.cube(size: 1)
        let vertices = cube.vertices.map { vertex -> Vertex in
            var scaled = vertex
            scaled.position = Vector3(vertex.position.x * size.x, vertex.position.y * size.y,
                                      vertex.position.z * size.z)
            return scaled
        }
        return Mesh(vertices: vertices, indices: cube.indices)
    }

    private func makeRenderer(lightmap: Bool, maxLayers: Int = 8, shelteredIntensity: Float = 1,
                              shelteredLampIntensity: Float? = nil) throws -> MetalRenderer {
        let renderer = try MetalRenderer()
        var shadows = renderer.shadowSettings
        shadows.skyOcclusion = RendererSkyOcclusionSettings(isEnabled: true, reach: 2.5)
        renderer.shadowSettings = shadows
        renderer.lightmap = RendererLightmapSettings(isEnabled: lightmap, texelSize: Self.texelSize,
                                                     samplesPerTexel: Self.samplesPerTexel,
                                                     shelteredIntensity: shelteredIntensity, maxLayers: maxLayers,
                                                     shelteredLampIntensity: shelteredLampIntensity)
        return renderer
    }

    /// Mean red and green (0–255) of the ceiling, seen from the middle of the room.
    private func renderCeiling(lightmap: Bool, window: Bool) async throws -> (red: Float, green: Float) {
        let renderer = try makeRenderer(lightmap: lightmap)
        let (scene, camera, _) = makeRoom(window: window)
        return try await renderCeiling(renderer: renderer, scene: scene, camera: camera)
    }

    private func renderCeiling(renderer: MetalRenderer, scene: Scene,
                               camera: Node) async throws -> (red: Float, green: Float) {
        let rendered = await renderer.renderImage(scene: scene, camera: camera, size: Self.imageSize,
                                                  supersampleFactor: 1)
        let image = try XCTUnwrap(rendered)
        var red: Float = 0
        var green: Float = 0
        var count: Float = 0
        for y in (image.height / 4)..<(image.height * 3 / 4) {
            for x in (image.width / 4)..<(image.width * 3 / 4) {
                red += Float(image.rgba8Pixels[(y * image.width + x) * 4])
                green += Float(image.rgba8Pixels[(y * image.width + x) * 4 + 1])
                count += 1
            }
        }
        return (red / count, green / count)
    }

    /// The room, a camera under its ceiling looking up, and the sun.
    private func makeRoom(window: Bool) -> (Scene, Node, Node) {
        let scene = Scene(environment: SceneEnvironment(background: .color(Vector3(0, 0, 0)),
                                                        ambientLight: .color(Vector3(0.3, 0.3, 0.3))))
        func box(_ name: String, center: Vector3, size: Vector3, material: BasicMaterial = Self.white) {
            scene.addMesh(name: name, mesh: Self.box(size: size).withLightmapCharts(), material: material,
                          position: center)
        }

        box("Floor", center: Vector3(0, -0.1, 0), size: Vector3(4.4, 0.2, 4.4), material: Self.red)
        box("Ceiling", center: Vector3(0, 2.6, 0), size: Vector3(4.4, 0.2, 4.4))
        box("West", center: Vector3(-2.1, 1.25, 0), size: Vector3(0.2, 2.5, 4.4))
        box("North", center: Vector3(0, 1.25, -2.1), size: Vector3(4.4, 2.5, 0.2))
        box("South", center: Vector3(0, 1.25, 2.1), size: Vector3(4.4, 2.5, 0.2))
        if window {
            // A 1.2 × 1.2 m opening from 0.8 m to 2 m up.
            box("East Below", center: Vector3(2.1, 0.4, 0), size: Vector3(0.2, 0.8, 4.4))
            box("East Above", center: Vector3(2.1, 2.25, 0), size: Vector3(0.2, 0.5, 4.4))
            box("East Left", center: Vector3(2.1, 1.4, -1.4), size: Vector3(0.2, 1.2, 1.6))
            box("East Right", center: Vector3(2.1, 1.4, 1.4), size: Vector3(0.2, 1.2, 1.6))
        } else {
            box("East", center: Vector3(2.1, 1.25, 0), size: Vector3(0.2, 2.5, 4.4))
        }

        // Low in the east, so it falls through the window onto the floor.
        let sun = scene.addLight(name: "Sun", type: .directional, intensity: 3, castsShadows: true,
                                 position: Vector3(10, 8, 0))
        sun.lookAt(target: sun.position + Vector3(-1, -0.8, 0))
        let camera = scene.addCamera(position: Vector3(0, 1, 0), lookAt: Vector3(0.3, 2.5, 0), fov: 60)
        return (scene, camera, sun)
    }
}

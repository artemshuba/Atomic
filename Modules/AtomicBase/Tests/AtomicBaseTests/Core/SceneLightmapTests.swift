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

        let layout = try XCTUnwrap(LightmapAtlasLayout.make(items: snapshot.items, texelSize: 0.02, maxSize: 1024))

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

    private func makeRenderer(lightmap: Bool) throws -> MetalRenderer {
        let renderer = try MetalRenderer()
        var shadows = renderer.shadowSettings
        shadows.skyOcclusion = RendererSkyOcclusionSettings(isEnabled: true, reach: 2.5)
        renderer.shadowSettings = shadows
        renderer.lightmap = RendererLightmapSettings(isEnabled: lightmap, texelSize: Self.texelSize,
                                                     samplesPerTexel: Self.samplesPerTexel)
        return renderer
    }

    /// Mean red and green (0–255) of the ceiling, seen from the middle of the room.
    private func renderCeiling(lightmap: Bool, window: Bool) async throws -> (red: Float, green: Float) {
        let renderer = try makeRenderer(lightmap: lightmap)
        let (scene, camera, _) = makeRoom(window: window)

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

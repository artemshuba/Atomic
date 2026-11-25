import Metal
import XCTest
@testable import AtomicBase

/// The path tracer's camera sees what the raster camera draws, while light meets all geometry: a
/// shadow-only mesh and the culled face of a one-sided material let camera rays through but still
/// shadow. And with ``RendererPathTracerAmbientLighting/sky`` the ambient lights only what sees the sky.
///
/// The fixtures look straight down at a white floor lit by a sun overhead, through a 3 × 3 m occluder
/// 2 m up. Before, the tracer either left a shadow-only occluder out (the floor under it lit) or drew a
/// one-sided one from behind (the camera saw its sunlit back instead of the floor).
@MainActor
final class PathTracerCameraVisibilityTests: XCTestCase {
    private static let imageSize = CGSize(width: 32, height: 32)

    override func setUp() async throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Metal unavailable") }
    }

    func testAShadowOnlyMeshIsSeenThroughButStillShadows() async throws {
        for backend in backends() {
            let (scene, camera) = makeFloorScene { scene, material in
                let slab = scene.addMesh(name: "Slab", mesh: Primitives.cube(size: 1), material: material,
                                         position: Vector3(0, 2, 0), scale: Vector3(3, 0.2, 3))
                slab.getComponent(MeshComponent.self)?.isShadowOnly = true
            }
            let image = try await render(scene: scene, camera: camera, backend: backend)

            XCTAssertLessThan(centre(image), 40, "\(backend): the floor under the slab is in its shadow")
            XCTAssertGreaterThan(corner(image), 150, "\(backend): the floor beyond it is sunlit")
        }
    }

    /// A host may light a room with unseen copies of the walls it draws.
    func testAMeshIsSeenThroughAShadowOnlyCopyInTheSamePlace() async throws {
        for backend in backends() {
            let (scene, camera) = makeFloorScene { scene, material in
                for name in ["Slab", "Copy"] {
                    let slab = scene.addMesh(name: name, mesh: Primitives.cube(size: 1), material: material,
                                             position: Vector3(0, 2, 0), scale: Vector3(3, 0.2, 3))
                    slab.getComponent(MeshComponent.self)?.isShadowOnly = name == "Copy"
                }
            }
            let image = try await render(scene: scene, camera: camera, backend: backend)

            XCTAssertGreaterThan(centre(image), 150, "\(backend): the camera sees the slab's sunlit top")
        }
    }

    func testTheCulledFaceOfAOneSidedMaterialIsSeenThroughButStillShadows() async throws {
        for backend in backends() {
            let (scene, camera) = makeFloorScene { scene, material in
                // A plane turned to face down, like a ceiling seen from above.
                scene.addMesh(name: "Ceiling", mesh: Primitives.plane(width: 3, depth: 3), material: material,
                              position: Vector3(0, 2, 0), rotation: Vector3(.pi, 0, 0))
            }
            let image = try await render(scene: scene, camera: camera, backend: backend)

            XCTAssertLessThan(centre(image), 40, "\(backend): the camera sees the shadowed floor, not the ceiling's back")
            XCTAssertGreaterThan(corner(image), 150, "\(backend): the floor beyond it is sunlit")
        }
    }

    func testSkyAmbientLightsOnlyWhatSeesTheSky() async throws {
        let fill = try await renderUnderASlab(ambientLighting: .fill)
        let sky = try await renderUnderASlab(ambientLighting: .sky)

        XCTAssertGreaterThan(fill, 60, "as a fill the ambient lights the floor under the slab fully")
        XCTAssertLessThan(sky, fill * 0.5, "as sky it reaches under the slab only from its far edges")
    }

    // MARK: - Fixtures

    private func backends() -> [RayTracingBackend] {
        MTLCreateSystemDefaultDevice()?.supportsRaytracing == true ? [.hardware, .compute] : [.compute]
    }

    /// A 10 m white floor under a sun straight overhead, seen from 6 m up, with `occluder` added.
    private func makeFloorScene(occluder: (Scene, BasicMaterial) -> Void) -> (Scene, Node) {
        let scene = Scene(environment: SceneEnvironment(background: .color(Vector3(0, 0, 0)),
                                                        ambientLight: .color(Vector3(0, 0, 0))))
        let white = BasicMaterial(color: Vector3(0.8, 0.8, 0.8), colorEncoding: .linear,
                                  specularStrength: 0, roughness: 1)
        scene.addMesh(name: "Floor", mesh: Primitives.plane(width: 10, depth: 10), material: white)
        occluder(scene, white)
        let sun = scene.addLight(name: "Sun", type: .directional, intensity: 3, castsShadows: true,
                                 position: Vector3(0, 10, 0))
        sun.lookAt(target: Vector3(0, 0, 0.001))
        let camera = scene.addCamera(position: Vector3(0, 6, 0.01), lookAt: Vector3(0, 0, 0), fov: 50)
        return (scene, camera)
    }

    /// Mean floor brightness under a 12 m slab 1 m up, lit by ambient alone, seen from under it.
    private func renderUnderASlab(ambientLighting: RendererPathTracerAmbientLighting) async throws -> Float {
        let scene = Scene(environment: SceneEnvironment(background: .color(Vector3(0, 0, 0)),
                                                        ambientLight: .color(Vector3(0.5, 0.5, 0.5))))
        let white = BasicMaterial(color: Vector3(0.8, 0.8, 0.8), colorEncoding: .linear,
                                  specularStrength: 0, roughness: 1)
        scene.addMesh(name: "Floor", mesh: Primitives.plane(width: 40, depth: 40), material: white)
        scene.addMesh(name: "Slab", mesh: Primitives.cube(size: 1), material: white,
                      position: Vector3(0, 1.1, 0), scale: Vector3(12, 0.2, 12))
        let camera = scene.addCamera(position: Vector3(0, 0.6, 3), lookAt: Vector3(0, 0, -1), fov: 40)
        var settings = pathTracerSettings(maxBounces: 4)
        settings.ambientLighting = ambientLighting
        let image = try await render(scene: scene, camera: camera, backend: .compute, settings: settings)
        return centre(image)
    }

    /// Direct light only by default, so a shadow is black rather than lit by the sunlit floor around it.
    private func pathTracerSettings(maxBounces: Int = 1) -> RendererPathTracerSettings {
        RendererPathTracerSettings(maxBounces: maxBounces, denoiseStrength: 0, upscalerMode: .native,
                                   samplingBudget: .fixedSamples(64), lightSampling: .nee)
    }

    private func render(scene: Scene, camera: Node, backend: RayTracingBackend,
                        settings: RendererPathTracerSettings? = nil) async throws -> RenderedImage {
        let renderer = try MetalRenderer()
        renderer.renderMode = .pathTracer
        renderer.pathTracerBackend = backend
        renderer.pathTracerSettings = settings ?? pathTracerSettings()
        let rendered = await renderer.renderImage(scene: scene, camera: camera, size: Self.imageSize,
                                                  supersampleFactor: 1)
        return try XCTUnwrap(rendered)
    }

    /// Mean green (0–255) of the middle eighth of the image.
    private func centre(_ image: RenderedImage) -> Float {
        mean(image, columns: (image.width * 7 / 16)..<(image.width * 9 / 16),
             rows: (image.height * 7 / 16)..<(image.height * 9 / 16))
    }

    /// Mean green (0–255) of the top-left corner.
    private func corner(_ image: RenderedImage) -> Float {
        mean(image, columns: 0..<(image.width / 8), rows: 0..<(image.height / 8))
    }

    private func mean(_ image: RenderedImage, columns: Range<Int>, rows: Range<Int>) -> Float {
        var total: Float = 0
        for y in rows {
            for x in columns {
                total += Float(image.rgba8Pixels[(y * image.width + x) * 4 + 1])
            }
        }
        return total / Float(columns.count * rows.count)
    }
}

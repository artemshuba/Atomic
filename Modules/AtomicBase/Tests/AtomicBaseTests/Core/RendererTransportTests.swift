import CoreGraphics
import Metal
import XCTest
@testable import AtomicBase

@MainActor
final class RendererTransportTests: XCTestCase {
    private func blackScene() -> Scene {
        Scene(environment: SceneEnvironment(background: .color(.zero, colorEncoding: .linear), ambientLight: .none))
    }

    private func renderer() throws -> MetalRenderer {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Metal required") }
        let renderer = try MetalRenderer()
        renderer.toneMappingMode = .none
        renderer.exposure = 0
        renderer.bloom = RendererBloomSettings(isEnabled: false)
        return renderer
    }

    func testObliqueRectHighlightPeaksInMirrorDirection() async throws {
        let scene = blackScene()
        let metal = BasicMaterial(color: Vector3(1, 1, 1), colorEncoding: .linear)
        metal.surface.metallic = 1
        metal.surface.roughness = 0.04
        scene.addMesh(name: "Mirror", mesh: Primitives.plane(width: 20, depth: 20), material: metal)
        scene.addLight(type: .area, intensity: 1, castsShadows: false, areaWidth: 0.36, areaHeight: 0.36,
                       isTwoSided: true, position: Vector3(0, 2, -3)).lookAt(target: .zero)
        let camera = scene.addCamera(position: Vector3(0, 2, 3), lookAt: .zero, fov: 40, near: 0.01, far: 50)
        let renderer = try renderer()
        defer { renderer.teardown() }
        let result = await renderer.renderImage(scene: scene, camera: camera, size: CGSize(width: 96, height: 96),
                                                supersampleFactor: 1)
        let image = try XCTUnwrap(result)
        func red(_ y: Int) -> Int { Int(image.rgba8Pixels[(y * image.width + 48) * 4]) }
        XCTAssertGreaterThan(red(48), 110)
        XCTAssertLessThan(red(35), red(48) / 2)
        XCTAssertLessThan(red(61), red(48) / 2)
    }

    func testRefractedEdgeFollowsSnellDirectionAndIndex() async throws {
        let scene = blackScene()
        let white = BasicMaterial(color: Vector3(1, 1, 1), colorEncoding: .linear)
        white.lightingEnabled = false
        scene.addMesh(name: "White half", mesh: Primitives.plane(width: 4, depth: 6),
                      material: white, position: Vector3(2, -1, 0))
        let pane = BasicMaterial(color: .zero, colorEncoding: .linear, roughness: 0.04)
        pane.transmission = 1
        pane.thickness = 0.45
        scene.addMesh(name: "Glass", mesh: Primitives.plane(width: 8, depth: 8),
                      material: pane, rotation: Vector3(0, 0, -0.65))
        let camera = scene.addCamera(position: Vector3(0, 3, 0.001), lookAt: .zero, fov: 36, near: 0.01, far: 20)
        let renderer = try renderer()
        defer { renderer.teardown() }
        func edge(_ index: Float) async throws -> Int {
            pane.ior = index
            let rendered = await renderer.renderAccumulatedImage(scene: scene, camera: camera,
                                                       size: CGSize(width: 128, height: 128),
                                                       frames: 2)
            let image = try XCTUnwrap(rendered)
            return try XCTUnwrap((0..<128).first { image.rgba8Pixels[(64 * 128 + $0) * 4] > 128 })
        }
        let matched = try await edge(1)
        let glass = try await edge(1.5)
        // The normal tips right, so the transmitted ray bends left and the edge moves right.
        XCTAssertEqual(matched, 64, accuracy: 1)
        XCTAssertGreaterThan(glass, matched + 2)
        XCTAssertLessThan(glass, matched + 12)
    }

    func testRayTracedShadowFollowsCasterToggleWithoutRemovingGeometry() async throws {
        guard MTLCreateSystemDefaultDevice()?.supportsRaytracing == true else { throw XCTSkip("Hardware RT required") }
        let scene = blackScene()
        let floor = BasicMaterial(color: Vector3(1, 1, 1), colorEncoding: .linear)
        scene.addMesh(name: "Floor", mesh: Primitives.plane(width: 8, depth: 8), material: floor, castsShadows: false)
        let blocker = scene.addMesh(name: "Blocker", mesh: Primitives.cube(size: 0.6), material: floor,
                                    position: Vector3(0, 1, 0), castsShadows: true, contributesToPathTracing: true)
        let component = try XCTUnwrap(blocker.getComponent(MeshComponent.self))
        scene.addLight(type: .directional, intensity: 1.5, castsShadows: true, shadowTechnique: .rayTraced,
                       rotation: Vector3(-.pi / 2, 0, 0))
        let camera = scene.addCamera(position: Vector3(0, 1.5, 3), lookAt: .zero, fov: 35, near: 0.01, far: 20)
        let renderer = try renderer()
        defer { renderer.teardown() }
        renderer.shadowSettings.strength = 1
        func centerRed() async throws -> Int {
            let frame = await renderer.renderAccumulatedImage(scene: scene, camera: camera,
                                                               size: CGSize(width: 96, height: 96), frames: 2)
            let image = try XCTUnwrap(frame)
            XCTAssertEqual(renderer.stats.rayTracedShadowLightCount, 1)
            return Int(image.rgba8Pixels[(48 * image.width + 48) * 4])
        }
        let shadow = try await centerRed()
        component.castsShadows = false
        let lit = try await centerRed()
        XCTAssertTrue(component.contributesToPathTracing)
        component.castsShadows = true
        let restored = try await centerRed()
        XCTAssertGreaterThan(lit, 120)
        XCTAssertLessThan(shadow, lit / 3)
        XCTAssertEqual(restored, shadow, accuracy: 3)
    }
}

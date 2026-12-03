//
//  ForwardFeatureSpecializationTests.swift
//  AtomicBaseTests
//
//  Opaque forward draws of a live frame use a pipeline that shades only what the frame needs
//  (`ForwardFeatures`, `kForwardFeatures`). The picture must be the one the general pipeline draws.
//
import Metal
import XCTest
@testable import AtomicBase

@MainActor
final class ForwardFeatureSpecializationTests: XCTestCase {
    /// The size of the test images, pixels.
    private let size = CGSize(width: 160, height: 120)
    /// Compilers may fold constants differently: two images count as the same picture within this many
    /// 8-bit steps per channel.
    private let tolerance = 1

    // MARK: - Same picture

    func testDirectionalLightMatchesTheGeneralPipeline() async throws {
        try await assertSamePicture { scene in self.addRoom(to: scene) }
    }

    func testPointAndSpotLightsMatchTheGeneralPipeline() async throws {
        try await assertSamePicture { scene in
            self.addRoom(to: scene)
            scene.addLight(type: .point, intensity: 4, position: Vector3(0.6, 1.2, 0.4))
            scene.addLight(type: .spot, intensity: 6, position: Vector3(-0.8, 1.8, 0.8), rotation: Vector3(-1.2, 0, 0))
        }
    }

    func testAreaLightMatchesTheGeneralPipeline() async throws {
        try await assertSamePicture { scene in
            self.addRoom(to: scene)
            scene.addLight(type: .area, intensity: 5, position: Vector3(0, 1.8, 0), rotation: Vector3(-1.57, 0, 0))
        }
    }

    func testLayeredMaterialsMatchTheGeneralPipeline() async throws {
        try await assertSamePicture { scene in
            self.addRoom(to: scene)
            let varnish = BasicMaterial(color: Vector3(0.5, 0.2, 0.1))
            varnish.surface.clearcoat = 0.8
            varnish.surface.anisotropy = 0.4
            scene.addMesh(name: "Varnished", mesh: Primitives.box(width: 0.8, height: 0.8, depth: 0.8),
                          material: varnish, position: Vector3(0, 0.4, 0))
            let cloth = BasicMaterial(color: Vector3(0.3, 0.3, 0.6))
            cloth.surface.sheen = 0.9
            cloth.surface.subsurface = 0.4
            scene.addMesh(name: "Cloth", mesh: Primitives.box(width: 0.5, height: 0.5, depth: 0.5),
                          material: cloth, position: Vector3(0.9, 0.25, 0.4))
        }
    }

    func testUnlitSurfacesMatchTheGeneralPipeline() async throws {
        try await assertSamePicture { scene in
            self.addRoom(to: scene)
            scene.addMesh(name: "Unlit", mesh: Primitives.box(width: 0.5, height: 0.5, depth: 0.5),
                          material: BasicMaterial(color: Vector3(0.2, 0.8, 0.2), lightingEnabled: false),
                          position: Vector3(-0.8, 0.25, 0.5))
        }
    }

    // MARK: - What a frame needs

    func testEveryFeatureHasItsOwnBit() {
        let features: [ForwardFeatures] = [
            .pointSpotLights, .areaLights, .rayTracedShadows, .skyOcclusion, .probeVolume, .screenSpaceGI,
            .volumetrics, .atmosphere, .surfaceLobes, .subsurface, .transmission, .imageBasedLighting,
            .debugViews, .unlitOverlay, .reflections, .lightmap
        ]
        XCTAssertEqual(Set(features.map(\.rawValue)).count, features.count)
        XCTAssertTrue(features.allSatisfy { $0.rawValue.nonzeroBitCount == 1 })
        XCTAssertTrue(features.allSatisfy { ForwardFeatures.all.contains($0) })
    }

    // MARK: - Helpers

    /// Draws `build`'s scene with the general pipeline and, once the specialized one is ready, with that.
    private func assertSamePicture(
        file: StaticString = #filePath, line: UInt = #line, _ build: (Scene) -> Void
    ) async throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Metal device unavailable") }
        let renderer = try MetalRenderer()
        let scene = Scene(environment: SceneEnvironment(background: .color(Vector3(0.6, 0.65, 0.7)),
                                                        ambientLight: .color(Vector3(0.3, 0.3, 0.3))))
        build(scene)
        scene.addLight(type: .directional, intensity: 2, rotation: Vector3(-0.9, 0.6, 0))
        let camera = scene.addCamera(position: Vector3(0, 2.2, 3), lookAt: Vector3(0, 0.3, 0), fov: 55)

        let general = try await image(renderer, scene, camera)
        renderer.specializesAccumulatedStills = true
        // The first specialized frame starts the build; draw until it has landed.
        for _ in 0..<60 where renderer.forwardPass.specializedPipelineCount == 0 {
            _ = try await image(renderer, scene, camera)
            try await Task.sleep(for: .milliseconds(50))
        }
        XCTAssertGreaterThan(renderer.forwardPass.specializedPipelineCount, 0, "no specialized pipeline landed",
                             file: file, line: line)
        let specialized = try await image(renderer, scene, camera)

        let differing = zip(general.rgba8Pixels, specialized.rgba8Pixels).filter { abs(Int($0) - Int($1)) > tolerance }
        XCTAssertEqual(differing.count, 0, "the specialized picture differs", file: file, line: line)
    }

    private func image(_ renderer: MetalRenderer, _ scene: Scene, _ camera: Node) async throws -> RenderedImage {
        let image = await renderer.renderAccumulatedImage(scene: scene, camera: camera, size: size, frames: 1)
        return try XCTUnwrap(image)
    }

    private func addRoom(to scene: Scene) {
        scene.addMesh(name: "Ground", mesh: Primitives.plane(width: 12, depth: 12),
                      material: BasicMaterial(color: Vector3(0.8, 0.75, 0.65)), castsShadows: false)
        scene.addMesh(name: "Wall", mesh: Primitives.box(width: 2.6, height: 1.4, depth: 0.1),
                      material: BasicMaterial(color: Vector3(0.9, 0.9, 0.9)), position: Vector3(0, 0.7, -0.9))
        scene.addMesh(name: "Box", mesh: Primitives.box(width: 0.6, height: 0.6, depth: 0.6),
                      material: BasicMaterial(color: Vector3(0.7, 0.3, 0.2)), position: Vector3(-0.7, 0.3, -0.2))
    }
}

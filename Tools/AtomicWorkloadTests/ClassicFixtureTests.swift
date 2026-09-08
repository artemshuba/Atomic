import Foundation
import XCTest
@testable import AtomicBase
@testable import AtomicWorkload

@MainActor
final class ClassicFixtureTests: XCTestCase {
    func testRegisteredLevelAndDeterministicFiles() async throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: root) }
        let first = try await ClassicAssets.prepare(at: root.appendingPathComponent("first"), baseSize: 32, lightmapSize: 16)
        let second = try await ClassicAssets.prepare(at: root.appendingPathComponent("second"), baseSize: 32, lightmapSize: 16)
        XCTAssertEqual(first.fileHashes, second.fileHashes)
        XCTAssertEqual(first.fileHashes.count, 34)
        let fixture = try ClassicFixture(scenario: .parked, assets: first)
        let content = try fixture.contentDescriptor()
        for (key, expected) in [("sceneItems", 2000), ("visibleItems", 2000), ("sceneTriangles", 256000),
            ("runtimeMaterialInstances", 24), ("animatedSurfaces", 4), ("liquidSurfaces", 2),
            ("transparentSurfaces", 2), ("weightedLayers", 4), ("transientLights", 32)] {
            XCTAssertEqual(content[key] as? Int, expected, key)
        }
        let mesh = try XCTUnwrap(fixture.nodes[0].getComponent(MeshComponent.self)?.mesh)
        XCTAssertEqual(mesh.vertices.count, 81)
        XCTAssertEqual(mesh.vertices.last?.uv1, Vector2(1, 1))
    }

    func testStationaryAnimationRestoresBakedPixelsWithoutWarmTextureUploads() async throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: root) }
        let assets = try await ClassicAssets.prepare(at: root, baseSize: 32, lightmapSize: 16)
        let renderer = try MetalRenderer()
        defer { renderer.teardown() }
        renderer.shadowSettings.isEnabled = false
        let fixture = try ClassicFixture(scenario: .parked, assets: assets)
        let cameraPosition = fixture.camera.position
        let baseline = try await render(fixture, renderer)
        fixture.advance(tick: 31, measuredFrame: 31, measuredFrames: 10_000, renderer: renderer)
        let changed = try await render(fixture, renderer)
        let stats = renderer.lastOffscreenRasterStats
        XCTAssertEqual(fixture.camera.position, cameraPosition)
        XCTAssertEqual(fixture.animations.map(\.frameIndex), [1, 1, 1, 1])
        XCTAssertEqual(fixture.emitter.liveParticleCount, 128)
        XCTAssertEqual(stats.particleInstanceCount, 128)
        XCTAssertEqual(stats.textureUploadCount, 0)
        XCTAssertEqual(stats.meshUploadCount, 2)
        XCTAssertEqual(stats.drawnMeshInstanceCount, 2000)
        let differs = baseline.rgba8Pixels != changed.rgba8Pixels
        XCTAssertTrue(differs)
        fixture.advance(tick: 0, measuredFrame: 0, measuredFrames: 10_000, renderer: renderer)
        let restored = try await render(fixture, renderer)
        let equal = baseline.rgba8Pixels == restored.rgba8Pixels
        XCTAssertTrue(equal)
        XCTAssertEqual(fixture.emitter.liveParticleCount, 0)
        XCTAssertEqual(renderer.lastOffscreenRasterStats.textureUploadCount, 0)
    }

    func testTextureSelectionWeightedBakeAndDynamicLightsHaveIndependentVisibleEffects() async throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: root) }
        let assets = try await ClassicAssets.prepare(at: root, baseSize: 32, lightmapSize: 16)
        let renderer = try MetalRenderer()
        defer { renderer.teardown() }
        renderer.shadowSettings.isEnabled = false
        let fixture = try ClassicFixture(scenario: .parked, assets: assets)
        fixture.camera.position = Vector3(2, 7, 10)
        fixture.camera.lookAt(target: Vector3(2, 0, 0))
        let baseline = try await render(fixture, renderer)
        fixture.animations[0].frameIndex = 1
        let animated = try await render(fixture, renderer)
        XCTAssertGreaterThan(channelSum(animated, 1), channelSum(baseline, 1),
                             "The chosen next texture has a stronger green channel")
        XCTAssertEqual(renderer.lastOffscreenRasterStats.textureUploadCount, 0)
        fixture.animations[0].frameIndex = 0
        let material = try XCTUnwrap(fixture.effects[0].getComponent(MeshComponent.self)?.material as? TextureMaterial)
        material.lightLayerWeights = [1, 0.25, 0.5, 0.125]
        let weighted = try await render(fixture, renderer)
        XCTAssertGreaterThan(channelSum(weighted, 0), channelSum(baseline, 0), "Additional baked layers must contribute")
        material.lightLayerWeights = [1, 0, 0, 0]
        for light in fixture.lights { light.getComponent(LightComponent.self)?.intensity = 2 }
        let lit = try await render(fixture, renderer)
        XCTAssertGreaterThan(channelSum(lit, 0), channelSum(baseline, 0), "Transient lights add under the bake")
        let camera = try XCTUnwrap(fixture.camera.getComponent(CameraComponent.self))
        let submission = SceneRenderCollector(maxLights: 512).collect(scene: fixture.scene, camera: camera)
        XCTAssertEqual(submission.lights.count, 32)
        XCTAssertEqual(submission.droppedLightCount, 0)
    }

    private func render(_ fixture: ClassicFixture, _ renderer: MetalRenderer) async throws -> RenderedImage {
        let value = await renderer.renderImage(scene: fixture.scene, camera: fixture.camera,
            size: CGSize(width: 512, height: 288), options: .init(includesPostProcessing: true,
                collectStats: true, shaderTimeOverride: 0))
        return try XCTUnwrap(value)
    }
    private func channelSum(_ image: RenderedImage, _ channel: Int) -> Int {
        stride(from: channel, to: image.rgba8Pixels.count, by: 4).reduce(0) { $0 + Int(image.rgba8Pixels[$1]) }
    }
}

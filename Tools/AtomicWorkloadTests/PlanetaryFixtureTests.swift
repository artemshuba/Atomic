import AtomicBase
import XCTest
@testable import AtomicWorkload

@MainActor
final class PlanetaryFixtureTests: XCTestCase {
    func testExtendedProfileContainsFullGeometryAndSharedInactiveTextureIdentity() async throws {
        let renderer = try MetalRenderer()
        defer { renderer.teardown() }
        let assets = PlanetaryAssets.generate(testWidth: 64)
        let fixture = try PlanetaryFixture(renderer: renderer, profile: .hostExtended, assets: assets)
        let primary = try XCTUnwrap(fixture.planet.getComponent(MeshComponent.self))
        XCTAssertEqual(primary.mesh.indices.count / 3, 196_608)
        XCTAssertEqual(fixture.auxiliaryBodies.count, 8)
        let content = try fixture.contentDescriptor()
        XCTAssertEqual(content["sceneItems"] as? Int, 11)
        XCTAssertEqual(content["uniqueMeshIDs"] as? Int, 4)
        XCTAssertEqual(content["activeTextureReferences"] as? Int, 4)
        let material = try XCTUnwrap(primary.material as? ShaderMaterial)
        XCTAssertEqual(material.textures.count, 4)
        XCTAssertEqual(material.textures[1], material.textures[3], "inactive slot must not create another linear texture")
        let image = await renderer.renderImage(scene: fixture.scene, camera: fixture.camera,
            size: CGSize(width: 192, height: 108), options: RenderImageOptions(
                includesPostProcessing: true, honorsReducedResolutionMaterials: true, collectStats: true, shaderTimeOverride: 0))
        XCTAssertNotNil(image)
        // Offscreen stills return their GPU duration on RenderedImage; they do not publish live stats.
        let camera = try XCTUnwrap(fixture.camera.getComponent(CameraComponent.self))
        XCTAssertEqual(SceneRenderCollector().collect(scene: fixture.scene, camera: camera).sceneTriangleCount, 473_856)
    }

    func testLargeOriginShiftPreservesFixedCameraPoseAndRenderedPixels() async throws {
        try await assertRebase(profile: .minimum, assets: nil)
        try await assertRebase(profile: .hostExtended, assets: PlanetaryAssets.generate(testWidth: 64))
    }

    private func assertRebase(profile: PlanetaryProfile, assets: PlanetaryAssets?) async throws {
        let renderer = try MetalRenderer()
        defer { renderer.teardown() }
        let fixture = try PlanetaryFixture(renderer: renderer, profile: profile, assets: assets)
        fixture.update(measuredFrame: 2499, measuredFrames: 10_000, renderer: renderer, absoluteShiftOverride: 0)
        let originalPlanet = fixture.planet.position
        let originalBodies = fixture.auxiliaryBodies.map { $0.node.position }
        let originalCamera = fixture.camera.worldMatrix
        let options = RenderImageOptions(includesPostProcessing: true, honorsReducedResolutionMaterials: true, shaderTimeOverride: 0)
        let first = await renderer.renderImage(scene: fixture.scene, camera: fixture.camera,
            size: CGSize(width: 192, height: 108), options: options)
        fixture.update(measuredFrame: 2499, measuredFrames: 10_000, renderer: renderer, absoluteShiftOverride: 100)
        XCTAssertEqual(fixture.planet.position, originalPlanet)
        XCTAssertEqual(fixture.clouds.position, originalPlanet)
        XCTAssertEqual(fixture.auxiliaryBodies.map { $0.node.position }, originalBodies)
        XCTAssertEqual(fixture.camera.worldMatrix.m, originalCamera.m)
        let second = await renderer.renderImage(scene: fixture.scene, camera: fixture.camera,
            size: CGSize(width: 192, height: 108), options: options)
        let before = try XCTUnwrap(first)
        let after = try XCTUnwrap(second)
        XCTAssertEqual(before.rgba8Pixels, after.rgba8Pixels, "rebasing absolute coordinates must not change the fixed-pose image")
    }
}

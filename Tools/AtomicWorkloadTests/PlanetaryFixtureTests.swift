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

    func testCloudAndGroundDepthRemainDistinctThroughoutCameraPath() throws {
        let renderer = try MetalRenderer()
        defer { renderer.teardown() }
        let fixture = try PlanetaryFixture(renderer: renderer)
        let camera = try XCTUnwrap(fixture.camera.getComponent(CameraComponent.self))
        var minimumDepthSteps = Float.greatestFiniteMagnitude
        for frame in stride(from: 0, through: 10_000, by: 100) {
            fixture.update(measuredFrame: frame, measuredFrames: 10_001, renderer: renderer)
            let center = fixture.planet.position.length()
            let cloudDistance = center - 6_375
            let groundDistance = center - 6_360
            XCTAssertGreaterThan(camera.near, 0)
            XCTAssertLessThan(camera.near, cloudDistance * 0.5, "near plane must not clip the cloud shell")
            let projection = Matrix4x4.perspective(fovY: 50 * .pi / 180, aspect: 16 / 9,
                                                  near: camera.near, far: camera.far)
            func depth(_ distance: Float) -> Float {
                (-distance * projection[2, 2] + projection[2, 3]) / distance
            }
            let ground = depth(groundDistance)
            let cloud = depth(cloudDistance)
            minimumDepthSteps = min(minimumDepthSteps, (ground - cloud) / ground.ulp)
        }
        print("Planetary minimum cloud/ground depth separation: \(minimumDepthSteps) Float steps")
        XCTAssertGreaterThan(minimumDepthSteps, 16,
            "15 km shell separation must survive Float depth quantization, including overview")
    }

    func testOverviewCloudVisibilityMatchesHighPrecisionDepthReference() async throws {
        let renderer = try MetalRenderer()
        defer { renderer.teardown() }
        let fixture = try PlanetaryFixture(renderer: renderer)
        // Isolate shell occlusion from atmosphere integration and cascade fitting. The actual
        // workload meshes, cloud shader, alpha blending and half-resolution path are unchanged.
        renderer.atmosphere.isEnabled = false
        renderer.shadowSettings.isEnabled = false
        let camera = try XCTUnwrap(fixture.camera.getComponent(CameraComponent.self))
        let options = RenderImageOptions(includesPostProcessing: true,
            honorsReducedResolutionMaterials: true, shaderTimeOverride: 0)
        let actualResult = await renderer.renderImage(scene: fixture.scene, camera: fixture.camera,
            size: CGSize(width: 512, height: 512), options: options)
        let actual = try XCTUnwrap(actualResult)
        // An independently chosen near plane halfway to the nearest shell maximizes separation
        // without clipping any front geometry. Projected XY and the visible surfaces do not change.
        camera.near = (fixture.planet.position.length() - 6_375) * 0.5
        let referenceResult = await renderer.renderImage(scene: fixture.scene, camera: fixture.camera,
            size: CGSize(width: 512, height: 512), options: options)
        let reference = try XCTUnwrap(referenceResult)
        let error = zip(actual.rgba8Pixels, reference.rgba8Pixels).reduce(0) {
            $0 + abs(Int($1.0) - Int($1.1))
        }
        if let directory = ProcessInfo.processInfo.environment["ATOMIC_PLANETARY_DEPTH_IMAGES"] {
            let root = URL(fileURLWithPath: directory)
            try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
            try FixturePNG.encode(pixels: actual.rgba8Pixels, size: 512)
                .write(to: root.appendingPathComponent("actual.png"))
            try FixturePNG.encode(pixels: reference.rgba8Pixels, size: 512)
                .write(to: root.appendingPathComponent("reference.png"))
        }
        XCTAssertLessThan(Double(error) / Double(actual.rgba8Pixels.count), 0.25,
            "cloud coverage must agree with the well-separated reference, not expose depth-fighting triangles")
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

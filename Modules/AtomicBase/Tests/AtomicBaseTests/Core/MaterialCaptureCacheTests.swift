import XCTest
@testable import AtomicBase

/// Live frames reuse the previous frame's material captures while every material is unchanged, and
/// recapture exactly when one changes (`RasterMaterialCaptureCache`).
@MainActor
final class MaterialCaptureCacheTests: XCTestCase {
    private struct Fixture {
        let scene: Scene
        let camera: CameraComponent
        let collector: SceneRenderCollector
        let cache: RasterMaterialCaptureCache
    }

    private func makeFixture(materials: [any Material]) throws -> Fixture {
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 2, 8), lookAt: .zero, fov: 50, near: 0.1, far: 50)
        for (index, material) in materials.enumerated() {
            let node = scene.addMesh(name: "Mesh \(index)", mesh: Primitives.cube(size: 1), material: material)
            node.position = Vector3(Float(index) * 1.5 - 2, 0, 0)
        }
        return Fixture(scene: scene, camera: try XCTUnwrap(cameraNode.getComponent(CameraComponent.self)),
                       collector: SceneRenderCollector(), cache: RasterMaterialCaptureCache())
    }

    private func first(_ fixture: Fixture) -> RenderFrameSnapshot {
        RenderFrameSnapshot(submission: fixture.collector.collect(scene: fixture.scene, camera: fixture.camera),
                            camera: fixture.camera, settings: RenderFrameSettingsSnapshot(),
                            target: RenderFrameTargetSnapshot(), time: 0, capturesRayTracedSceneSnapshot: false,
                            materialCache: fixture.cache)
    }

    private func next(_ fixture: Fixture, after previous: RenderFrameSnapshot) -> RenderFrameSnapshot {
        let submission = fixture.collector.collect(scene: fixture.scene, camera: fixture.camera)
        XCTAssertTrue(fixture.collector.lastCollectWasCacheHit)
        return RenderFrameSnapshot(reusingItemStoresFrom: previous, submission: submission, camera: fixture.camera,
                                   settings: previous.settings, target: previous.target, time: 0,
                                   materialCache: fixture.cache)
    }

    private func texture(_ red: UInt8) -> TextureReference {
        .generated(TextureAsset(width: 1, height: 1, bytes: [red, 0, 0, 255]), colorEncoding: .linear)
    }

    func testEveryStoredPropertyChangeBumpsTheCaptureRevision() {
        let basic = BasicMaterial(color: Vector3(1, 0, 0))
        var revision = basic.captureRevision
        basic.roughness = 0.3
        XCTAssertGreaterThan(basic.captureRevision, revision, "a surface field")
        revision = basic.captureRevision
        basic.cullMode = .none
        XCTAssertGreaterThan(basic.captureRevision, revision)

        let textured = TextureMaterial(diffuse: texture(10))
        revision = textured.captureRevision
        textured.opacityTexture = texture(20)
        XCTAssertGreaterThan(textured.captureRevision, revision)
        revision = textured.captureRevision
        textured.textureFiltering = .nearest
        XCTAssertGreaterThan(textured.captureRevision, revision)
        revision = textured.captureRevision
        textured.uvTransform.scale = Vector2(2, 2)
        XCTAssertGreaterThan(textured.captureRevision, revision, "a nested value field")

        let grid = GridMaterial()
        revision = grid.captureRevision
        grid.grid.spacing = 2
        XCTAssertGreaterThan(grid.captureRevision, revision)
    }

    func testUnchangedMaterialsAreReusedAndAChangeIsCapturedOnTheNextFrame() throws {
        let basic = BasicMaterial(color: Vector3(1, 0, 0))
        let textured = TextureMaterial(diffuse: texture(10))
        let fixture = try makeFixture(materials: [basic, textured, GridMaterial()])

        let frame1 = first(fixture)
        XCTAssertEqual(frame1.capturedMaterialCount, 3)
        let frame2 = next(fixture, after: frame1)
        XCTAssertEqual(frame2.capturedMaterialCount, 0, "nothing changed: no material is captured or compared")
        XCTAssertTrue(frame2.reusedItemStores)
        XCTAssertEqual(frame2.activeTextureReferences, frame1.activeTextureReferences)

        basic.color = Vector3(0, 1, 0)
        let frame3 = next(fixture, after: frame2)
        XCTAssertEqual(frame3.capturedMaterialCount, 1, "only the changed material")
        XCTAssertFalse(frame3.reusedItemStores, "the changed material reaches the item stores")
        let captured = frame3.visibleItems.cold.compactMap { cold -> Vector3? in
            if case .basic(let material) = cold.material { return material.surface.baseColor }
            return nil
        }
        XCTAssertEqual(captured, [Vector3(0, 1, 0)])
        XCTAssertEqual(next(fixture, after: frame3).capturedMaterialCount, 0, "settled again")

        textured.diffuseTexture = texture(99)
        let frame5 = next(fixture, after: frame3)
        XCTAssertFalse(frame5.reusedItemStores)
        let fresh = RenderFrameSnapshot(
            submission: fixture.collector.collect(scene: fixture.scene, camera: fixture.camera),
            camera: fixture.camera, settings: frame5.settings, target: frame5.target, time: 0)
        XCTAssertEqual(frame5.visibleItems.cold.map(\.material), fresh.visibleItems.cold.map(\.material),
                       "a cached capture is exactly a fresh capture")
        XCTAssertEqual(frame5.activeTextureReferences, fresh.activeTextureReferences)
    }

    func testShaderMaterialsAreReusedUntilTheyOrTheirBakeChange() throws {
        let baked = TextureMaterial(diffuse: texture(10))
        let shader = ShaderMaterial(shaderID: "test.shader", textures: [texture(30)], baked: baked)
        let unbaked = ShaderMaterial(shaderID: "test.unbaked", textures: [texture(40)])
        let fixture = try makeFixture(materials: [shader, unbaked])

        let frame1 = first(fixture)
        XCTAssertEqual(frame1.capturedMaterialCount, 2)
        let frame2 = next(fixture, after: frame1)
        XCTAssertEqual(frame2.capturedMaterialCount, 0, "nothing changed: neither shader material is captured")
        XCTAssertTrue(frame2.reusedItemStores)

        baked.diffuseTexture = texture(99)
        let frame3 = next(fixture, after: frame2)
        XCTAssertEqual(frame3.capturedMaterialCount, 1, "a change inside the bake is seen")
        XCTAssertFalse(frame3.reusedItemStores)

        unbaked.parameters.vector0 = SIMD4<Float>(1, 0, 0, 0)
        let frame4 = next(fixture, after: frame3)
        XCTAssertEqual(frame4.capturedMaterialCount, 1, "a parameter change is seen")

        shader.baked = nil
        let frame5 = next(fixture, after: frame4)
        XCTAssertEqual(frame5.capturedMaterialCount, 1, "losing the bake is seen")
        let fresh = RenderFrameSnapshot(
            submission: fixture.collector.collect(scene: fixture.scene, camera: fixture.camera),
            camera: fixture.camera, settings: frame5.settings, target: frame5.target, time: 0)
        XCTAssertEqual(frame5.visibleItems.cold.map(\.material), fresh.visibleItems.cold.map(\.material),
                       "a cached capture is exactly a fresh capture")
        XCTAssertEqual(next(fixture, after: frame5).capturedMaterialCount, 0, "settled again")
    }

    func testSubclassesAreCapturedEveryFrameAndDynamicTexturesWhenTheyChange() throws {
        final class Tinted: BasicMaterial {
            var tint: Float = 0
            override var surface: SurfaceProperties {
                get {
                    var surface = super.surface
                    surface.baseColor = Vector3(tint, 0, 0)
                    return surface
                }
                set { super.surface = newValue }
            }
        }
        let tinted = Tinted(color: Vector3(1, 1, 1))
        let asset = DynamicTextureAsset(width: 1, height: 1, mipmapped: false, initialBytes: [255, 0, 0, 255])
        let dynamic = TextureMaterial(diffuse: .dynamic(asset, colorEncoding: .linear))
        XCTAssertNil(RasterMaterialCaptureCache.captureRevision(of: tinted))

        let fixture = try makeFixture(materials: [tinted, dynamic, BasicMaterial()])
        let frame1 = first(fixture)
        let frame2 = next(fixture, after: frame1)
        XCTAssertEqual(frame2.capturedMaterialCount, 1, "only the subclass is recaptured")
        XCTAssertTrue(frame2.reusedItemStores, "recaptured but equal: the stores are still reused")

        tinted.tint = 0.5
        let frame3 = next(fixture, after: frame2)
        XCTAssertFalse(frame3.reusedItemStores, "a change the revision cannot see is still caught")
        XCTAssertTrue(asset.replaceSlice([0, 255, 0, 255]))
        let frame4 = next(fixture, after: frame3)
        XCTAssertEqual(frame4.capturedMaterialCount, 2, "the new dynamic revision is captured")
        XCTAssertFalse(frame4.reusedItemStores, "and reaches the frame")
        XCTAssertEqual(frame4.activeTextureReferences.compactMap(\.frameStamp), [1])
        XCTAssertTrue(next(fixture, after: frame4).reusedItemStores)
    }
}

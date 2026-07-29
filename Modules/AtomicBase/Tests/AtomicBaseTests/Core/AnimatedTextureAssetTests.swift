import Metal
import XCTest
@testable import AtomicBase

/// Animated material textures for ray tracing — the material half of animated surfaces.
///
/// The request asked for "a dynamic material frame index … so cycling a texture is a uniform change
/// rather than a material-identity change". A frame index *on the material* cannot deliver that here: the
/// scene-collect cache keys on scene revisions, and a material property write bumps none of them, so on a
/// static scene the raster path would keep presenting the frame it captured while the path tracer — which
/// re-derives its snapshot from live materials — showed a different one. The selection therefore lives on
/// an asset and resolves when the texture resolves, mirroring `DynamicTextureAsset`.
final class AnimatedTextureAssetTests: XCTestCase {

    // MARK: - Selection

    func testFrameSelectionWrapsAndIsPureInThePhase() throws {
        let asset = try XCTUnwrap(makeAsset(frameCount: 4, framesPerSecond: 10))

        XCTAssertEqual(asset.frameCount, 4)
        XCTAssertEqual(asset.frameIndex, 0)

        asset.frameIndex = 5
        XCTAssertEqual(asset.frameIndex, 1, "selection wraps forward")
        asset.frameIndex = -1
        XCTAssertEqual(asset.frameIndex, 3, "and backward")

        asset.advance()
        XCTAssertEqual(asset.frameIndex, 0)

        asset.setPhase(seconds: 0.25)
        XCTAssertEqual(asset.frameIndex, 2, "10 fps × 0.25 s = frame 2")
        asset.setPhase(seconds: 0.25)
        XCTAssertEqual(asset.frameIndex, 2, "the phase is a pure function — holding it holds the frame")
        asset.setPhase(seconds: .nan)
        XCTAssertEqual(asset.frameIndex, 2, "non-finite input leaves the selection alone")
    }

    func testEmptyFrameSetIsRejected() {
        XCTAssertNil(AnimatedTextureAsset(frames: []))
    }

    // MARK: - Identity vs content

    /// The property the whole design rests on: advancing a frame must not change the reference's
    /// *identity* (or it would read as a material replacement), while it must change its *content* key
    /// (or the renderer would never notice).
    func testAdvancingAFrameKeepsIdentityAndChangesContent() throws {
        let asset = try XCTUnwrap(makeAsset(frameCount: 3))
        let reference = TextureReference.animated(asset)

        let identityBefore = reference.unpinnedIdentity
        let contentBefore = reference.contentKey
        asset.advance()
        let identityAfter = reference.unpinnedIdentity
        let contentAfter = reference.contentKey

        XCTAssertEqual(
            identityBefore, identityAfter,
            "stable identity is what keeps a frame advance from being a material reassignment"
        )
        XCTAssertNotEqual(
            contentBefore, contentAfter,
            "the content key carries the selection, so renderer caches keyed on content do advance"
        )
    }

    func testResolvedFrameFollowsTheSelection() throws {
        let asset = try XCTUnwrap(makeAsset(frameCount: 3))
        let reference = TextureReference.animated(asset)

        XCTAssertEqual(reference.resolvedFrame, asset.frames[0])
        asset.frameIndex = 2
        XCTAssertEqual(reference.resolvedFrame, asset.frames[2])
        XCTAssertEqual(reference.residentFrames, asset.frames, "every frame stays resident, not just the current one")
    }

    func testCapturedSnapshotPinsTheFrameEvenIfTheHostAdvancesMidFrame() throws {
        let asset = try XCTUnwrap(makeAsset(frameCount: 3))
        let pinned = TextureReference.animated(asset).pinDynamicTextureForRenderFrame()

        asset.frameIndex = 2

        XCTAssertEqual(
            pinned.resolvedFrame, asset.frames[0],
            "a captured frame keeps the selection it was captured with, so consumers of one frame agree"
        )
        XCTAssertEqual(pinned.contentKey.animationFrameIndex, 0)
    }

    // MARK: - Scene integration

    /// Advancing must not bump any scene revision — that is what keeps it off the render-index rebuild
    /// path — and the material must not be reassigned.
    @MainActor
    func testAdvancingBumpsNoSceneRevisionAndKeepsMaterialIdentity() throws {
        let asset = try XCTUnwrap(makeAsset(frameCount: 3))
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 4), lookAt: .zero, fov: 60, far: 50)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        let material = TextureMaterial(diffuse: .animated(asset))
        scene.addMesh(name: "Animated", mesh: Primitives.quad(size: 2), material: material)

        let before = scene.revisions
        let beforeKey = PathTracerAccelerationKey(snapshot: SceneRenderSnapshot.make(scene: scene, camera: camera))
        asset.advance()
        let after = scene.revisions
        let afterKey = PathTracerAccelerationKey(snapshot: SceneRenderSnapshot.make(scene: scene, camera: camera))

        XCTAssertEqual(after.contentRevision, before.contentRevision, "no content revision bump")
        XCTAssertEqual(after.geometryRevision, before.geometryRevision)
        XCTAssertEqual(after.renderTransformRevision, before.renderTransformRevision)

        XCTAssertEqual(
            beforeKey.items.first?.material, afterKey.items.first?.material,
            "material identity is unchanged — this is not a content replacement"
        )
        XCTAssertNotEqual(beforeKey, afterKey, "but the frame did advance, so the traced image restarts")
    }

    /// The temporal-history policy from 013 must classify a frame advance as continuous: the same surface
    /// with new pixels reprojects, so ReSTIR/denoise/MetalFX history is kept rather than reset every frame.
    @MainActor
    func testFrameAdvanceIsNotATemporalDiscontinuity() throws {
        let asset = try XCTUnwrap(makeAsset(frameCount: 4))
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 4), lookAt: .zero, fov: 60, far: 50)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        let material = TextureMaterial(diffuse: .animated(asset))
        scene.addMesh(name: "Animated", mesh: Primitives.quad(size: 2), material: material)

        let before = PathTracerFrameKey(snapshot: SceneRenderSnapshot.make(scene: scene, camera: camera))
        asset.advance()
        let after = PathTracerFrameKey(snapshot: SceneRenderSnapshot.make(scene: scene, camera: camera))

        XCTAssertNotEqual(before, after)
        XCTAssertEqual(
            before.temporalContinuityKey, after.temporalContinuityKey,
            "cycling a texture must not persistently reset temporal history"
        )
    }

    @MainActor
    func testEveryFrameIsRetainedByTheActiveTextureSet() throws {
        let asset = try XCTUnwrap(makeAsset(frameCount: 3))
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 4), lookAt: .zero, fov: 60, far: 50)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        let material = TextureMaterial(diffuse: .animated(asset))
        scene.addMesh(name: "Animated", mesh: Primitives.quad(size: 2), material: material)

        let submission = SceneRenderCollector().collect(scene: scene, camera: camera)

        for frame in asset.frames {
            XCTAssertTrue(
                submission.activeTextureReferences.contains(frame),
                "a frame the animation is not currently showing must not be pruned — it would re-upload"
            )
        }
    }

    /// The reason the selection lives on the asset rather than on the material: the collect cache keys on
    /// scene revisions, which an animation advance deliberately does not bump, so the *submission* is
    /// reused. The raster path must still present the new frame.
    @MainActor
    func testRasterFrameSnapshotFollowsTheSelectionAcrossACollectCacheHit() throws {
        let asset = try XCTUnwrap(makeAsset(frameCount: 3))
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 4), lookAt: .zero, fov: 60, far: 50)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        let material = TextureMaterial(diffuse: .animated(asset))
        scene.addMesh(name: "Animated", mesh: Primitives.quad(size: 2), material: material)
        let collector = SceneRenderCollector()

        let firstSubmission = collector.collect(scene: scene, camera: camera)
        let firstSnapshot = RenderFrameSnapshot(submission: firstSubmission, camera: camera)
        let firstResolved = try resolvedDiffuse(of: firstSnapshot)

        asset.frameIndex = 2
        let secondSubmission = collector.collect(scene: scene, camera: camera)
        XCTAssertTrue(
            collector.lastCollectWasCacheHit,
            "an animation advance must not invalidate the collect cache — that is the whole point"
        )
        let secondSnapshot = RenderFrameSnapshot(submission: secondSubmission, camera: camera)
        let secondResolved = try resolvedDiffuse(of: secondSnapshot)

        XCTAssertEqual(firstResolved, asset.frames[0])
        XCTAssertEqual(
            secondResolved, asset.frames[2],
            "the raster path resolves the live selection even though the submission was reused"
        )
    }

    @MainActor
    private func resolvedDiffuse(of snapshot: RenderFrameSnapshot) throws -> TextureReference {
        let item = try XCTUnwrap(snapshot.visibleItems.first)
        guard case .texture(let texture) = item.material else {
            throw XCTSkip("expected a texture material")
        }
        return try XCTUnwrap(texture.diffuseTexture).resolvedFrame
    }

    // MARK: - Path tracer

    @MainActor
    func testEveryFrameIsPackedIntoTheAtlasAndTheSlotFollowsTheSelection() throws {
        let asset = try XCTUnwrap(makeAsset(frameCount: 3))
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 4), lookAt: .zero, fov: 60, far: 50)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        let material = TextureMaterial(diffuse: .animated(asset))
        scene.addMesh(name: "Animated", mesh: Primitives.quad(size: 2), material: material)

        let firstPack = MetalPathTracerPass.packAccelerationStructure(
            from: SceneRenderSnapshot.make(scene: scene, camera: camera)
        )
        XCTAssertEqual(
            firstPack.textureReferences.count, 3,
            "the whole frame set is packed, so selecting a frame is a slot change, not an upload"
        )
        let firstSlot = try XCTUnwrap(firstPack.triangles.first).textureSlots.x

        asset.frameIndex = 2
        let secondPack = MetalPathTracerPass.packAccelerationStructure(
            from: SceneRenderSnapshot.make(scene: scene, camera: camera)
        )
        let secondSlot = try XCTUnwrap(secondPack.triangles.first).textureSlots.x

        XCTAssertEqual(
            secondPack.textureReferences, firstPack.textureReferences,
            "the atlas reference list is unchanged — no repack"
        )
        XCTAssertNotEqual(firstSlot, secondSlot, "only the sampled slot moved")
        XCTAssertEqual(
            secondSlot,
            Float(try XCTUnwrap(firstPack.textureReferences.firstIndex(of: asset.frames[2]))),
            "and it points at the selected frame"
        )
    }

    @MainActor
    func testAtlasIsBuiltOnceForTheWholeFrameSet() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal device unavailable") }
        let asset = try XCTUnwrap(makeAsset(frameCount: 3))
        let atlas = MetalPathTracerTextureAtlas(device: device)
        let references = TextureReference.animated(asset).residentFrames

        XCTAssertNotNil(atlas.frame(for: references, allowsSynchronousBuild: true))
        XCTAssertEqual(atlas.rebuildCount, 1)

        for index in 0..<6 {
            asset.frameIndex = index
            XCTAssertNotNil(atlas.frame(for: references))
        }

        XCTAssertEqual(
            atlas.rebuildCount, 1,
            "cycling frames touches no atlas work at all — every frame was packed by the first build"
        )
    }

    // MARK: - Helpers

    /// Frames are distinct in-memory textures, so each resolves to its own cache entry and atlas slot.
    private func makeAsset(frameCount: Int, framesPerSecond: Float = 0) -> AnimatedTextureAsset? {
        let frames = (0..<frameCount).map { index -> TextureReference in
            let value = UInt8(40 + index * 40)
            let bytes: [UInt8] = Array(repeating: [value, value, value, UInt8(255)], count: 4).flatMap { $0 }
            let texture = DynamicTextureAsset(width: 2, height: 2, mipmapped: false, initialBytes: bytes)
            return TextureReference.dynamic(texture, colorEncoding: .linear)
        }
        return AnimatedTextureAsset(frames: frames, framesPerSecond: framesPerSecond)
    }
}

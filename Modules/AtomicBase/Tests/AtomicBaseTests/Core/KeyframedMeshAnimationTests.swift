import Metal
import XCTest
@testable import AtomicBase

/// Renderer-owned mesh animation for ray tracing.
///
/// Animation had no supported representation, so hosts expressed it by mutating identity — swapping
/// `MeshComponent.mesh` per frame. The renderer read that as the content having been replaced, which
/// invalidated caches and reset every temporal history, so an animated object never accumulated beyond
/// its first sample. These tests pin the two halves of the fix: a resource that animates *without*
/// changing mesh identity, and a stated policy for what a temporal history can be reprojected across.
final class KeyframedMeshAnimationTests: XCTestCase {

    // MARK: - Resource

    func testSampledFramesShareOneMeshIdentityAndTopology() throws {
        let keyframes = try XCTUnwrap(makeKeyframes(frameCount: 3))

        let first = keyframes.mesh(atFrame: 0)
        let second = keyframes.mesh(atFrame: 1)

        XCTAssertEqual(first.id, keyframes.id)
        XCTAssertEqual(
            second.id, first.id,
            "a frame advance must not change mesh identity — that is what invalidates per-mesh caches"
        )
        XCTAssertEqual(second.indices, first.indices, "topology is shared, not per frame")
        XCTAssertEqual(second.vertices.count, first.vertices.count)
        XCTAssertNotEqual(second.vertices, first.vertices, "the frames are actually different geometry")
    }

    func testFrameIndexWrapsInBothDirections() throws {
        let keyframes = try XCTUnwrap(makeKeyframes(frameCount: 4))

        XCTAssertEqual(keyframes.mesh(atFrame: 4).vertices, keyframes.mesh(atFrame: 0).vertices)
        XCTAssertEqual(keyframes.mesh(atFrame: -1).vertices, keyframes.mesh(atFrame: 3).vertices)
        XCTAssertEqual(keyframes.mesh(atNormalizedTime: 0).vertices, keyframes.mesh(atFrame: 0).vertices)
        XCTAssertEqual(keyframes.mesh(atNormalizedTime: 0.5).vertices, keyframes.mesh(atFrame: 2).vertices)
        XCTAssertEqual(keyframes.mesh(atNormalizedTime: 1).vertices, keyframes.mesh(atFrame: 0).vertices)
        XCTAssertEqual(keyframes.mesh(atNormalizedTime: .nan).vertices, keyframes.mesh(atFrame: 0).vertices)
    }

    func testFramesWithMismatchedTopologyAreRejected() {
        let white = Vector3(1, 1, 1)
        let three = (0..<3).map { Vertex(position: Vector3(Float($0), 0, 0), color: white) }
        let six = (0..<6).map { Vertex(position: Vector3(Float($0), 0, 0), color: white) }

        XCTAssertNil(
            KeyframedMesh(frames: [three, six]),
            "stable topology is a requirement — it is what makes per-vertex correspondence possible"
        )
        XCTAssertNil(KeyframedMesh(frames: []))
        XCTAssertNil(KeyframedMesh(frames: [three], indices: [0, 1, 9]), "out-of-range indices are rejected")
    }

    @MainActor
    func testAdvancingAFrameBumpsContentButNotTopology() throws {
        let keyframes = try XCTUnwrap(makeKeyframes(frameCount: 2))
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 5), lookAt: .zero, fov: 60, far: 50)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        let node = scene.addMesh(name: "Animated", mesh: keyframes.mesh(atFrame: 0), material: BasicMaterial())
        let meshComponent = try XCTUnwrap(node.getComponent(MeshComponent.self))

        let before = SceneRenderSnapshot.make(scene: scene, camera: camera)
        meshComponent.mesh = keyframes.mesh(atFrame: 1)
        let after = SceneRenderSnapshot.make(scene: scene, camera: camera)

        let beforeItem = try XCTUnwrap(before.items.first)
        let afterItem = try XCTUnwrap(after.items.first)
        XCTAssertEqual(afterItem.meshID, beforeItem.meshID)
        XCTAssertNotEqual(
            afterItem.meshContentVersion, beforeItem.meshContentVersion,
            "the acceleration structure must know this object's geometry changed"
        )
        XCTAssertEqual(
            afterItem.meshTopologyVersion, beforeItem.meshTopologyVersion,
            "topology holds, so per-vertex correspondence survives the advance"
        )
    }

    // MARK: - Temporal-history policy

    @MainActor
    func testKeyframeAdvanceIsNotATemporalDiscontinuity() throws {
        let keyframes = try XCTUnwrap(makeKeyframes(frameCount: 2))
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 5), lookAt: .zero, fov: 60, far: 50)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        let node = scene.addMesh(name: "Animated", mesh: keyframes.mesh(atFrame: 0), material: BasicMaterial())
        let meshComponent = try XCTUnwrap(node.getComponent(MeshComponent.self))

        let before = PathTracerFrameKey(snapshot: SceneRenderSnapshot.make(scene: scene, camera: camera))
        meshComponent.mesh = keyframes.mesh(atFrame: 1)
        let after = PathTracerFrameKey(snapshot: SceneRenderSnapshot.make(scene: scene, camera: camera))

        XCTAssertNotEqual(before, after, "the image changed, so progressive accumulation still restarts")
        XCTAssertEqual(
            before.temporalContinuityKey, after.temporalContinuityKey,
            "but the surfaces correspond, so reprojecting histories (ReSTIR, denoiser, MetalFX) are kept"
        )
    }

    @MainActor
    func testRigidMotionIsNotATemporalDiscontinuity() throws {
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 5), lookAt: .zero, fov: 60, far: 50)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        let mover = scene.addMesh(name: "Mover", mesh: Primitives.cube(size: 1), material: BasicMaterial())

        let before = PathTracerFrameKey(snapshot: SceneRenderSnapshot.make(scene: scene, camera: camera))
        mover.position = Vector3(0.4, 0, 0)
        let after = PathTracerFrameKey(snapshot: SceneRenderSnapshot.make(scene: scene, camera: camera))

        XCTAssertNotEqual(before, after)
        XCTAssertEqual(
            before.temporalContinuityKey, after.temporalContinuityKey,
            "per-object motion vectors exist to reproject rigid movers; resetting history discarded them"
        )
    }

    @MainActor
    func testTopologyChangeAndMeshSetChangeAreTemporalDiscontinuities() throws {
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 5), lookAt: .zero, fov: 60, far: 50)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        let node = scene.addMesh(name: "Animated", mesh: Primitives.cube(size: 1), material: BasicMaterial())
        let meshComponent = try XCTUnwrap(node.getComponent(MeshComponent.self))

        let before = PathTracerFrameKey(snapshot: SceneRenderSnapshot.make(scene: scene, camera: camera))
        meshComponent.mesh.indices = Array(meshComponent.mesh.indices.dropLast(3))
        let topologyChanged = PathTracerFrameKey(snapshot: SceneRenderSnapshot.make(scene: scene, camera: camera))
        XCTAssertNotEqual(
            before.temporalContinuityKey, topologyChanged.temporalContinuityKey,
            "a topology change has no per-vertex correspondence — it is a cut"
        )

        scene.addMesh(name: "Added", mesh: Primitives.cube(size: 1), material: BasicMaterial())
        let meshSetChanged = PathTracerFrameKey(snapshot: SceneRenderSnapshot.make(scene: scene, camera: camera))
        XCTAssertNotEqual(
            topologyChanged.temporalContinuityKey, meshSetChanged.temporalContinuityKey,
            "an added object is a cut"
        )
    }

    @MainActor
    func testMaterialIdentityChangeIsATemporalDiscontinuity() throws {
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 5), lookAt: .zero, fov: 60, far: 50)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        let material = TextureMaterial(diffuse: .file(URL(fileURLWithPath: "/tmp/atomic-anim-0.png")))
        scene.addMesh(name: "Textured", mesh: Primitives.quad(size: 2), material: material)

        let before = PathTracerFrameKey(snapshot: SceneRenderSnapshot.make(scene: scene, camera: camera))
        material.diffuseTexture = .file(URL(fileURLWithPath: "/tmp/atomic-anim-1.png"))
        let after = PathTracerFrameKey(snapshot: SceneRenderSnapshot.make(scene: scene, camera: camera))

        XCTAssertNotEqual(
            before.temporalContinuityKey, after.temporalContinuityKey,
            "swapping in a different texture is a content replacement, not an animation advance"
        )
    }

    @MainActor
    func testDynamicTextureContentAdvanceIsNotATemporalDiscontinuity() throws {
        let asset = DynamicTextureAsset(
            width: 2, height: 2, mipmapped: false,
            initialBytes: Array(repeating: UInt8(64), count: 16)
        )
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 5), lookAt: .zero, fov: 60, far: 50)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        let material = TextureMaterial(diffuse: .dynamic(asset, colorEncoding: .linear))
        scene.addMesh(name: "Animated surface", mesh: Primitives.quad(size: 2), material: material)

        let before = PathTracerFrameKey(snapshot: SceneRenderSnapshot.make(scene: scene, camera: camera))
        XCTAssertTrue(asset.replaceSlice(Array(repeating: UInt8(200), count: 16)))
        let after = PathTracerFrameKey(snapshot: SceneRenderSnapshot.make(scene: scene, camera: camera))

        XCTAssertNotEqual(before, after, "the surface looks different, so accumulation restarts")
        XCTAssertEqual(
            before.temporalContinuityKey, after.temporalContinuityKey,
            "the same surface with new content reprojects — cycling a texture must not churn history"
        )
    }

    // MARK: - Accumulation under a paused clock

    /// A host that holds its animation clock still (the `.manual` time source pattern) renders identical
    /// frames, so progressive accumulation climbs instead of restarting — the deterministic way to get a
    /// converged still out of an animated scene.
    @MainActor
    func testPausedAnimationLetsAccumulationClimb() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal device unavailable") }
        let library = try makeAtomicBaseLibrary(device: device)
        let queue = try XCTUnwrap(device.makeCommandQueue())
        let cache = MetalResourceCache(device: device)
        let pass = MetalPathTracerPass(device: device, maximumDimension: 32, frameSlotCount: 1)
        try pass.configure(library: library)

        let keyframes = try XCTUnwrap(makeKeyframes(frameCount: 4))
        let scene = Scene(environment: SceneEnvironment(
            background: .color(Vector3(0.02, 0.02, 0.03), colorEncoding: .linear),
            ambientLight: .color(Vector3(0.2, 0.2, 0.2))
        ))
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 6), lookAt: .zero, fov: 60, far: 100)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        let node = scene.addMesh(name: "Animated", mesh: keyframes.mesh(atFrame: 0), material: BasicMaterial())
        let meshComponent = try XCTUnwrap(node.getComponent(MeshComponent.self))

        // Running: every frame advances a keyframe, so every frame is a fresh single sample.
        var runningSampleCounts: [Int] = []
        for frame in 0..<4 {
            meshComponent.mesh = keyframes.mesh(atFrame: frame)
            runningSampleCounts.append(
                try renderFrame(pass: pass, scene: scene, camera: camera, queue: queue, cache: cache)
                    .pathTracerSampleCount
            )
        }
        XCTAssertEqual(runningSampleCounts, [1, 1, 1, 1], "an advancing animation is 1 sample per frame")

        // Paused: the host stops advancing its clock. Nothing about the frame changes, so accumulation
        // climbs sample by sample.
        var pausedSampleCounts: [Int] = []
        for _ in 0..<4 {
            pausedSampleCounts.append(
                try renderFrame(pass: pass, scene: scene, camera: camera, queue: queue, cache: cache)
                    .pathTracerSampleCount
            )
        }
        // The first held frame is the *second* sample of the last animated frame, so the run starts at 2.
        XCTAssertEqual(
            pausedSampleCounts, [2, 3, 4, 5],
            "a held animation clock converges — pausing is how an animated scene produces a clean still"
        )
    }

    // MARK: - Helpers

    private func makeKeyframes(frameCount: Int) -> KeyframedMesh? {
        let white = Vector3(1, 1, 1)
        let frames = (0..<frameCount).map { frame -> [Vertex] in
            let bulge = Float(frame) * 0.25
            return [
                Vertex(position: Vector3(-1, -1, 0), color: white, uv: Vector2(0, 0)),
                Vertex(position: Vector3(1, -1, 0), color: white, uv: Vector2(1, 0)),
                Vertex(position: Vector3(0, 1 + bulge, 0), color: white, uv: Vector2(0.5, 1))
            ]
        }
        return KeyframedMesh(frames: frames, indices: [0, 1, 2])
    }

    @MainActor
    private func renderFrame(
        pass: MetalPathTracerPass,
        scene: Scene,
        camera: CameraComponent,
        queue: MTLCommandQueue,
        cache: MetalResourceCache
    ) throws -> RendererStats {
        let snapshot = SceneRenderSnapshot.make(scene: scene, camera: camera)
        let commandBuffer = try XCTUnwrap(queue.makeCommandBuffer())
        var stats = RendererStats()
        _ = try XCTUnwrap(pass.render(
            snapshot: snapshot,
            requestedWidth: 32,
            requestedHeight: 32,
            exposure: 0,
            toneMappingMode: .none,
            frameSlot: 0,
            commandBuffer: commandBuffer,
            resourceCache: cache,
            stats: &stats
        ))
        commandBuffer.commit()
        commandBuffer.waitUntilCompleted()
        XCTAssertNil(commandBuffer.error)
        return stats
    }

    private func makeAtomicBaseLibrary(device: MTLDevice) throws -> MTLLibrary {
        let testBundle = Bundle(for: KeyframedMeshAnimationTests.self)
        for bundle in [testBundle, Bundle.main] {
            if let resourceURL = bundle.url(forResource: "Atomic_AtomicBase", withExtension: "bundle"),
               let resourceBundle = Bundle(url: resourceURL),
               let library = try? device.makeDefaultLibrary(bundle: resourceBundle) {
                return library
            }
            if let library = try? device.makeDefaultLibrary(bundle: bundle) {
                return library
            }
        }
        throw XCTSkip("AtomicBase Metal library unavailable")
    }
}

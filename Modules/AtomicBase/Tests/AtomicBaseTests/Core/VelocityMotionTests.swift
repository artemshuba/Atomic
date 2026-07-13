import CoreGraphics
import XCTest
import Metal
import simd
@testable import AtomicBase

/// Raster velocity / motion-vector target.
///
/// Covers the shared per-object motion policy (``ObjectMotionTracker`` — one policy for the PT
/// motion AOV and the raster velocity pass) and the GPU velocity pass driven
/// directly at pass level: a static scene writes zero motion, a camera translation writes the
/// analytic camera-reprojection delta, and a rigid mover under a static camera writes its
/// per-object delta (which camera-only motion vectors would miss entirely).
@MainActor
final class VelocityMotionTests: XCTestCase {

    // MARK: - ObjectMotionTracker policy

    private final class IdentityToken {}

    private func objectID(_ token: IdentityToken) -> RendererObjectID {
        RendererObjectID(rawValue: ObjectIdentifier(token))
    }

    /// Applies a tracker frame for `(id, world, version)` triples and returns the sparse deltas.
    private func advance(
        _ tracker: inout ObjectMotionTracker,
        _ items: [(IdentityToken, Matrix4x4, UInt64)]
    ) -> [Int: Matrix4x4] {
        tracker.advanceAndComputeDeltas(itemCount: items.count) { index in
            ObjectMotionTracker.Item(
                objectID: objectID(items[index].0),
                worldMatrix: items[index].1,
                meshContentVersion: items[index].2
            )
        }
    }

    func testTrackerFirstFrameProducesNoDeltas() {
        var tracker = ObjectMotionTracker()
        let a = IdentityToken()
        let deltas = advance(&tracker, [(a, Matrix4x4.translation(Vector3(1, 2, 3)), 1)])
        XCTAssertTrue(deltas.isEmpty, "a first-seen object must reproject onto itself (camera-only motion)")
    }

    func testTrackerStaticObjectProducesNoDelta() {
        var tracker = ObjectMotionTracker()
        let a = IdentityToken()
        let world = Matrix4x4.translation(Vector3(1, 0, 0))
        _ = advance(&tracker, [(a, world, 1)])
        let deltas = advance(&tracker, [(a, world, 1)])
        XCTAssertTrue(deltas.isEmpty, "an unchanged transform must not pay a delta (identity omitted)")
    }

    /// The rigid-mover delta must map a current-frame world point back to its previous-frame
    /// position: `delta * (curWorld * p) == prevWorld * p`.
    func testTrackerRigidMoverDeltaMapsCurrentPointToPreviousPosition() {
        var tracker = ObjectMotionTracker()
        let a = IdentityToken()
        let prevWorld = Matrix4x4.translation(Vector3(0, 1, 0))
        let curWorld = Matrix4x4.translation(Vector3(2, 1, 0)) * Matrix4x4.rotationY(0.3)
        _ = advance(&tracker, [(a, prevWorld, 7)])
        let deltas = advance(&tracker, [(a, curWorld, 7)])

        let delta = try? XCTUnwrap(deltas[0], "a moved rigid object must produce a delta")
        guard let delta else { return }
        let p = SIMD4<Float>(0.25, -0.5, 0.75, 1)
        let current = curWorld.metalSIMD * p
        let reprojected = delta.metalSIMD * current
        let expected = prevWorld.metalSIMD * p
        for lane in 0..<3 {
            XCTAssertEqual(reprojected[lane], expected[lane], accuracy: 1e-4,
                           "delta must map the current world point to its previous-frame position (lane \(lane))")
        }
    }

    func testTrackerDeformerFallsBackToCameraOnlyMotion() {
        var tracker = ObjectMotionTracker()
        let a = IdentityToken()
        _ = advance(&tracker, [(a, Matrix4x4.translation(Vector3(0, 0, 0)), 1)])
        // Transform changed AND the mesh content version changed → no per-vertex correspondence,
        // so the policy is camera-only (no delta), with history rejection covering the rest.
        let deltas = advance(&tracker, [(a, Matrix4x4.translation(Vector3(1, 0, 0)), 2)])
        XCTAssertTrue(deltas.isEmpty, "a deforming mesh must fall back to camera-only motion")
    }

    func testTrackerResetAndRemovalRestartObjectsAsNew() {
        var tracker = ObjectMotionTracker()
        let a = IdentityToken()
        let b = IdentityToken()
        _ = advance(&tracker, [(a, Matrix4x4.translation(Vector3(0, 0, 0)), 1),
                               (b, Matrix4x4.translation(Vector3(5, 0, 0)), 1)])

        // `b` disappears for one frame; `a` moves after a reset.
        tracker.reset()
        let afterReset = advance(&tracker, [(a, Matrix4x4.translation(Vector3(1, 0, 0)), 1)])
        XCTAssertTrue(afterReset.isEmpty, "reset must restart every object as new (identity delta)")

        // `b` re-appears moved — but it was dropped while absent, so it is new again, not a mover.
        let afterReturn = advance(&tracker, [(a, Matrix4x4.translation(Vector3(1, 0, 0)), 1),
                                             (b, Matrix4x4.translation(Vector3(9, 0, 0)), 1)])
        XCTAssertTrue(afterReturn.isEmpty, "a re-added object must restart as new, not reproject across its absence")
    }

    // MARK: - GPU uniform layout guards

    func testVelocityUniformLayouts() {
        XCTAssertEqual(MemoryLayout<GPUVelocityFrameUniforms>.stride, 144, "float4x4 ×2 + float4 (MSL layout)")
        XCTAssertEqual(MemoryLayout<GPUVelocityFrameUniforms>.alignment, 16)
        XCTAssertEqual(MemoryLayout<GPUVelocityDrawUniforms>.stride, 128, "float4x4 ×2 (MSL layout)")
        XCTAssertEqual(MemoryLayout<GPUVelocityDrawUniforms>.alignment, 16)
    }

    // MARK: - GPU velocity pass

    private struct Harness {
        let device: MTLDevice
        let queue: MTLCommandQueue
        let pass: MetalVelocityPass
        let resourceCache: MetalResourceCache
    }

    private func makeHarness() throws -> Harness {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal device unavailable") }
        let queue = try XCTUnwrap(device.makeCommandQueue())
        let library = try makeAtomicBaseLibrary(device: device)
        let pass = MetalVelocityPass(device: device)
        try pass.configure(library: library)
        return Harness(device: device, queue: queue, pass: pass, resourceCache: MetalResourceCache(device: device))
    }

    /// One-cube scene: camera at `cameraPosition` looking at the origin, unit cube at `cubePosition`.
    private func makeScene(
        cameraPosition: Vector3 = Vector3(0, 0, 3),
        cubePosition: Vector3 = .zero
    ) -> (scene: Scene, camera: CameraComponent, cube: Node) {
        let scene = Scene()
        let cameraNode = scene.addCamera(position: cameraPosition, lookAt: .zero, fov: 60)
        let camera = cameraNode.getComponent(CameraComponent.self)!
        let cube = scene.addMesh(
            name: "MotionCube", mesh: Primitives.cube(size: 1),
            material: BasicMaterial(), position: cubePosition
        )
        return (scene, camera, cube)
    }

    private let targetSize = 64

    /// Encodes one velocity frame for `snapshot` and waits for completion.
    private func encodeFrame(_ harness: Harness, snapshot: RenderFrameSnapshot) throws {
        var stats = RendererStats()
        for item in snapshot.visibleItems {
            XCTAssertTrue(harness.resourceCache.hasValidBuffers(for: item.mesh), "test must pre-upload buffers")
        }
        let cmd = try XCTUnwrap(harness.queue.makeCommandBuffer())
        let encoded = harness.pass.encode(
            items: snapshot.visibleItems.hot,
            viewProjection: snapshot.camera.viewProjectionMatrix,
            width: targetSize,
            height: targetSize,
            resourceCache: harness.resourceCache,
            commandBuffer: cmd,
            stats: &stats
        )
        XCTAssertTrue(encoded, "velocity pass must encode once configured")
        cmd.commit()
        cmd.waitUntilCompleted()
    }

    private func uploadBuffers(_ harness: Harness, scene: Scene) {
        var stats = RendererStats()
        for node in scene.root.children {
            guard let meshComponent = node.getComponent(MeshComponent.self) else { continue }
            _ = harness.resourceCache.uploadBuffers(
                for: MetalMeshBufferUploadRequest(mesh: meshComponent.mesh), stats: &stats)
        }
    }

    /// Projects a world point to y-down pixel coordinates through `viewProjection` (the same
    /// mapping the velocity fragment shader applies).
    private func pixel(of point: Vector3, viewProjection: Matrix4x4) -> SIMD2<Float> {
        let clip = viewProjection.metalSIMD * SIMD4<Float>(point.x, point.y, point.z, 1)
        let ndc = SIMD2<Float>(clip.x / clip.w, clip.y / clip.w)
        return SIMD2<Float>((ndc.x * 0.5 + 0.5) * Float(targetSize),
                            (0.5 - ndc.y * 0.5) * Float(targetSize))
    }

    private func readMotion(_ harness: Harness, x: Int, y: Int) throws -> SIMD2<Float> {
        let texture = try XCTUnwrap(harness.pass.motionTexture)
        let bytesPerRow = texture.width * 2 * MemoryLayout<Float16>.stride
        let buffer = try XCTUnwrap(harness.device.makeBuffer(length: bytesPerRow * texture.height, options: .storageModeShared))
        let cmd = try XCTUnwrap(harness.queue.makeCommandBuffer())
        let blit = try XCTUnwrap(cmd.makeBlitCommandEncoder())
        blit.copy(from: texture, sourceSlice: 0, sourceLevel: 0, sourceOrigin: MTLOrigin(x: 0, y: 0, z: 0),
                  sourceSize: MTLSize(width: texture.width, height: texture.height, depth: 1),
                  to: buffer, destinationOffset: 0, destinationBytesPerRow: bytesPerRow,
                  destinationBytesPerImage: bytesPerRow * texture.height)
        blit.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()
        let pointer = buffer.contents().bindMemory(to: Float16.self, capacity: texture.width * texture.height * 2)
        let base = (y * texture.width + x) * 2
        return SIMD2<Float>(Float(pointer[base]), Float(pointer[base + 1]))
    }

    /// A static scene with a static camera must write exactly zero motion — on the object and on
    /// the background (clear value) alike. This is the "TAA history is valid at rest" contract.
    func testStaticSceneWritesZeroMotion() throws {
        let harness = try makeHarness()
        let (scene, camera, _) = makeScene()
        uploadBuffers(harness, scene: scene)

        let snapshot = RenderFrameSnapshot.make(scene: scene, camera: camera)
        try encodeFrame(harness, snapshot: snapshot)
        try encodeFrame(harness, snapshot: snapshot)

        let center = try readMotion(harness, x: targetSize / 2, y: targetSize / 2)
        XCTAssertEqual(center.x, 0, accuracy: 1e-3, "static object must carry zero motion")
        XCTAssertEqual(center.y, 0, accuracy: 1e-3)
        let corner = try readMotion(harness, x: 1, y: 1)
        XCTAssertEqual(corner.x, 0, accuracy: 1e-3, "background must keep the zero clear value")
        XCTAssertEqual(corner.y, 0, accuracy: 1e-3)
    }

    /// Camera translation: every covered pixel must carry the analytic camera-reprojection delta
    /// (`prevPixel - curPixel` for the surface point), matching the PT motion AOV convention.
    func testCameraTranslationWritesReprojectionDelta() throws {
        let harness = try makeHarness()
        let (scene, camera, _) = makeScene()
        uploadBuffers(harness, scene: scene)

        let first = RenderFrameSnapshot.make(scene: scene, camera: camera)
        try encodeFrame(harness, snapshot: first)

        // Move the camera right; the cube slides left on screen → prevPixel is to the RIGHT of
        // curPixel → motion.x > 0.
        camera.node?.position = Vector3(0.4, 0, 3)
        let second = RenderFrameSnapshot.make(scene: scene, camera: camera)
        try encodeFrame(harness, snapshot: second)

        // The cube's front-face center sits at z = +0.5 facing the camera.
        let surfacePoint = Vector3(0, 0, 0.5)
        let currentPixel = pixel(of: surfacePoint, viewProjection: second.camera.viewProjectionMatrix)
        let previousPixel = pixel(of: surfacePoint, viewProjection: first.camera.viewProjectionMatrix)
        let expected = previousPixel - currentPixel
        XCTAssertGreaterThan(expected.x, 1, "test setup: the camera move must produce over a pixel of motion")

        let sampled = try readMotion(harness, x: Int(currentPixel.x.rounded()), y: Int(currentPixel.y.rounded()))
        XCTAssertEqual(sampled.x, expected.x, accuracy: 1.0, "camera reprojection delta (x)")
        XCTAssertEqual(sampled.y, expected.y, accuracy: 1.0, "camera reprojection delta (y)")
    }

    /// A rigid mover under a static camera: camera-only motion vectors would be zero here — the
    /// per-object previous transform (shared `ObjectMotionTracker` policy) must supply the delta.
    func testRigidMoverWritesPerObjectMotionUnderStaticCamera() throws {
        let harness = try makeHarness()
        let (scene, camera, cube) = makeScene()
        uploadBuffers(harness, scene: scene)

        let first = RenderFrameSnapshot.make(scene: scene, camera: camera)
        try encodeFrame(harness, snapshot: first)

        cube.position = Vector3(0.3, 0, 0)
        let second = RenderFrameSnapshot.make(scene: scene, camera: camera)
        try encodeFrame(harness, snapshot: second)

        // The tracked front-face center moved from (0,0,0.5) to (0.3,0,0.5) in world space.
        let vp = second.camera.viewProjectionMatrix
        let currentPixel = pixel(of: Vector3(0.3, 0, 0.5), viewProjection: vp)
        let previousPixel = pixel(of: Vector3(0, 0, 0.5), viewProjection: vp)
        let expected = previousPixel - currentPixel
        XCTAssertLessThan(expected.x, -1, "test setup: the mover must produce over a pixel of motion")

        let sampled = try readMotion(harness, x: Int(currentPixel.x.rounded()), y: Int(currentPixel.y.rounded()))
        XCTAssertEqual(sampled.x, expected.x, accuracy: 1.0, "per-object motion delta (x)")
        XCTAssertEqual(sampled.y, expected.y, accuracy: 1.0, "per-object motion delta (y)")
        XCTAssertGreaterThan(abs(sampled.x), 1, "camera-only motion would read zero — the per-object delta must not")
    }

    /// `invalidateHistory` drops both the previous view-projection and the per-object tracking:
    /// the frame after an invalidation reprojects onto itself (zero motion) even though the camera
    /// and the object both moved since the last encoded frame.
    func testInvalidateHistoryZeroesTheNextFrame() throws {
        let harness = try makeHarness()
        let (scene, camera, cube) = makeScene()
        uploadBuffers(harness, scene: scene)

        try encodeFrame(harness, snapshot: RenderFrameSnapshot.make(scene: scene, camera: camera))

        camera.node?.position = Vector3(0.5, 0.2, 3)
        cube.position = Vector3(0.2, 0, 0)
        harness.pass.invalidateHistory()
        let snapshot = RenderFrameSnapshot.make(scene: scene, camera: camera)
        try encodeFrame(harness, snapshot: snapshot)

        let currentPixel = pixel(of: Vector3(0.2, 0, 0.5), viewProjection: snapshot.camera.viewProjectionMatrix)
        let sampled = try readMotion(harness, x: Int(currentPixel.x.rounded()), y: Int(currentPixel.y.rounded()))
        XCTAssertEqual(sampled.x, 0, accuracy: 1e-3, "after invalidation the frame must reproject onto itself")
        XCTAssertEqual(sampled.y, 0, accuracy: 1e-3)
    }

    // MARK: - Helpers

    // MARK: - Instanced velocity parity

    /// A grid of cubes sharing one mesh + one material, so the collector marks them instance-eligible
    /// and the planner batches adjacent same-mesh runs.
    private func makeInstancedScene(cubeCount: Int) -> (scene: Scene, camera: CameraComponent) {
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 8), lookAt: .zero, fov: 60)
        let camera = cameraNode.getComponent(CameraComponent.self)!
        let mesh = Primitives.cube(size: 0.6)
        let material = BasicMaterial(color: Vector3(0.6, 0.6, 0.6))
        for i in 0..<cubeCount {
            let x = Float(i % 5) - 2
            let y = Float(i / 5) - 1
            scene.addMesh(name: "Cube\(i)", mesh: mesh, material: material, position: Vector3(x, y, 0))
        }
        return (scene, camera)
    }

    private func snapshot(scene: Scene, camera: CameraComponent) -> RenderFrameSnapshot {
        RenderFrameSnapshot(
            submission: SceneRenderCollector().collect(scene: scene, camera: camera),
            camera: camera,
            target: RenderFrameTargetSnapshot(width: targetSize, height: targetSize))
    }

    /// Encodes one velocity frame with an explicit instancing choice and returns the physical draw count.
    @discardableResult
    private func encodeFrame(_ harness: Harness, snapshot: RenderFrameSnapshot, usesInstancing: Bool) throws -> Int {
        var stats = RendererStats()
        let cmd = try XCTUnwrap(harness.queue.makeCommandBuffer())
        let encoded = harness.pass.encode(
            items: snapshot.visibleItems.hot,
            viewProjection: snapshot.camera.viewProjectionMatrix,
            width: targetSize, height: targetSize,
            resourceCache: harness.resourceCache,
            frameSlot: 0, usesInstancing: usesInstancing,
            commandBuffer: cmd, stats: &stats)
        XCTAssertTrue(encoded)
        cmd.commit()
        cmd.waitUntilCompleted()
        return stats.drawCallCount
    }

    private func readFullMotion(_ harness: Harness) throws -> [SIMD2<Float>] {
        let texture = try XCTUnwrap(harness.pass.motionTexture)
        let bytesPerRow = texture.width * 2 * MemoryLayout<Float16>.stride
        let buffer = try XCTUnwrap(harness.device.makeBuffer(length: bytesPerRow * texture.height, options: .storageModeShared))
        let cmd = try XCTUnwrap(harness.queue.makeCommandBuffer())
        let blit = try XCTUnwrap(cmd.makeBlitCommandEncoder())
        blit.copy(from: texture, sourceSlice: 0, sourceLevel: 0, sourceOrigin: MTLOrigin(x: 0, y: 0, z: 0),
                  sourceSize: MTLSize(width: texture.width, height: texture.height, depth: 1),
                  to: buffer, destinationOffset: 0, destinationBytesPerRow: bytesPerRow,
                  destinationBytesPerImage: bytesPerRow * texture.height)
        blit.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()
        let count = texture.width * texture.height
        let pointer = buffer.contents().bindMemory(to: Float16.self, capacity: count * 2)
        return (0..<count).map { SIMD2<Float>(Float(pointer[$0 * 2]), Float(pointer[$0 * 2 + 1])) }
    }

    /// The instanced velocity path (adjacent same-mesh runs as one draw) must produce byte-identical
    /// motion to the scalar path — the per-vertex projection math is shared — while collapsing the
    /// draw count. Camera translates between frame 1 and frame 2, so motion is non-zero everywhere
    /// geometry covers; both paths must agree pixel-for-pixel.
    func testInstancedVelocityMatchesScalarAndCollapsesDraws() throws {
        let cubeCount = 15

        // Scalar reference: fresh pass, frame 1 (near) then frame 2 (translated camera).
        let scalarHarness = try makeHarness()
        let (scalarScene, scalarCamera) = makeInstancedScene(cubeCount: cubeCount)
        uploadBuffers(scalarHarness, scene: scalarScene)
        try encodeFrame(scalarHarness, snapshot: snapshot(scene: scalarScene, camera: scalarCamera), usesInstancing: false)
        scalarCamera.node?.position = Vector3(0.7, 0.3, 8)
        let scalarDraws = try encodeFrame(scalarHarness, snapshot: snapshot(scene: scalarScene, camera: scalarCamera), usesInstancing: false)
        let scalarMotion = try readFullMotion(scalarHarness)

        // Instanced: identical scene + camera path, instancing on.
        let instHarness = try makeHarness()
        let (instScene, instCamera) = makeInstancedScene(cubeCount: cubeCount)
        uploadBuffers(instHarness, scene: instScene)
        try encodeFrame(instHarness, snapshot: snapshot(scene: instScene, camera: instCamera), usesInstancing: true)
        instCamera.node?.position = Vector3(0.7, 0.3, 8)
        let instDraws = try encodeFrame(instHarness, snapshot: snapshot(scene: instScene, camera: instCamera), usesInstancing: true)
        let instMotion = try readFullMotion(instHarness)

        XCTAssertEqual(scalarDraws, cubeCount, "scalar path draws one call per cube")
        XCTAssertLessThan(instDraws, scalarDraws, "instancing must collapse adjacent same-mesh cubes into fewer draws")
        XCTAssertGreaterThan(instMotion.reduce(0) { $0 + abs($1.x) + abs($1.y) }, 0, "camera motion must be non-zero")
        XCTAssertEqual(instMotion.count, scalarMotion.count)
        for i in 0..<instMotion.count {
            XCTAssertEqual(instMotion[i].x, scalarMotion[i].x, accuracy: 0.001, "motion.x differs at pixel \(i)")
            XCTAssertEqual(instMotion[i].y, scalarMotion[i].y, accuracy: 0.001, "motion.y differs at pixel \(i)")
        }
    }

    private func makeAtomicBaseLibrary(device: MTLDevice) throws -> MTLLibrary {
        for bundle in [Bundle(for: VelocityMotionTests.self), Bundle.main] {
            if let url = bundle.url(forResource: "Atomic_AtomicBase", withExtension: "bundle"),
               let resourceBundle = Bundle(url: url),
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

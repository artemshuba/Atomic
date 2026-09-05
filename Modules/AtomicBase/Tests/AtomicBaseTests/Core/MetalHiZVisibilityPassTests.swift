//
//  MetalHiZVisibilityPassTests.swift
//  AtomicBaseTests
//

import XCTest
import Metal
@testable import AtomicBase

@MainActor
final class MetalHiZVisibilityPassTests: XCTestCase {
    // MARK: - Layout

    func testGPUStructLayoutMatchesShader() {
        // Must match HiZVisibility.metal (all fields 4 bytes, no padding).
        XCTAssertEqual(MemoryLayout<GPUVisibilityCandidate>.stride, 40)
        XCTAssertEqual(MemoryLayout<GPUVisibilityResult>.stride, 20)
    }

    // MARK: - GPU classification harness

    private struct Harness {
        let queue: MTLCommandQueue
        let pyramidPass: MetalHiZPyramidPass
        let visibilityPass: MetalHiZVisibilityPass
        let device: MTLDevice
    }

    private func makeHarness() throws -> Harness {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal device unavailable") }
        let queue = try XCTUnwrap(device.makeCommandQueue())
        let library = try makeAtomicBaseLibrary(device: device)
        let pyramidPass = MetalHiZPyramidPass(device: device, storageMode: .shared)
        try pyramidPass.configure(library: library)
        let visibilityPass = MetalHiZVisibilityPass(device: device, frameSlotCount: 1)
        try visibilityPass.configure(library: library)
        return Harness(queue: queue, pyramidPass: pyramidPass, visibilityPass: visibilityPass, device: device)
    }

    // GPU visibility read-back (debugResults/debugCounts) is a DEBUG-only source seam; these
    // read-back-driven tests compile only in DEBUG (they run in the normal `swift test` debug path).
    #if DEBUG
    /// Builds a pyramid from a known r32Float depth field, classifies `candidates`, and returns the
    /// per-candidate results + aggregate counts.
    private func classify(_ harness: Harness, width: Int, height: Int, depths: [Float],
                          candidates: [GPUVisibilityCandidate]) throws
        -> (results: [GPUVisibilityResult], counts: (visible: UInt32, occluded: UInt32, unknown: UInt32)) {
        let source = try makeColorSource(harness.device, width: width, height: height, values: depths)
        let cmd = try XCTUnwrap(harness.queue.makeCommandBuffer())
        harness.pyramidPass.build(source: source, commandBuffer: cmd)
        let pyramid = try XCTUnwrap(harness.pyramidPass.pyramidTexture)
        harness.visibilityPass.classify(
            candidates: candidates, pyramid: pyramid,
            mip0Width: width, mip0Height: height, mipCount: harness.pyramidPass.mipCount,
            frameSlot: 0, commandBuffer: cmd)
        cmd.commit()
        cmd.waitUntilCompleted()
        return (harness.visibilityPass.debugResults(frameSlot: 0, count: candidates.count),
                harness.visibilityPass.debugCounts(frameSlot: 0))
    }

    private func candidate(_ index: Int, _ minX: Float, _ minY: Float, _ maxX: Float, _ maxY: Float,
                           nearest: Float, keep: Bool = false) -> GPUVisibilityCandidate {
        var c = GPUVisibilityCandidate()
        c.renderItemIndex = UInt32(index)
        c.minX = minX; c.minY = minY; c.maxX = maxX; c.maxY = maxY
        c.nearestDepth = nearest
        c.flags = keep ? GPUVisibilityCandidate.keepFlag : 0
        return c
    }

    // MARK: - Tests

    func testPaddingMutationUpdatesSnapshotCandidatesAndRejectsPreviousOcclusion() throws {
        let harness = try makeHarness()
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 10), lookAt: .zero, fov: 60, far: 100)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        let node = scene.addMesh(name: "Padded", mesh: Primitives.cube(), material: BasicMaterial())
        let component = try XCTUnwrap(node.getComponent(MeshComponent.self))
        let collector = SceneRenderCollector()
        collector.useSpatialIndex = true
        let matrix = camera.projectionMatrix * camera.viewMatrix
        let projector = ScreenSpaceProjector(viewProjectionMatrix: matrix, width: 256, height: 256)
        func capture() -> RenderFrameSnapshot {
            RenderFrameSnapshot(submission: collector.collect(scene: scene, camera: camera), camera: camera,
                                target: RenderFrameTargetSnapshot(width: 256, height: 256))
        }
        func candidate(_ snapshot: RenderFrameSnapshot) throws -> GPUVisibilityCandidate {
            var candidates: [GPUVisibilityCandidate] = []
            MetalHiZVisibilityPass.fillCandidates(snapshot: snapshot, projector: projector,
                                                  width: 256, height: 256, into: &candidates)
            return try XCTUnwrap(candidates.first)
        }
        let old = capture()
        let oldCandidate = try candidate(old)
        component.boundsPadding = 0.5
        let current = capture()
        let newCandidate = try candidate(current)
        let oldSignature = MetalHiZVisibilityCullingGate.makeSignature(snapshot: old, viewProjectionMatrix: matrix)
        let newSignature = MetalHiZVisibilityCullingGate.makeSignature(snapshot: current, viewProjectionMatrix: matrix)
        XCTAssertFalse(MetalHiZVisibilityCullingGate.canConsumePreviousFrame(
            isEnabled: true, previousSignature: oldSignature, currentSignature: newSignature))
        let expected = try XCTUnwrap(projector.projectBounds(
            AxisAlignedBoundingBox(min: Vector3(-1, -1, -1), max: Vector3(1, 1, 1))))
        XCTAssertEqual(newCandidate.minX, expected.minX, accuracy: 0.001)
        XCTAssertEqual(newCandidate.maxX, expected.maxX, accuracy: 0.001)
        XCTAssertEqual(newCandidate.nearestDepth, expected.nearestDepth, accuracy: 0.000001)
        let wallDepth = (oldCandidate.nearestDepth + expected.nearestDepth) * 0.5
        let classified = try classify(harness, width: 256, height: 256,
                                      depths: Array(repeating: wallDepth, count: 256 * 256),
                                      candidates: [oldCandidate, newCandidate])
        XCTAssertEqual(classified.results[0].state, GPUVisibilityResult.stateOccluded)
        XCTAssertEqual(classified.results[1].state, GPUVisibilityResult.stateVisible)
    }

    func testNoOccluderControlClassifiesEverythingVisible() throws {
        let harness = try makeHarness()
        // Pyramid cleared to far (1.0): nothing can occlude → zero false positives.
        let depths = [Float](repeating: 1.0, count: 256 * 256)
        let candidates = [
            candidate(0, 10, 10, 50, 50, nearest: 0.5),
            candidate(1, 100, 100, 140, 160, nearest: 0.9),
            candidate(2, 200, 30, 250, 80, nearest: 0.99),
        ]
        let (results, counts) = try classify(harness, width: 256, height: 256, depths: depths, candidates: candidates)
        XCTAssertEqual(counts.occluded, 0, "no occluder must yield zero occluded")
        XCTAssertEqual(counts.visible, 3)
        for r in results { XCTAssertEqual(r.state, GPUVisibilityResult.stateVisible) }
    }

    func testFarObjectBehindNearWallIsOccluded() throws {
        let harness = try makeHarness()
        let depths = [Float](repeating: 0.2, count: 256 * 256)   // uniform near wall
        let candidates = [
            candidate(0, 50, 50, 90, 90, nearest: 0.8),   // behind the wall
            candidate(1, 50, 50, 90, 90, nearest: 0.1),   // in front of the wall
            candidate(2, 50, 50, 90, 90, nearest: 0.2),   // coplanar (strict <)
        ]
        let (results, _) = try classify(harness, width: 256, height: 256, depths: depths, candidates: candidates)
        XCTAssertEqual(results[0].state, GPUVisibilityResult.stateOccluded)
        XCTAssertEqual(results[1].state, GPUVisibilityResult.stateVisible)
        XCTAssertEqual(results[2].state, GPUVisibilityResult.stateVisible)   // coplanar kept
    }

    func testKeepFlagAlwaysUnknown() throws {
        let harness = try makeHarness()
        let depths = [Float](repeating: 0.1, count: 256 * 256)   // very near wall (would occlude)
        let candidates = [candidate(0, 50, 50, 90, 90, nearest: 0.9, keep: true)]
        let (results, counts) = try classify(harness, width: 256, height: 256, depths: depths, candidates: candidates)
        XCTAssertEqual(results[0].state, GPUVisibilityResult.stateUnknown)
        XCTAssertEqual(counts.unknown, 1)
        XCTAssertEqual(counts.occluded, 0)
    }

    func testOverCoverageDoesNotMissAFarOpening() throws {
        let harness = try makeHarness()
        // Near wall (0.2) with a small far opening (1.0) inside the candidate's rect.
        var depths = [Float](repeating: 0.2, count: 256 * 256)
        for y in 28..<36 { for x in 28..<36 { depths[y * 256 + x] = 1.0 } }   // far hole
        // A far object whose rect spans the wall AND the opening must stay visible (seen through it).
        let candidates = [candidate(0, 10, 10, 50, 50, nearest: 0.8)]
        let (results, _) = try classify(harness, width: 256, height: 256, depths: depths, candidates: candidates)
        XCTAssertEqual(results[0].state, GPUVisibilityResult.stateVisible,
                       "the far opening must keep the candidate visible (over-coverage)")
    }
    #endif

    // MARK: - CPU candidate fill

    func testMakeCandidatesFlagsNonDepthWritingMaterials() throws {
        // Fully off-screen objects are removed by frustum culling before becoming candidates, so the
        // policy this exercises is the in-view distinction: opaque is classifiable, non-depth-writing
        // material classes are kept.
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 10), lookAt: .zero, fov: 60, far: 100)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))

        let opaqueNode = scene.addMesh(name: "Opaque", mesh: Primitives.cube(), material: BasicMaterial(), position: .zero)
        let glass = BasicMaterial()
        glass.surface.transmission = 1.0
        let glassNode = scene.addMesh(name: "Glass", mesh: Primitives.cube(), material: glass, position: Vector3(1, 0, 0))
        let portalNode = scene.addMesh(
            name: "Portal",
            mesh: Primitives.cube(),
            material: PortalBackdropMaterial(),
            position: Vector3(-1, 0, 0)
        )

        let collector = SceneRenderCollector()
        let submission = collector.collect(scene: scene, camera: camera)
        let projector = ScreenSpaceProjector(
            viewProjectionMatrix: camera.projectionMatrix * camera.viewMatrix, width: 256, height: 256)
        let candidates = MetalHiZVisibilityPass.makeCandidates(
            renderItems: submission.renderItems, projector: projector, width: 256, height: 256)

        func flags(for node: Node) throws -> UInt32 {
            let index = try XCTUnwrap(submission.renderItems.firstIndex { $0.node === node })
            return candidates[index].flags
        }
        XCTAssertEqual(try flags(for: opaqueNode) & GPUVisibilityCandidate.keepFlag, 0, "opaque in-view is classifiable")
        XCTAssertNotEqual(try flags(for: glassNode) & GPUVisibilityCandidate.keepFlag, 0, "transparent kept")
        XCTAssertNotEqual(try flags(for: portalNode) & GPUVisibilityCandidate.keepFlag, 0, "portal kept")

        // Object id (for frame-to-frame mapping) is populated.
        let opaqueIndex = try XCTUnwrap(submission.renderItems.firstIndex { $0.node === opaqueNode })
        XCTAssertNotEqual(candidates[opaqueIndex].objectIDLow | candidates[opaqueIndex].objectIDHigh, 0)
    }

    #if DEBUG // uses the classify() read-back helper + debugCounts (DEBUG-only)
    func testEmptyClassificationClearsLastCounts() throws {
        let harness = try makeHarness()
        let depths = [Float](repeating: 0.2, count: 16 * 16)
        _ = try classify(harness, width: 16, height: 16, depths: depths,
                         candidates: [candidate(0, 1, 1, 8, 8, nearest: 0.8)])
        XCTAssertNotEqual(harness.visibilityPass.debugCounts(frameSlot: 0).occluded, 0)

        let cmd = try XCTUnwrap(harness.queue.makeCommandBuffer())
        let pyramid = try XCTUnwrap(harness.pyramidPass.pyramidTexture)
        harness.visibilityPass.classify(
            candidates: [],
            pyramid: pyramid,
            mip0Width: 16,
            mip0Height: 16,
            mipCount: harness.pyramidPass.mipCount,
            frameSlot: 0,
            commandBuffer: cmd
        )
        XCTAssertEqual(harness.visibilityPass.lastCounts.visible, 0)
        XCTAssertEqual(harness.visibilityPass.lastCounts.occluded, 0)
        XCTAssertEqual(harness.visibilityPass.lastCounts.unknown, 0)
    }
    #endif

    // MARK: - Previous-frame culling gate

    func testCullingGateRequiresEnabledMatchingSignatureAndOccludedIDs() {
        let signature = MetalHiZVisibilityCullingSignature(
            contentRevision: 1,
            drawableWidth: 640,
            drawableHeight: 480,
            viewProjectionHash: 11,
            renderItemPolicyHash: 22
        )
        let changedSignature = MetalHiZVisibilityCullingSignature(
            contentRevision: 2,
            drawableWidth: 640,
            drawableHeight: 480,
            viewProjectionHash: 11,
            renderItemPolicyHash: 22
        )

        XCTAssertTrue(MetalHiZVisibilityCullingGate.canConsumePreviousFrame(
            isEnabled: true,
            previousSignature: signature,
            currentSignature: signature
        ))
        XCTAssertFalse(MetalHiZVisibilityCullingGate.canConsumePreviousFrame(
            isEnabled: false,
            previousSignature: signature,
            currentSignature: signature
        ))
        XCTAssertFalse(MetalHiZVisibilityCullingGate.canConsumePreviousFrame(
            isEnabled: true,
            previousSignature: signature,
            currentSignature: changedSignature
        ))
        XCTAssertFalse(MetalHiZVisibilityCullingGate.canConsumePreviousFrame(
            isEnabled: true,
            previousSignature: nil,
            currentSignature: signature
        ))
    }

    func testCullingSignatureChangesWithCameraAndObjectTransform() throws {
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 10), lookAt: .zero, fov: 60, far: 100)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        let node = scene.addMesh(name: "Cube", mesh: Primitives.cube(), material: BasicMaterial(), position: .zero)

        func signature() -> MetalHiZVisibilityCullingSignature {
            let snapshot = RenderFrameSnapshot.make(
                scene: scene,
                camera: camera,
                target: RenderFrameTargetSnapshot(width: 640, height: 480)
            )
            return MetalHiZVisibilityCullingGate.makeSignature(
                snapshot: snapshot,
                viewProjectionMatrix: camera.projectionMatrix * camera.viewMatrix
            )
        }

        let original = signature()
        node.position = Vector3(1, 0, 0)
        XCTAssertNotEqual(signature(), original)

        node.position = .zero
        let resetObject = signature()
        cameraNode.position = Vector3(0, 0, 9)
        XCTAssertNotEqual(signature(), resetObject)
    }

    func testSnapshotCullingSignatureChangesWithDepthPolicyMaterialEdits() throws {
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 10), lookAt: .zero, fov: 60, far: 100)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        let material = BasicMaterial()
        scene.addMesh(name: "Cube", mesh: Primitives.cube(), material: material, position: .zero)

        func signature() -> MetalHiZVisibilityCullingSignature {
            let snapshot = RenderFrameSnapshot.make(
                scene: scene,
                camera: camera,
                target: RenderFrameTargetSnapshot(width: 640, height: 480)
            )
            return MetalHiZVisibilityCullingGate.makeSignature(
                snapshot: snapshot,
                viewProjectionMatrix: camera.projectionMatrix * camera.viewMatrix
            )
        }

        let opaque = signature()
        material.surface.transmission = 1
        XCTAssertNotEqual(signature(), opaque)
    }

    // MARK: - Helpers

    private func makeColorSource(_ device: MTLDevice, width: Int, height: Int, values: [Float]) throws -> MTLTexture {
        precondition(values.count == width * height)
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .r32Float, width: width, height: height, mipmapped: false)
        descriptor.storageMode = .shared
        descriptor.usage = [.shaderRead]
        let texture = try XCTUnwrap(device.makeTexture(descriptor: descriptor))
        values.withUnsafeBytes { raw in
            texture.replace(region: MTLRegionMake2D(0, 0, width, height),
                            mipmapLevel: 0, withBytes: raw.baseAddress!, bytesPerRow: width * 4)
        }
        return texture
    }

    private func makeAtomicBaseLibrary(device: MTLDevice) throws -> MTLLibrary {
        let testBundle = Bundle(for: MetalHiZVisibilityPassTests.self)
        for bundle in [testBundle, Bundle.main] {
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

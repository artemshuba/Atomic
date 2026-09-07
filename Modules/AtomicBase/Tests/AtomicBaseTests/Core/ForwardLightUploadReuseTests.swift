import Metal
import XCTest
@testable import AtomicBase

@MainActor
final class ForwardLightUploadReuseTests: XCTestCase {
    private func fixture(intensity: Float = 3) throws -> (MetalForwardRenderPass, RenderFrameSnapshot, MTLDevice) {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal unavailable") }
        let cache = MetalResourceCache(device: device)
        let pass = MetalForwardRenderPass(device: device,
            materialBinder: MetalMaterialBinder(resourceCache: cache), resourceCache: cache, frameSlotCount: 3)
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 5), lookAt: .zero)
        _ = scene.addLight(type: .point, intensity: intensity)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        return (pass, RenderFrameSnapshot.make(scene: scene, camera: camera), device)
    }

    private func shadows() -> MetalForwardRenderPass.ShadowBindings {
        .init(directionalDepthTexture: nil, pointShadowCubeArray: nil, pointShadowSlices: [2],
            spotShadowDepthArray: nil, spotShadowSlices: [-1], spotShadowViewProjections: [],
            spotShadowTexelSize: 0, spotShadowNormalOffset: 0)
    }

    func testRepeatedEncodersShareOneActualUploadAndNextFrameStillWrites() throws {
        let (pass, snapshot, _) = try fixture()
        let bindings = shadows()
        let first = try XCTUnwrap(pass.makeVolumetricLightBuffer(snapshot: snapshot, shadows: bindings, frameSlot: 0))
        let second = try XCTUnwrap(pass.makeVolumetricLightBuffer(snapshot: snapshot, shadows: bindings, frameSlot: 0))
        XCTAssertTrue(first === second)
        XCTAssertEqual(pass.takeLightRingWriteCount(), 1)
        XCTAssertEqual(pass.takeLightRingWriteCount(), 0)
        let next = try XCTUnwrap(pass.makeVolumetricLightBuffer(snapshot: snapshot, shadows: shadows(), frameSlot: 0))
        XCTAssertTrue(first === next, "a completed slot reuses capacity on the next frame")
        XCTAssertEqual(pass.takeLightRingWriteCount(), 1)
    }

    func testLightValuesOtherShadowAssignmentsAndSlotsHaveIndependentStorage() throws {
        let (pass, snapshot, _) = try fixture()
        let (_, changedSnapshot, _) = try fixture(intensity: 7)
        var bindings = shadows()
        var buffers: [MTLBuffer] = []
        var bytes: [Data] = []
        for version in 0..<5 {
            if version == 2 { bindings.spotShadowSlices = [4] }
            if version == 3 { bindings.rtShadowLayers = [6] }
            let buffer = try XCTUnwrap(pass.makeVolumetricLightBuffer(
                snapshot: version == 0 ? snapshot : changedSnapshot,
                shadows: bindings, frameSlot: version == 4 ? 1 : 0))
            for previous in buffers { XCTAssertFalse(previous === buffer) }
            buffers.append(buffer)
            bytes.append(Data(bytes: buffer.contents(), count: buffer.length))
        }
        for (i, buffer) in buffers.enumerated() {
            XCTAssertEqual(Data(bytes: buffer.contents(), count: buffer.length), bytes[i])
        }
        XCTAssertEqual(buffers[1].contents().assumingMemoryBound(to: GPULight.self).pointee.colorAndIntensity.w, 7)
        XCTAssertEqual(buffers[2].contents().assumingMemoryBound(to: GPULight.self).pointee.shadowData.y, 4)
        XCTAssertEqual(buffers[3].contents().assumingMemoryBound(to: GPULight.self).pointee.rtShadowData.x, 6)
        XCTAssertEqual(pass.takeLightRingWriteCount(), 5)
    }

    func testChangedShadowAssignmentDoesNotOverwriteEarlierUnsubmittedReader() throws {
        let (pass, snapshot, device) = try fixture()
        let queue = try XCTUnwrap(device.makeCommandQueue())
        let command = try XCTUnwrap(queue.makeCommandBuffer())
        var bindings = shadows()
        let first = try XCTUnwrap(pass.makeVolumetricLightBuffer(snapshot: snapshot, shadows: bindings, frameSlot: 0))
        let original = Data(bytes: first.contents(), count: first.length)
        let destination = try XCTUnwrap(device.makeBuffer(length: first.length, options: .storageModeShared))
        let encoder = try XCTUnwrap(command.makeBlitCommandEncoder())
        encoder.copy(from: first, sourceOffset: 0, to: destination, destinationOffset: 0, size: first.length)
        encoder.endEncoding()
        bindings.pointShadowSlices = [5]
        let second = try XCTUnwrap(pass.makeVolumetricLightBuffer(snapshot: snapshot, shadows: bindings, frameSlot: 0))
        XCTAssertFalse(first === second)
        XCTAssertEqual(Data(bytes: first.contents(), count: first.length), original)
        XCTAssertEqual(second.contents().assumingMemoryBound(to: GPULight.self).pointee.shadowData.x, 5)
        command.commit()
        command.waitUntilCompleted()
        XCTAssertEqual(command.status, .completed)
        XCTAssertNil(command.error)
        XCTAssertEqual(Data(bytes: destination.contents(), count: destination.length), original)
        XCTAssertEqual(pass.takeLightRingWriteCount(), 2, "different values are two legitimate uploads")
    }
}

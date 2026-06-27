import Metal
import XCTest
@testable import AtomicBase

@MainActor
final class MetalPathTracerCoordinatorTests: XCTestCase {
    func testBackendPolicyKeepsExistingFallbackBehavior() {
        XCTAssertTrue(MetalPathTracerCoordinator.shouldUseGPUBackend(.automatic))
        XCTAssertTrue(MetalPathTracerCoordinator.shouldUseGPUBackend(.compute))
        XCTAssertFalse(MetalPathTracerCoordinator.shouldUseGPUBackend(.cpu))
        XCTAssertFalse(MetalPathTracerCoordinator.shouldUseGPUBackend(.hardware))

        XCTAssertFalse(MetalPathTracerCoordinator.shouldUseCPUBackend(.automatic, gpuFrameAvailable: true))
        XCTAssertTrue(MetalPathTracerCoordinator.shouldUseCPUBackend(.automatic, gpuFrameAvailable: false))
        XCTAssertFalse(MetalPathTracerCoordinator.shouldUseCPUBackend(.compute, gpuFrameAvailable: true))
        XCTAssertTrue(MetalPathTracerCoordinator.shouldUseCPUBackend(.compute, gpuFrameAvailable: false))
        XCTAssertTrue(MetalPathTracerCoordinator.shouldUseCPUBackend(.cpu, gpuFrameAvailable: true))
        XCTAssertTrue(MetalPathTracerCoordinator.shouldUseCPUBackend(.cpu, gpuFrameAvailable: false))
        XCTAssertFalse(MetalPathTracerCoordinator.shouldUseCPUBackend(.hardware, gpuFrameAvailable: true))
        XCTAssertTrue(MetalPathTracerCoordinator.shouldUseCPUBackend(.hardware, gpuFrameAvailable: false))
    }

    func testMaximumDimensionIsForwardedAndClamped() throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal device unavailable")
        }

        let coordinator = MetalPathTracerCoordinator(device: device, maximumDimension: 720, frameSlotCount: 2)

        XCTAssertEqual(coordinator.configuredMaximumDimension, 720)
        coordinator.setMaximumDimension(1440)
        XCTAssertEqual(coordinator.configuredMaximumDimension, 1440)
        coordinator.setMaximumDimension(1)
        XCTAssertEqual(coordinator.configuredMaximumDimension, 32)
    }

    func testSpatialUpscalerPolicyOnlyAttemptsActualUpscaling() {
        XCTAssertFalse(MetalSpatialUpscaler.shouldAttempt(
            mode: .native,
            sourceWidth: 320,
            sourceHeight: 180,
            outputWidth: 640,
            outputHeight: 360
        ))
        XCTAssertFalse(MetalSpatialUpscaler.shouldAttempt(
            mode: .spatial,
            sourceWidth: 640,
            sourceHeight: 360,
            outputWidth: 640,
            outputHeight: 360
        ))
        XCTAssertFalse(MetalSpatialUpscaler.shouldAttempt(
            mode: .spatial,
            sourceWidth: 640,
            sourceHeight: 360,
            outputWidth: 320,
            outputHeight: 180
        ))
        XCTAssertTrue(MetalSpatialUpscaler.shouldAttempt(
            mode: .spatial,
            sourceWidth: 320,
            sourceHeight: 180,
            outputWidth: 640,
            outputHeight: 360
        ))
    }

    func testSpatialUpscalerKillSwitchEnabled() {
        // The kill switch is lifted: a spatial scaler has no motion-vector input, so the encode is
        // gated only by `supportsDevice` + the `rgba16Float` color-format guards (validated on-device
        // in MetalPathTracerPassTests). It must still only attempt when actually upscaling.
        XCTAssertTrue(MetalSpatialUpscaler.canEncodeCurrentPreviewSpatialUpscale)
        XCTAssertTrue(MetalSpatialUpscaler.shouldAttempt(
            mode: .spatial,
            sourceWidth: 320,
            sourceHeight: 180,
            outputWidth: 640,
            outputHeight: 360
        ))
    }

    func testSpatialUpscalerGuardStaysBeforeMetalFXEncode() throws {
        let sourceURL = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent("Sources/Metal/MetalSpatialUpscaler.swift")
        let source = try String(contentsOf: sourceURL, encoding: .utf8)

        let guardRange = try XCTUnwrap(source.range(of: "guard Self.canEncodeCurrentPreviewSpatialUpscale"))
        let encodeRange = try XCTUnwrap(source.range(of: "scaler.encode(commandBuffer: commandBuffer)"))

        XCTAssertLessThan(guardRange.lowerBound, encodeRange.lowerBound)
    }
}

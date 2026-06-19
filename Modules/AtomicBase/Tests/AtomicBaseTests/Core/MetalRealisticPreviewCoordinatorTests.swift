import Metal
import XCTest
@testable import AtomicBase

@MainActor
final class MetalRealisticPreviewCoordinatorTests: XCTestCase {
    func testBackendPolicyKeepsExistingFallbackBehavior() {
        XCTAssertTrue(MetalRealisticPreviewCoordinator.shouldUseGPUBackend(.automatic))
        XCTAssertTrue(MetalRealisticPreviewCoordinator.shouldUseGPUBackend(.gpuCompute))
        XCTAssertFalse(MetalRealisticPreviewCoordinator.shouldUseGPUBackend(.cpuBVH))
        XCTAssertFalse(MetalRealisticPreviewCoordinator.shouldUseGPUBackend(.metalRT))

        XCTAssertFalse(MetalRealisticPreviewCoordinator.shouldUseCPUBackend(.automatic, gpuFrameAvailable: true))
        XCTAssertTrue(MetalRealisticPreviewCoordinator.shouldUseCPUBackend(.automatic, gpuFrameAvailable: false))
        XCTAssertFalse(MetalRealisticPreviewCoordinator.shouldUseCPUBackend(.gpuCompute, gpuFrameAvailable: true))
        XCTAssertTrue(MetalRealisticPreviewCoordinator.shouldUseCPUBackend(.gpuCompute, gpuFrameAvailable: false))
        XCTAssertTrue(MetalRealisticPreviewCoordinator.shouldUseCPUBackend(.cpuBVH, gpuFrameAvailable: true))
        XCTAssertTrue(MetalRealisticPreviewCoordinator.shouldUseCPUBackend(.cpuBVH, gpuFrameAvailable: false))
        XCTAssertFalse(MetalRealisticPreviewCoordinator.shouldUseCPUBackend(.metalRT, gpuFrameAvailable: true))
        XCTAssertTrue(MetalRealisticPreviewCoordinator.shouldUseCPUBackend(.metalRT, gpuFrameAvailable: false))
    }

    func testMaximumDimensionIsForwardedAndClamped() throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal device unavailable")
        }

        let coordinator = MetalRealisticPreviewCoordinator(device: device, maximumDimension: 720, frameSlotCount: 2)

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

    func testSpatialUpscalerSkipsUnsafeMetalFXEncodeUntilMotionVectorsExist() {
        XCTAssertFalse(MetalSpatialUpscaler.canEncodeCurrentPreviewSpatialUpscale)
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

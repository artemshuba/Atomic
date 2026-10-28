import Metal
import XCTest
@testable import AtomicBase

@MainActor
final class MetalPathTracerCoordinatorTests: XCTestCase {
    func testBackendPolicyAttemptsMetalRTOnlyWhenRequestedAndSupported() {
        XCTAssertTrue(MetalPathTracerCoordinator.shouldAttemptMetalRTBackend(
            .automatic,
            deviceSupportsRaytracing: true
        ))
        XCTAssertFalse(MetalPathTracerCoordinator.shouldAttemptMetalRTBackend(
            .automatic,
            deviceSupportsRaytracing: false
        ))
        XCTAssertFalse(MetalPathTracerCoordinator.shouldAttemptMetalRTBackend(
            .compute,
            deviceSupportsRaytracing: true
        ))
        XCTAssertTrue(MetalPathTracerCoordinator.shouldAttemptMetalRTBackend(
            .hardware,
            deviceSupportsRaytracing: true
        ))
        XCTAssertFalse(MetalPathTracerCoordinator.shouldAttemptMetalRTBackend(
            .hardware,
            deviceSupportsRaytracing: false
        ))
    }

    func testBackendPolicyKeepsComputeFallbackForEveryBackend() {
        XCTAssertTrue(MetalPathTracerCoordinator.shouldUseComputeFallbackBackend(.automatic))
        XCTAssertTrue(MetalPathTracerCoordinator.shouldUseComputeFallbackBackend(.compute))
        XCTAssertTrue(MetalPathTracerCoordinator.shouldUseComputeFallbackBackend(.hardware))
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

    func testNeuralTemporalUpscalerPolicyIsExplicitAndRejectsDownscaling() {
        XCTAssertFalse(RendererUpscalerMode.native.usesTemporalReconstruction)
        XCTAssertFalse(RendererUpscalerMode.spatial.usesTemporalReconstruction)
        XCTAssertTrue(RendererUpscalerMode.temporal.usesTemporalReconstruction)
        XCTAssertTrue(RendererUpscalerMode.temporalDenoised.usesTemporalReconstruction)

        XCTAssertFalse(MetalTemporalDenoisedUpscaler.shouldAttempt(
            mode: .temporal,
            sourceWidth: 320,
            sourceHeight: 180,
            outputWidth: 640,
            outputHeight: 360
        ))
        XCTAssertFalse(MetalTemporalDenoisedUpscaler.shouldAttempt(
            mode: .temporalDenoised,
            sourceWidth: 640,
            sourceHeight: 360,
            outputWidth: 320,
            outputHeight: 180
        ))
        XCTAssertTrue(MetalTemporalDenoisedUpscaler.shouldAttempt(
            mode: .temporalDenoised,
            sourceWidth: 320,
            sourceHeight: 180,
            outputWidth: 640,
            outputHeight: 360
        ))
        XCTAssertTrue(MetalTemporalDenoisedUpscaler.shouldAttempt(
            mode: .temporalDenoised,
            sourceWidth: 320,
            sourceHeight: 180,
            outputWidth: 320,
            outputHeight: 180
        ))
        XCTAssertFalse(MetalTemporalUpscaler.shouldAttempt(
            mode: .temporalDenoised,
            sourceWidth: 320,
            sourceHeight: 180,
            outputWidth: 640,
            outputHeight: 360
        ))
    }

    func testChangingUpscalerModeResetsIndependentTemporalHistories() {
        XCTAssertTrue(MetalPathTracerPreviewDriver.shouldResetTemporalHistories(
            previous: nil,
            next: .temporal
        ))
        XCTAssertFalse(MetalPathTracerPreviewDriver.shouldResetTemporalHistories(
            previous: .temporal,
            next: .temporal
        ))
        XCTAssertTrue(MetalPathTracerPreviewDriver.shouldResetTemporalHistories(
            previous: .temporal,
            next: .temporalDenoised
        ))
        XCTAssertTrue(MetalPathTracerPreviewDriver.shouldResetTemporalHistories(
            previous: .temporalDenoised,
            next: .temporal
        ))
    }

    func testPassUpscalerModeUsesSVGFWhenTemporalMetalFXIsUnavailable() {
        XCTAssertEqual(MetalPathTracerPreviewDriver.passUpscalerMode(
            requested: .temporalDenoised,
            neuralSupported: true,
            plainTemporalSupported: true
        ), .temporalDenoised)
        XCTAssertEqual(MetalPathTracerPreviewDriver.passUpscalerMode(
            requested: .temporalDenoised,
            neuralSupported: false,
            plainTemporalSupported: true
        ), .temporal)
        XCTAssertEqual(MetalPathTracerPreviewDriver.passUpscalerMode(
            requested: .temporalDenoised,
            neuralSupported: false,
            plainTemporalSupported: false
        ), .native)
        XCTAssertEqual(MetalPathTracerPreviewDriver.passUpscalerMode(
            requested: .temporal,
            neuralSupported: false,
            plainTemporalSupported: false
        ), .native)
        XCTAssertEqual(MetalPathTracerPreviewDriver.passUpscalerMode(
            requested: .spatial,
            neuralSupported: false,
            plainTemporalSupported: false
        ), .spatial)
    }
}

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
}

import Metal
import XCTest
@testable import AtomicBase

#if canImport(MetalFX)
import MetalFX
#endif

/// Step-0 de-risk probe for the Tier-3 temporal keystone: confirm Apple's neural-denoised temporal
/// scaler exists and is creatable on the target (M4 Pro / macOS 27) before wiring the full pipeline.
/// If the denoised variant is unsupported, the renderer falls back to the plain temporal scaler.
final class MetalTemporalUpscalerProbeTests: XCTestCase {
    func testTemporalDenoisedScalerIsAvailableAndCreatable() throws {
        #if canImport(MetalFX)
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal device unavailable")
        }
        guard MTLFXTemporalDenoisedScalerDescriptor.supportsDevice(device) else {
            throw XCTSkip("MTLFXTemporalDenoisedScaler unsupported on this device")
        }

        let descriptor = MTLFXTemporalDenoisedScalerDescriptor()
        descriptor.colorTextureFormat = .rgba16Float
        descriptor.depthTextureFormat = .r32Float
        descriptor.motionTextureFormat = .rg16Float
        descriptor.outputTextureFormat = .rgba16Float
        descriptor.inputWidth = 320
        descriptor.inputHeight = 180
        descriptor.outputWidth = 640
        descriptor.outputHeight = 360

        let scaler = descriptor.makeTemporalDenoisedScaler(device: device)
        XCTAssertNotNil(scaler, "Denoised temporal scaler should be creatable when the device reports support")
        // Sanity: the input/output scale window is sane (used to clamp the low-res render ratio later).
        XCTAssertGreaterThan(scaler?.inputContentMaxScale ?? 0, 0)
        #else
        throw XCTSkip("MetalFX not available in this build")
        #endif
    }
}

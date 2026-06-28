import Metal
import XCTest
@testable import AtomicBase

#if canImport(MetalFX)
import MetalFX
#endif

/// Step-0 de-risk probe for the Tier-3 temporal keystone: confirm Apple's temporal scaler exists and is
/// creatable on the target (M4 Pro / macOS 27). The keystone wraps the plain `MTLFXTemporalScaler`
/// (color+depth+motion — the AOVs the path tracer exports); the neural-denoised variant additionally
/// needs a demodulation G-buffer (normal + albedo) and is a quality follow-up.
final class MetalTemporalUpscalerProbeTests: XCTestCase {
    func testTemporalScalerIsAvailableAndCreatable() throws {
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
        XCTAssertNotNil(scaler, "Temporal scaler should be creatable when the device reports support")
        XCTAssertGreaterThan(scaler?.inputContentMaxScale ?? 0, 0)
        #else
        throw XCTSkip("MetalFX not available in this build")
        #endif
    }
}

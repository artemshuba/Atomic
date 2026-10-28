import Metal
import XCTest
@testable import AtomicBase

#if canImport(MetalFX)
import MetalFX
#endif

/// MetalFX construction probes for both Atomic temporal paths. Keeping the plain and neural descriptors
/// separate prevents a neural-driver regression from silently replacing the stable fallback.
final class MetalTemporalUpscalerProbeTests: XCTestCase {
    func testTemporalScalerIsAvailableAndCreatable() throws {
        #if canImport(MetalFX)
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal device unavailable")
        }
        guard MTLFXTemporalScalerDescriptor.supportsDevice(device) else {
            throw XCTSkip("MTLFXTemporalScaler unsupported on this device")
        }

        let descriptor = MTLFXTemporalScalerDescriptor()
        descriptor.colorTextureFormat = .rgba16Float
        descriptor.depthTextureFormat = .r32Float
        descriptor.motionTextureFormat = .rg16Float
        descriptor.outputTextureFormat = .rgba16Float
        descriptor.inputWidth = 320
        descriptor.inputHeight = 180
        descriptor.outputWidth = 640
        descriptor.outputHeight = 360

        let scaler = descriptor.makeTemporalScaler(device: device)
        XCTAssertNotNil(scaler, "Temporal scaler should be creatable when the device reports support")
        XCTAssertGreaterThan(scaler?.inputContentMaxScale ?? 0, 0)
        #else
        throw XCTSkip("MetalFX not available in this build")
        #endif
    }

    func testTemporalDenoisedScalerIsAvailableAndCreatableWithAtomicAOVFormats() throws {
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
        descriptor.normalTextureFormat = .rgba32Float
        descriptor.diffuseAlbedoTextureFormat = .rgba16Float
        descriptor.specularAlbedoTextureFormat = .rgba16Float
        descriptor.roughnessTextureFormat = .r16Float
        descriptor.outputTextureFormat = .rgba16Float
        descriptor.inputWidth = 320
        descriptor.inputHeight = 180
        descriptor.outputWidth = 640
        descriptor.outputHeight = 360
        descriptor.requiresSynchronousInitialization = false
        descriptor.isAutoExposureEnabled = false
        descriptor.isReactiveMaskTextureEnabled = false
        descriptor.isSpecularHitDistanceTextureEnabled = false
        descriptor.isDenoiseStrengthMaskTextureEnabled = false
        descriptor.isTransparencyOverlayTextureEnabled = false

        XCTAssertNotNil(
            descriptor.makeTemporalDenoisedScaler(device: device),
            "Neural temporal scaler should accept Atomic's complete path-tracer AOV contract"
        )
        #else
        throw XCTSkip("MetalFX not available in this build")
        #endif
    }
}

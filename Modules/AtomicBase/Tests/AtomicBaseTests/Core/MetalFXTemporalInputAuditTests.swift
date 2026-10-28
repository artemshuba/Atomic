import Metal
import XCTest
import simd
@testable import AtomicBase

#if canImport(MetalFX)
import MetalFX
#endif

/// MetalFX temporal input checks. Locks the `MTLFXTemporalScaler` input conventions the preview
/// driver feeds, each verified against the MacOSX 27 `MTLFXTemporalScaler.h` spec. The tests are
/// machine-checkable so a future regression (wrong motion scale, flipped depth, mis-derived jitter)
/// fails loudly instead of silently blurring.
final class MetalFXTemporalInputAuditTests: XCTestCase {
    /// Jitter offset the driver reports to MetalFX must equal the sub-pixel offset the megakernel actually
    /// applied for that sample (`preview_pixel_jitter` = Halton base 2/3 centered on the pixel). MetalFX
    /// with `jitteredMotionVectorsEnabled = NO` (the default) un-jitters the color using this offset, so a
    /// mismatch is exactly the "sharpening on the wrong sub-pixel grid → blur" failure. Index 0 is centered
    /// (zero), matching the megakernel's first (unjittered) sample.
    func testDriverJitterOffsetMatchesMegakernelHaltonSequence() {
        XCTAssertEqual(MetalPathTracerPreviewDriver.jitterOffset(sampleIndex: 0), .zero,
                       "sample 0 is unjittered in the megakernel (preview_pixel_jitter(0) == 0)")
        // Halton base 2/3 minus 0.5, matching PathTracerSampling.h's preview_pixel_jitter exactly.
        for index in 1...8 {
            let offset = MetalPathTracerPreviewDriver.jitterOffset(sampleIndex: index)
            XCTAssertEqual(offset.x, halton(index, 2) - 0.5, accuracy: 1e-6)
            XCTAssertEqual(offset.y, halton(index, 3) - 0.5, accuracy: 1e-6)
            // Jitter stays within the ±0.5 sub-pixel cell MetalFX expects.
            XCTAssertLessThanOrEqual(abs(offset.x), 0.5 + 1e-6)
            XCTAssertLessThanOrEqual(abs(offset.y), 0.5 + 1e-6)
        }
    }

    /// The path tracer's device-depth AOV is standard (near = 0, far = 1, from the right-handed
    /// `Matrix4x4.perspective`), so the driver must report `depthReversed = false`. A reversed-depth flag
    /// on standard depth makes MetalFX treat foreground as background → wrong reprojection/disocclusion.
    func testProjectionDepthIsStandardNotReversed() {
        let projection = Matrix4x4.perspective(fovY: 45 * .pi / 180, aspect: 1, near: 0.1, far: 50)
        // Clip a near-plane point and a far-plane point (view space, looking down -Z).
        let near = projection * Vector4(0, 0, -0.1, 1)
        let far = projection * Vector4(0, 0, -50, 1)
        let nearDepth = near.z / near.w
        let farDepth = far.z / far.w
        XCTAssertEqual(nearDepth, 0, accuracy: 1e-3, "near plane maps to depth 0 (standard, not reversed)")
        XCTAssertEqual(farDepth, 1, accuracy: 1e-3, "far plane maps to depth 1 (standard, not reversed)")
        XCTAssertLessThan(nearDepth, farDepth, "standard depth increases with distance → depthReversed = false")
    }

    /// On this device, a `MTLFXTemporalScaler` built with the driver's exact texture formats
    /// (color rgba16Float, depth r32Float, motion rg16Float) must be creatable — the baseline that
    /// the whole input contract is even accepted by MetalFX before we reason about the values.
    func testTemporalScalerAcceptsDriverInputFormats() throws {
        #if canImport(MetalFX)
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal device unavailable") }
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
        XCTAssertNotNil(descriptor.makeTemporalScaler(device: device))
        #else
        throw XCTSkip("MetalFX not available in this build")
        #endif
    }

    private func halton(_ index: Int, _ base: Int) -> Float {
        var result: Float = 0
        var fraction = 1 / Float(base)
        var value = index
        while value > 0 {
            result += Float(value % base) * fraction
            value /= base
            fraction /= Float(base)
        }
        return result
    }
}

import AppKit
import AtomicBase
import CryptoKit

/// Companion offscreen images, explicitly separate from native cadence evidence. No screen capture
/// permission or UI automation is needed to inspect shader output and coordinate continuity.
@MainActor
enum VisualEvidence {
    static func capture(fixture: any WorkloadFixture, renderer: MetalRenderer, output: URL) async throws {
        var images: [String: String] = [:]
        for step in fixture.visualSteps {
            let name = step.name
            fixture.prepareVisual(step, renderer: renderer)
            guard let image = await renderer.renderImage(scene: fixture.scene, camera: fixture.camera,
                size: CGSize(width: 1280, height: 720), options: RenderImageOptions(
                    includesPostProcessing: true, honorsReducedResolutionMaterials: true, shaderTimeOverride: 0)),
                  let bitmap = NSBitmapImageRep(bitmapDataPlanes: nil, pixelsWide: image.width,
                    pixelsHigh: image.height, bitsPerSample: 8, samplesPerPixel: 4, hasAlpha: true,
                    isPlanar: false, colorSpaceName: .deviceRGB, bytesPerRow: image.width * 4, bitsPerPixel: 32),
                  let pixels = bitmap.bitmapData else {
                throw CocoaError(.fileWriteUnknown)
            }
            image.rgba8Pixels.withUnsafeBytes { bytes in
                if let base = bytes.baseAddress { pixels.update(from: base.assumingMemoryBound(to: UInt8.self), count: bytes.count) }
            }
            guard let png = bitmap.representation(using: .png, properties: [:]) else { throw CocoaError(.fileWriteUnknown) }
            let url = output.deletingPathExtension().appendingPathExtension("\(name).png")
            try png.write(to: url, options: .withoutOverwriting)
            images[name] = SHA256.hash(data: Data(image.rgba8Pixels)).map { String(format: "%02x", $0) }.joined()
        }
        try await CounterEvidence.capture(fixture: fixture, renderer: renderer, output: output)
        let pair = fixture.continuityPair
        let record: [String: Any] = ["source": "offscreen-companion; not native cadence", "pixelSHA256": images,
            "continuityPair": [pair.0, pair.1], "continuityByteIdentical": images[pair.0] == images[pair.1],
            "focusRebaseByteIdentical": images["focus"] != nil && images["focus"] == images["focus-rebased"]]
        let data = try JSONSerialization.data(withJSONObject: record, options: [.prettyPrinted, .sortedKeys])
        try data.write(to: output.deletingPathExtension().appendingPathExtension("visuals.json"), options: .withoutOverwriting)
    }
}

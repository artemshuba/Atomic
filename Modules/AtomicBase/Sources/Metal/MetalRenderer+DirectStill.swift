import CoreGraphics
import Metal

extension MetalRenderer {
    /// The format of the output of direct views and stills, to build the pipelines of the host's passes with.
    public var directOutputPixelFormat: MTLPixelFormat {
        directColorPixelFormat
    }

    /// Draws a still of `frame` just as a ``DirectRenderView`` with the same `setup` shows it, the host's
    /// passes included.
    ///
    /// It takes this renderer's settings as they are now and waits for none of its frames; the main thread
    /// waits for nothing. For a still with post-processing and without passes of the host's, use
    /// ``renderImage(_:size:options:)``.
    ///
    /// - Performance: Each still builds its pipelines anew.
    /// - Throws: ``DirectPassError`` when the graph of passes cannot run, ``RenderFailure`` when the frame, a pass
    ///   or the GPU fails, ``MetalRendererError/rendererTornDown`` after ``teardown()``.
    public func renderImage(_ frame: DirectRenderFrame, size: CGSize,
                            setup: DirectRenderSetup) async throws -> RenderedImage {
        let (width, height) = (size.width.rounded(), size.height.rounded())
        let possibleSides = 1...Self.maximumDirectStillDimension
        // Compared as they came: what is not a number, or infinite, has no integer.
        guard possibleSides.contains(width), possibleSides.contains(height) else {
            throw RenderFailure(stage: "direct still",
                                message: "A still cannot be \(size.width) by \(size.height) pixels.")
        }

        return try await makeDirectStill(width: Int(width), height: Int(height), setup: setup).render(frame)
    }

    /// The longest side of a texture on every device the engine supports.
    private static let maximumDirectStillDimension: CGFloat = 16384
}

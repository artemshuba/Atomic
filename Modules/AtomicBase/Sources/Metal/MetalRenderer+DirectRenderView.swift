#if os(macOS)
import Metal

extension MetalRenderer {
    /// Makes a view that draws frames given as values on its own render thread.
    ///
    /// The view shares this renderer's device and prepared meshes and has pipelines, per-frame buffers and
    /// command submission of its own: drawing it neither waits for this renderer's frames nor holds them up.
    /// All direct views of a renderer share a bounded number of frames in flight, in turns. The pipelines
    /// are built in the background; the first frame follows when they are there.
    ///
    /// - Parameters:
    ///   - setup: The samples per pixel and the host's own passes.
    ///   - source: Makes each frame, on the view's render thread.
    ///   - eventHandler: Told what became of the frames, off the main thread.
    /// - Throws: ``DirectPassError`` when the graph of passes cannot run, ``MetalRendererError/rendererTornDown``
    ///   after ``teardown()``, ``MetalRendererError/deviceInitFailed`` when Metal gives no command queue.
    public func makeDirectRenderView(
        setup: DirectRenderSetup = DirectRenderSetup(),
        source: @escaping DirectFrameSource,
        eventHandler: (@Sendable (DirectFrameEvent) -> Void)? = nil
    ) throws -> DirectRenderView {
        let driver = try makeDirectFrameDriver(setup: setup, source: source, eventHandler: eventHandler)
        return DirectRenderView(driver: driver)
    }
}
#endif

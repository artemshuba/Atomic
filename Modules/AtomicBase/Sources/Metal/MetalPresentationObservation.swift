import Metal

/// Captured at submission; changing the renderer's observer cannot change an admitted frame's sink.
/// The callback copies only scalar values out of Metal and never exports the drawable to the host.
struct MetalPresentationObservation: Sendable {
    let frameIndex: UInt64
    let handler: @Sendable (RenderPresentationSample) -> Void

    func observe(_ drawable: any MTLDrawable) {
        drawable.addPresentedHandler { [frameIndex, handler] presented in
            handler(RenderPresentationSample(frameIndex: frameIndex,
                drawableID: UInt64(presented.drawableID), rawPresentedTime: presented.presentedTime))
        }
    }
}

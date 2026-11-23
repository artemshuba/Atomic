/// What a frame's editor chrome (object highlight, selection outline, selection wire, viewport overlays, handles) needs
/// from its depth attachment. Under render scale that depth costs a full-size redraw of the scene, so
/// the frame draws only what the chrome reads.
enum EditorChromeDepthUse: Equatable {
    /// No chrome to draw.
    case none
    /// Chrome draws on top of the scene: its pipelines bind a depth attachment and never test it.
    case attachmentOnly
    /// Some chrome is hidden by the scene in front of it.
    case depthTested

    /// - Parameter overlaysHaveWork: whether the overlay pass draws anything, handles included.
    init(
        highlights: RendererObjectHighlightSettings? = nil,
        outlines: RendererObjectOutlineSettings?,
        overlays: RendererViewportOverlaySettings?,
        overlaysHaveWork: Bool
    ) {
        let activeOutlines = outlines.flatMap { $0.isEnabled && !$0.targetIDs.isEmpty ? $0 : nil }
        let highlights = highlights?.isVisible == true
        guard highlights || activeOutlines != nil || overlaysHaveWork else {
            self = .none
            return
        }

        let activeOverlays = overlays.flatMap { $0.isEnabled ? $0 : nil }
        let testsDepth = highlights
            || activeOutlines?.occlusionMode == .depthTested
            || activeOverlays?.lines3D.contains { $0.depthMode == .depthTested } == true
            || activeOverlays?.billboardBatches.contains { $0.depthMode != .alwaysVisible } == true
        self = testsDepth ? .depthTested : .attachmentOnly
    }
}

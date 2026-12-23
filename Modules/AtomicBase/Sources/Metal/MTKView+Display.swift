import MetalKit

extension MTKView {
    /// The refresh rate of the display that shows the view, or nil outside a window.
    var displayMaximumFramesPerSecond: Int? {
        #if os(macOS)
        window?.screen?.maximumFramesPerSecond
        #else
        window?.screen.maximumFramesPerSecond
        #endif
    }

    /// Whether frames wait for the display. Only macOS can turn that off.
    var isDisplaySyncEnabled: Bool {
        #if os(macOS)
        (layer as? CAMetalLayer)?.displaySyncEnabled == true
        #else
        true
        #endif
    }
}

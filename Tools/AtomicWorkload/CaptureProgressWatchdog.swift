/// Native qualification needs a visible window and actual presentation progress. GPU completions
/// and draw requests can continue while macOS has stopped displaying the window.
struct CaptureProgressWatchdog {
    let startedAt: Double
    private var unavailableSince: Double?
    private var observedPresentations = 0
    private var lastPresentationProgressAt: Double?

    mutating func failure(now: Double, windowVisible: Bool, latestDrawTime: Double?,
                          validPresentationCount: Int) -> String? {
        if validPresentationCount > observedPresentations {
            observedPresentations = validPresentationCount
            lastPresentationProgressAt = now
        }
        if windowVisible {
            unavailableSince = nil
        } else {
            // Allow the initial AppKit visibility notification and brief window transitions.
            unavailableSince = unavailableSince ?? now
            if let unavailableSince, now - unavailableSince >= 2 { return "native-window-unavailable" }
        }
        if now - (latestDrawTime ?? startedAt) >= 15 { return "native-frame-stall" }
        if now - (lastPresentationProgressAt ?? startedAt) >= 15 { return "native-presentation-stall" }
        return nil
    }
}

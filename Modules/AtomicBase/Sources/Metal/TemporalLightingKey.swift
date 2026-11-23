import Foundation

/// What a live frame is lit and shaded by, for the temporal history: its render settings without the
/// editor chrome, its environment and its lights.
///
/// A temporal frame blends about a tenth of itself into its history, so a frame that only changes the
/// lighting shows a tenth of the change and the on-demand viewport then idles. The renderer compares
/// this key frame to frame: changed settings or environment restart accumulation, so the new look
/// appears at once; changed lights (a sun slider, an animated lamp) re-arm the settle window instead,
/// so the history follows them smoothly.
struct TemporalLightingKey: Equatable {
    var settings: RenderFrameSettingsSnapshot
    var environment: SceneEnvironment
    var lights: [RenderLight]

    init(snapshot: RenderFrameSnapshot) {
        var settings = snapshot.settings
        // Editor chrome draws after the resolve, so hover and selection never touch the history.
        settings.viewportGrid = nil
        settings.viewportOverlays = nil
        settings.handles = nil
        settings.objectOutlines = nil
        settings.objectHighlights = nil
        self.settings = settings
        self.environment = snapshot.environment
        self.lights = snapshot.lights
    }

    /// Whether going from `self` to `next` must restart accumulation rather than settle into it.
    func restartsHistory(toward next: TemporalLightingKey) -> Bool {
        settings != next.settings || environment != next.environment
    }
}

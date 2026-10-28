import AtomicAssets
import AtomicBase
import SwiftUI

/// An interactive, Metal-backed preview of an evaluated Swift asset, suitable for Xcode `#Preview`.
/// Supplies a camera, studio lighting and a quarter-metre grid. Drag to orbit, Shift-drag to pan,
/// and scroll to zoom. Geometry changes preserve the camera; Frame fits the current bounds.
///
/// The view owns its runtime, loads through Atomic's native recipe loader, and releases GPU state
/// when it disappears. Use the lightweight `AtomicAssets` module for definitions; this optional
/// module also requires AtomicBase and its supported macOS version.
@MainActor
public struct AssetPreview: View {
    private let input: AssetPreviewInput
    @State private var session = AssetPreviewSession()

    /// Evaluates the supplied definition when SwiftUI constructs the view. Keep asset bodies pure
    /// and bounded; geometry loading is asynchronous, never part of the renderer's frame loop.
    public init<A: Asset>(@AssetBuilder content: () -> A) {
        do { input = .recipe(try AssetRecipe(content()).encoded()) }
        catch { input = .failure(error.localizedDescription) }
    }

    public var body: some View {
        ZStack {
            if let runtime = session.runtime {
                SceneView(runtime: runtime, renderingMode: session.hasEffects && session.isAnimationPlaying ? .continuous : .onDemand)
                PreviewNavigationView(session: session)
            } else {
                Color(white: 0.07)
            }
            if session.isLoading { ProgressView().padding().background(.regularMaterial, in: Capsule()) }
        }
        .overlay(alignment: .bottom) {
            VStack(alignment: .leading, spacing: 6) {
                if let error = session.error {
                    Text(error).font(.caption).foregroundStyle(.red).textSelection(.enabled)
                        .lineLimit(5)
                }
                HStack {
                    Text("Drag to orbit · Shift-drag to pan · Scroll to zoom").font(.caption)
                    Spacer()
                    if session.hasEffects {
                        Button(session.isAnimationPlaying ? "Pause" : "Play") { session.isAnimationPlaying.toggle() }
                    }
                    Button("Frame") { session.frame() }.disabled(session.content == nil)
                }
            }
            .padding(10).background(.regularMaterial)
        }
        .frame(minWidth: 320, minHeight: 280)
        .task(id: input) { await session.update(input) }
        .onDisappear { session.close() }
    }
}

enum AssetPreviewInput: Hashable {
    case recipe(Data)
    case failure(String)
}

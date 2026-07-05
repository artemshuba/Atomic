/// A dedicated global actor for renderer work: serialized, thread-safe execution **off the main thread**.
///
/// `@MainActor` in the renderer is incidental thread-pinning, not a runtime tax — its real cost is
/// occupying the UI thread, so a heavy frame (e.g. progressive path tracing) stalls the editor.
/// `RenderActor` provides the same serialization guarantee on a *dedicated* executor, so heavy encoding
/// runs off-main by construction, and caches isolated to it are compiler-checked instead of asserted
/// with `@unchecked Sendable`.
///
/// ## Usage
///
/// Annotate render-isolated types and members with `@RenderActor`; hop onto the actor with `await`.
/// The public `MetalRenderer` surface stays `@MainActor`: it builds immutable, `Sendable` snapshots on
/// the main actor, `await`s the render actor for the heavy encode, then resumes on the main actor for
/// drawable present / host completion. Cross-boundary payloads (`RenderFrameSnapshot`,
/// `SceneRenderSnapshot`, `MetalPathTracerPreviewDriver.Input`) are `Sendable` value types.
///
/// The path-tracer stack moves onto it first. Drawable threading, a custom executor and reentrancy
/// are still open questions.
///
/// - Note: The default actor executor may hop threads between awaits; that is correct but can churn.
///   A custom pinned `SerialExecutor` is a future optimization if profiling shows churn cost — Metal
///   itself needs no thread affinity.
@globalActor
actor RenderActor {
    /// The shared instance backing the `@RenderActor` global-actor annotation.
    static let shared = RenderActor()

    private init() {}
}

extension RenderActor {
    /// Runs `body` with render-actor isolation and returns its result.
    ///
    /// Bridges main-actor (or nonisolated) call sites to render-isolated work: `await` this to offload
    /// encoding without blocking the caller, or to serialize access to render-isolated state.
    ///
    /// Isolated to the `@RenderActor` global actor (rather than to the actor *instance*) so the `body`
    /// closure — also `@RenderActor`-isolated — may construct/use render-actor-isolated types (e.g.
    /// ``PathTracerStillSession``). The result is `Sendable`, so nothing non-isolated leaks back.
    @RenderActor
    func run<T: Sendable>(_ body: @RenderActor () throws -> T) rethrows -> T {
        try body()
    }
}

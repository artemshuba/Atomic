import Foundation

/// Async scene-build operation run by ``SceneBuildWorker``.
///
/// Implementations must produce value data only. Live ``Scene``/``Node``/``Component`` creation is a
/// separate main-actor commit phase.
public typealias SceneBuildOperation = @Sendable (SceneBuildProgressReporter) async throws -> SceneBuildProduct

/// Reports value-type progress from a background scene-build operation.
///
/// The reporter is safe to pass into detached tasks. It emits ``SceneBuildProgress`` values only;
/// UI code should consume the owning ``SceneBuildJob/progress`` stream and update views on the main
/// actor.
public struct SceneBuildProgressReporter: Sendable {
    private let continuation: AsyncStream<SceneBuildProgress>.Continuation

    init(continuation: AsyncStream<SceneBuildProgress>.Continuation) {
        self.continuation = continuation
    }

    /// Emits one progress update to the owning ``SceneBuildJob/progress`` stream.
    public func report(_ progress: SceneBuildProgress) {
        continuation.yield(progress)
    }
}

/// Handle returned by ``SceneBuildWorker``.
///
/// Consume ``progress`` for UI/reporting and await ``value()`` for the immutable build product. Commit
/// the returned product on the main actor with ``Scene/commitSceneBuildProduct(_:parent:)`` or
/// ``SceneRuntime/makeScene(from:configure:)``.
public struct SceneBuildJob: Sendable {
    /// Progress stream emitted by the background build operation.
    public let progress: AsyncStream<SceneBuildProgress>

    private let task: Task<SceneBuildProduct, Error>

    init(progress: AsyncStream<SceneBuildProgress>, task: Task<SceneBuildProduct, Error>) {
        self.progress = progress
        self.task = task
    }

    /// Awaits the immutable product produced by the background operation.
    public func value() async throws -> SceneBuildProduct {
        try await task.value
    }

    /// Cancels the background operation.
    public func cancel() {
        task.cancel()
    }
}

/// Runs scene-build work away from the main actor and returns an immutable ``SceneBuildProduct``.
///
/// Use this for procedural scene generation, heavy import adapters, and future loader pipelines. The
/// operation must produce value data only; live ``Scene``/``Node``/``Component`` creation still belongs
/// to the main-actor commit phase.
public final class SceneBuildWorker: @unchecked Sendable {
    /// Creates a worker capable of launching detached scene-build jobs.
    public init() {}

    /// Starts one detached scene-build operation and returns a progress/value handle.
    public func build(
        priority: TaskPriority? = .userInitiated,
        operation: @escaping SceneBuildOperation
    ) -> SceneBuildJob {
        let stream = AsyncStream<SceneBuildProgress>.makeStream()
        let reporter = SceneBuildProgressReporter(continuation: stream.continuation)
        let continuation = stream.continuation
        let task = Task.detached(priority: priority) {
            defer { continuation.finish() }
            return try await operation(reporter)
        }
        return SceneBuildJob(progress: stream.stream, task: task)
    }
}

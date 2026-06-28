import Foundation

/// Ordered fixed-step simulation phases run by ``Scene`` before normal component updates.
///
/// Systems use these phases to compose without hard-coding dependencies on each other. For example,
/// a wind field can publish forces in ``preSimulation``, a rigid-body system can solve in
/// ``simulation``, and gameplay, destruction, or audio systems can consume events in
/// ``postSimulation``.
public enum SceneSystemPhase: Int, CaseIterable, Sendable, Comparable {
    /// Samples input, fields, kinematic targets, and forces before solvers run.
    case preSimulation
    /// Advances solvers such as rigid bodies, particles, game worlds, or cloth.
    case simulation
    /// Publishes events and commits solver outputs back to the scene graph.
    case postSimulation

    public static func < (lhs: SceneSystemPhase, rhs: SceneSystemPhase) -> Bool {
        lhs.rawValue < rhs.rawValue
    }
}

/// Per-fixed-step context passed to ``SceneSystem`` implementations.
public struct SceneUpdateContext: Sendable, Equatable {
    /// Fixed simulation step in seconds.
    public let deltaTime: Float
    /// Total fixed-step simulation time accumulated by the scene before this step.
    public let simulationTime: Float
    /// Zero-based fixed-step index for deterministic per-step bookkeeping.
    public let frameIndex: UInt64

    public init(deltaTime: Float, simulationTime: Float, frameIndex: UInt64) {
        self.deltaTime = deltaTime
        self.simulationTime = simulationTime
        self.frameIndex = frameIndex
    }
}

/// A scene-level fixed-step system.
///
/// Systems are the extension point for simulation features that need ordered scene-wide work instead
/// of per-node component traversal. They must stay renderer-neutral: do not expose Metal, SwiftUI, or
/// editor state through this protocol.
@MainActor
public protocol SceneSystem: AnyObject {
    /// The fixed-step phase this system runs in.
    var phase: SceneSystemPhase { get }
    /// Advances the system for one fixed step.
    func update(scene: Scene, context: SceneUpdateContext)
}

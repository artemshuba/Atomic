import Foundation

/// A sound operation the system refused, or content that cannot be played.
public struct SoundFailure: LocalizedError, Sendable, Equatable {
    /// What failed.
    public enum Subject: Sendable, Equatable {
        /// The output device. Nothing plays until the host calls ``SoundOutput/start()`` again.
        case device
        /// One source. The others keep playing.
        case source
        /// The geometry of an occluder.
        case occluder
    }

    /// What failed.
    public let subject: Subject
    /// The reason, for a log or a message to the user.
    public let reason: String

    /// The reason, as `localizedDescription` shows it.
    public var errorDescription: String? { reason }

    /// Creates a failure.
    public init(_ subject: Subject, reason: String) {
        self.subject = subject
        self.reason = reason
    }
}

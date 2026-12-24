import Synchronization

/// Counts the audio thread's visits, so that the main actor notices when a device stopped asking for samples.
final class SoundHeartbeat: Sendable {
    private let beats = Atomic<Int>(0)

    var count: Int { beats.load(ordering: .relaxed) }

    func beat() {
        beats.wrappingAdd(1, ordering: .relaxed)
    }
}

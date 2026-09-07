/// Counts completed frames separately from draw requests. Coalescing is a recorded request outcome,
/// not a rendered frame and not permission to shorten the registered sample population.
struct CaptureAdmission {
    let warmupTarget: Int
    let measuredTarget: Int
    private(set) var admittedTicks = 0
    private(set) var warmupCompleted = 0
    private(set) var measuredCompleted = 0
    private(set) var measuredBeginTick: Int?

    var tickLimit: Int { 2 * (warmupTarget + measuredTarget) + 100 }
    var isComplete: Bool { measuredCompleted >= measuredTarget }

    mutating func admit() -> Int? {
        guard !isComplete, admittedTicks < tickLimit else { return nil }
        defer { admittedTicks += 1 }
        return admittedTicks
    }

    mutating func complete(tick: Int, rendered: Bool) {
        guard rendered else { return }
        if let measuredBeginTick {
            if tick >= measuredBeginTick { measuredCompleted += 1 }
        } else {
            warmupCompleted += 1
            if warmupCompleted >= warmupTarget { measuredBeginTick = admittedTicks }
        }
    }
}

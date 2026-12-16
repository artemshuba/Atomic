import Foundation

/// The resolution a live view draws its scene at while it moves: full where the GPU keeps up, and a step lower each
/// time it does not. At rest the view is always drawn in full, where a late frame does not show and a soft one does.
///
/// A frame counts as late by when it reached the display: under a light load the GPU lowers its clock and takes most of
/// the interval for any frame, in time all the same. The GPU's time tells who was late: a frame held up on the CPU comes
/// no sooner with fewer pixels.
struct RasterResolutionGovernor {
    /// The scales it steps through, of the host's own.
    static let levels: [Float] = [1, 0.85, 0.7, 0.6]
    /// Late frames within ``lateWindow`` that take the resolution a step down.
    static let lateFrames = 2
    static let lateWindow: CFTimeInterval = 0.4
    /// Frames of a movement's first moment count for nothing: the GPU is only raising its clock.
    static let startGrace: CFTimeInterval = 0.1
    /// Seconds without a late frame after which the next movement starts a step higher.
    static let recovery: CFTimeInterval = 3
    /// The longest that wait grows: it doubles each time the higher step makes frames late again.
    static let longestRecovery: CFTimeInterval = 48
    /// Intervals between two frames on the display from which the second was late, and from which it alone is enough to
    /// take the resolution down.
    static let lateIntervals = 1.5
    static let veryLateIntervals = 4.0

    /// The step of ``levels`` a moving view is drawn at.
    private(set) var level: Int
    private var movementStart: CFTimeInterval?
    private var lastPresentation: CFTimeInterval?
    private var lastLate: CFTimeInterval?
    private var lates: [CFTimeInterval] = []
    /// The wait before the next step up, and whether the present step is one tried after such a wait.
    private var recoveryWait = Self.recovery
    private var isOnTrial = false

    init(level: Int = 0) {
        self.level = min(max(level, 0), Self.levels.count - 1)
    }

    /// The scale for a frame drawn at `now`.
    mutating func scale(isMoving: Bool, at now: CFTimeInterval) -> Float {
        guard isMoving else {
            movementStart = nil
            return 1
        }

        if movementStart == nil {
            movementStart = now
            lastPresentation = nil
            lates = []
            if level > 0, let lastLate, now - lastLate >= recoveryWait {
                if isOnTrial { recoveryWait = Self.recovery }
                level -= 1
                self.lastLate = now
                isOnTrial = true
            }
        }
        return Self.levels[level]
    }

    /// Takes in a frame the display showed at `time`, for which the GPU had taken `gpuSeconds`, its
    /// waits for other programs' work included.
    mutating func recordPresentation(at time: CFTimeInterval, gpuSeconds: CFTimeInterval,
                                     displayInterval: CFTimeInterval) {
        defer { lastPresentation = time }
        guard let movementStart, let lastPresentation, displayInterval > 0,
              time - movementStart > Self.startGrace else { return }

        let gap = (time - lastPresentation) / displayInterval
        guard gap > Self.lateIntervals, gpuSeconds > displayInterval else { return }

        lastLate = time
        lates = lates.filter { time - $0 < Self.lateWindow } + [time]
        guard lates.count >= Self.lateFrames || gap > Self.veryLateIntervals,
              level < Self.levels.count - 1 else { return }

        level += 1
        lates = []
        if isOnTrial { recoveryWait = min(recoveryWait * 2, Self.longestRecovery) }
        isOnTrial = false
    }
}

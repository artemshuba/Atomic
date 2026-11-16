/// Playback of pose sources over a base pose, with crossfades.
///
/// The player owns time only; the caller decides how often to advance it, so it behaves the same at
/// any display rate and in a fixed-step simulation.
public struct AnimationPlayer: Sendable {
    /// What every evaluation starts from: joints and channels a source does not animate keep it.
    public let basePose: SkeletonPose
    public private(set) var source: (any PoseSource)?
    /// Seconds into ``source``.
    public private(set) var time: Float = 0
    public var speed: Float = 1
    /// Whether playback wraps at the end of the source instead of holding its last pose.
    public var loops = true
    public var isPlaying = true

    private var outgoing: (source: any PoseSource, time: Float)?
    private var fadeDuration: Float = 0
    private var fadeElapsed: Float = 0
    private var scratch: SkeletonPose

    /// - Parameter basePose: Usually the skeleton's ``Skeleton/bindPose``.
    public init(basePose: SkeletonPose) {
        self.basePose = basePose
        scratch = basePose
    }

    public var duration: Float { source?.duration ?? 0 }

    /// Whether a crossfade from the previous source is still running.
    public var isCrossfading: Bool { outgoing != nil }

    /// Starts `source` at `startTime`. With a positive `crossfade` the previous source keeps playing
    /// and fades out over that many seconds.
    public mutating func play(_ source: any PoseSource, crossfade: Float = 0, from startTime: Float = 0) {
        if crossfade > 0, let current = self.source {
            outgoing = (current, time)
            fadeDuration = crossfade
            fadeElapsed = 0
        } else {
            outgoing = nil
        }
        self.source = source
        time = Self.clampOrWrap(startTime, length: source.duration, loops: loops)
    }

    public mutating func seek(to seconds: Float) {
        time = Self.clampOrWrap(seconds, length: duration, loops: loops)
    }

    /// Moves playback on by `seconds` of real time (scaled by ``speed``).
    ///
    /// - Returns: Whether the pose may have changed.
    @discardableResult
    public mutating func advance(by seconds: Float) -> Bool {
        guard isPlaying, source != nil, seconds > 0 else { return false }
        let step = seconds * speed
        let before = time
        time = Self.clampOrWrap(time + step, length: duration, loops: loops)
        var changed = time != before
        if var fading = outgoing {
            fadeElapsed += seconds
            if fadeElapsed >= fadeDuration {
                outgoing = nil
            } else {
                fading.time = Self.clampOrWrap(fading.time + step, length: fading.source.duration, loops: loops)
                outgoing = fading
            }
            changed = true
        }
        return changed
    }

    /// Writes the current pose into `pose`, starting from ``basePose``.
    ///
    /// - Performance: Allocation-free once `pose` has the base pose's shape.
    public mutating func evaluate(into pose: inout SkeletonPose) {
        pose.assign(basePose)
        source?.sample(at: time, into: &pose)
        guard let fading = outgoing, fadeDuration > 0 else { return }
        scratch.assign(basePose)
        fading.source.sample(at: fading.time, into: &scratch)
        // Blend from the outgoing pose toward the new one.
        scratch.blend(with: pose, weight: min(1, fadeElapsed / fadeDuration))
        pose.assign(scratch)
    }

    private static func clampOrWrap(_ time: Float, length: Float, loops: Bool) -> Float {
        guard length > 0 else { return max(0, time) }
        if loops {
            let wrapped = time.truncatingRemainder(dividingBy: length)
            return wrapped < 0 ? wrapped + length : wrapped
        }
        return min(max(0, time), length)
    }
}

extension SkeletonPose {
    /// Copies `other` into this pose's existing storage when the shapes match.
    mutating func assign(_ other: SkeletonPose) {
        if localTransforms.count == other.localTransforms.count {
            localTransforms.withUnsafeMutableBufferPointer { target in
                for index in 0..<target.count { target[index] = other.localTransforms[index] }
            }
        } else {
            localTransforms = other.localTransforms
        }
        if morphWeights.count == other.morphWeights.count {
            for index in morphWeights.indices { morphWeights[index] = other.morphWeights[index] }
        } else {
            morphWeights = other.morphWeights
        }
    }
}

import simd

/// A value a channel can interpolate between keys.
public protocol AnimationValue: Sendable {
    /// The value `t` of the way from `a` to `b`, `t` in 0…1.
    static func interpolate(_ a: Self, _ b: Self, _ t: Float) -> Self
}

extension Float: AnimationValue {
    public static func interpolate(_ a: Float, _ b: Float, _ t: Float) -> Float { a + (b - a) * t }
}

extension SIMD3: AnimationValue where Scalar == Float {
    public static func interpolate(_ a: SIMD3<Float>, _ b: SIMD3<Float>, _ t: Float) -> SIMD3<Float> {
        simd_mix(a, b, SIMD3(repeating: t))
    }
}

extension simd_quatf: AnimationValue {
    /// Spherical interpolation along the shorter arc.
    public static func interpolate(_ a: simd_quatf, _ b: simd_quatf, _ t: Float) -> simd_quatf {
        JointTransform.slerpShortest(a, b, t)
    }
}

/// Keyed values over time.
public struct AnimationChannel<Value: AnimationValue>: Sendable {
    public enum Interpolation: Sendable, Equatable {
        /// Each key's value holds until the next key.
        case step
        /// Values blend between neighbouring keys (rotations along the shorter arc).
        case linear
    }

    /// Key times in seconds, strictly increasing.
    public let times: [Float]
    public let values: [Value]
    public let interpolation: Interpolation

    /// - Precondition: `times` and `values` are non-empty, of equal length, and `times` increases.
    public init(times: [Float], values: [Value], interpolation: Interpolation = .linear) {
        precondition(!times.isEmpty && times.count == values.count, "a channel needs one value per key")
        precondition(zip(times, times.dropFirst()).allSatisfy { $0 < $1 }, "key times must increase")
        self.times = times
        self.values = values
        self.interpolation = interpolation
    }

    /// A channel that holds one value.
    public init(constant value: Value) {
        self.init(times: [0], values: [value], interpolation: .step)
    }

    /// The value at `time`; times before the first key or after the last clamp to the ends.
    public func value(at time: Float) -> Value {
        let count = times.count
        if count == 1 || time <= times[0] { return values[0] }
        if time >= times[count - 1] { return values[count - 1] }
        // The last key at or before `time`.
        var low = 0, high = count - 1
        while high - low > 1 {
            let middle = (low + high) / 2
            if times[middle] <= time { low = middle } else { high = middle }
        }
        switch interpolation {
        case .step:
            return values[low]
        case .linear:
            let t = (time - times[low]) / (times[high] - times[low])
            return Value.interpolate(values[low], values[high], t)
        }
    }

    /// The time of the last key.
    public var endTime: Float { times[times.count - 1] }
}

/// The channels that animate one joint, by joint name. A missing channel leaves that part of the
/// joint's transform as the pose had it.
public struct JointTrack: Sendable {
    public var joint: String
    public var translation: AnimationChannel<SIMD3<Float>>?
    public var rotation: AnimationChannel<simd_quatf>?
    public var scale: AnimationChannel<SIMD3<Float>>?

    public init(joint: String, translation: AnimationChannel<SIMD3<Float>>? = nil,
                rotation: AnimationChannel<simd_quatf>? = nil, scale: AnimationChannel<SIMD3<Float>>? = nil) {
        self.joint = joint
        self.translation = translation
        self.rotation = rotation
        self.scale = scale
    }
}

/// The weight curve of one morph channel, by channel name.
public struct MorphTrack: Sendable {
    public var channel: String
    public var weights: AnimationChannel<Float>

    public init(channel: String, weights: AnimationChannel<Float>) {
        self.channel = channel
        self.weights = weights
    }
}

/// An animation keyed by joint and morph-channel name, so one clip plays on any skeleton with those
/// names.
public struct AnimationClip: Sendable {
    public var name: String
    /// Length in seconds.
    public var duration: Float
    public var jointTracks: [JointTrack]
    public var morphTracks: [MorphTrack]

    /// - Parameter duration: The clip's length; defaults to its last key.
    public init(name: String, duration: Float? = nil, jointTracks: [JointTrack], morphTracks: [MorphTrack] = []) {
        self.name = name
        self.jointTracks = jointTracks
        self.morphTracks = morphTracks
        let lastKey = jointTracks.flatMap { [$0.translation?.endTime, $0.rotation?.endTime, $0.scale?.endTime] }
            .compactMap { $0 } + morphTracks.map(\.weights.endTime)
        self.duration = duration ?? lastKey.max() ?? 0
    }
}

/// Anything that can pose a skeleton at a moment in time: a clip, a blend of clips, a procedural or
/// simulated pose. Implementations write only what they animate and leave the rest of `pose` as given.
public protocol PoseSource: Sendable {
    /// Length in seconds; 0 for a source without an end.
    var duration: Float { get }
    /// Writes the pose at `time` (seconds) into `pose`.
    func sample(at time: Float, into pose: inout SkeletonPose)
}

/// A clip resolved against one skeleton: track names become joint and morph-channel indices once,
/// so sampling does no lookups.
public struct BoundClip: PoseSource {
    public let clip: AnimationClip
    /// Track names the skeleton has no joint or morph channel for; they are ignored.
    public let unmatchedNames: [String]
    private let jointTracks: [(joint: Int, track: JointTrack)]
    private let morphTracks: [(channel: Int, track: MorphTrack)]

    public init(_ clip: AnimationClip, skeleton: Skeleton) {
        var unmatched: [String] = []
        var joints: [(Int, JointTrack)] = []
        for track in clip.jointTracks {
            if let index = skeleton.index(of: track.joint) { joints.append((index, track)) } else { unmatched.append(track.joint) }
        }
        var morphs: [(Int, MorphTrack)] = []
        for track in clip.morphTracks {
            if let index = skeleton.morphChannelIndex(of: track.channel) {
                morphs.append((index, track))
            } else {
                unmatched.append(track.channel)
            }
        }
        self.clip = clip
        self.unmatchedNames = unmatched
        self.jointTracks = joints
        self.morphTracks = morphs
    }

    public var duration: Float { clip.duration }

    public func sample(at time: Float, into pose: inout SkeletonPose) {
        for (joint, track) in jointTracks {
            if let channel = track.translation { pose.localTransforms[joint].translation = channel.value(at: time) }
            if let channel = track.rotation { pose.localTransforms[joint].rotation = channel.value(at: time) }
            if let channel = track.scale { pose.localTransforms[joint].scale = channel.value(at: time) }
        }
        for (channel, track) in morphTracks {
            pose.morphWeights[channel] = track.weights.value(at: time)
        }
    }
}

// atomic-feature: lighting.analytic_lights

import Foundation

/// Which lights reach which meshes: a light lights a mesh only when their channels share one.
///
/// Both ``LightComponent/lightingChannels`` and ``MeshComponent/lightingChannels`` default to
/// ``all``, so a scene that never sets them lights exactly as before. A host gives a group of meshes
/// and the lights meant for them their own channel — the rooms of a building, say, so a lamp or a
/// window's light stays in its room instead of shining through the walls it has no shadow from.
///
/// Realtime raster only: the path tracer traces real visibility and ignores channels. The ambient and
/// environment terms are not lights and reach every mesh.
public struct LightingChannels: OptionSet, Sendable, Hashable {
    /// Number of channels. Masks travel to the GPU as exactly representable floats, so 24 bits.
    public static let channelCount = 24

    /// Bits of every channel.
    private static let channelBits: UInt32 = (1 << 24) - 1

    public let rawValue: UInt32

    /// Every channel; the default for lights and meshes.
    public static let all = LightingChannels(rawValue: channelBits)

    /// Creates a channel set; bits above the 24 channels are dropped.
    public init(rawValue: UInt32) {
        self.rawValue = rawValue & Self.channelBits
    }

    /// The set holding only channel `index` (`0..<channelCount`); empty for an index out of range.
    public static func channel(_ index: Int) -> LightingChannels {
        guard (0..<channelCount).contains(index) else { return [] }
        return LightingChannels(rawValue: 1 << UInt32(index))
    }

    /// Whether a light in `self` reaches a mesh in `other`.
    public func reaches(_ other: LightingChannels) -> Bool {
        !isDisjoint(with: other)
    }

    /// The GPU encoding: `0` for ``all`` (so zero-initialized uniforms mean "every channel"), the
    /// bits otherwise, and bit 24 for the empty set, which shares no channel with anything.
    var shaderValue: Float {
        if self == .all {
            return 0
        }
        return isEmpty ? Float(1 << 24) : Float(rawValue)
    }
}

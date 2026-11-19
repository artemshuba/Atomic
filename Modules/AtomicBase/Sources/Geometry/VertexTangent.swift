//
//  VertexTangent.swift
//  AtomicBase
//
//  An authored tangent frame packed into one 32-bit vertex attribute.
//

import Foundation

/// A vertex's authored tangent: a unit direction along increasing `uv.x` and the sign that turns
/// `cross(normal, tangent)` into the bitangent along increasing `uv.y` (the MikkTSpace convention).
///
/// It is stored as Metal's `int1010102Normalized`: 10 signed bits for each of x, y and z, and 2 for
/// the sign, so the direction is accurate to about 0.1°. ``none`` (all bits zero) means the mesh has no
/// tangent here, and the renderer derives the frame from the UVs' screen-space derivatives instead.
public struct VertexTangent: Sendable, Equatable, Hashable {
    /// No authored tangent: the renderer derives the frame from the UVs.
    public static let none = VertexTangent(packed: 0)

    /// The largest magnitude of a 10-bit signed normalized component.
    private static let componentScale: Float = 511
    /// Bits of one direction component.
    private static let componentBits: UInt32 = 10
    /// Mask of one direction component.
    private static let componentMask: UInt32 = (1 << componentBits) - 1
    /// Shift of the 2-bit sign, above the three components.
    private static let signShift: UInt32 = 3 * componentBits
    /// The 2-bit sign: +1 is `01`, −1 is `11` in two's complement.
    private static let positiveSign: UInt32 = 0b01
    private static let negativeSign: UInt32 = 0b11

    /// The packed bits, as the GPU reads them.
    public var packed: UInt32

    /// Whether the vertex carries an authored tangent.
    public var isAuthored: Bool { packed != 0 }

    /// The unit tangent direction, or zero for ``none``.
    public var direction: Vector3 {
        Vector3(Self.component(packed), Self.component(packed >> Self.componentBits),
                Self.component(packed >> (2 * Self.componentBits)))
    }

    /// The bitangent's sign: −1 or +1, and 0 for ``none``.
    public var bitangentSign: Float {
        switch (packed >> Self.signShift) & 0b11 {
        case Self.positiveSign: return 1
        case 0: return 0
        default: return -1
        }
    }

    /// Creates a tangent from raw `int1010102Normalized` bits.
    public init(packed: UInt32) {
        self.packed = packed
    }

    /// Creates a tangent from a direction (normalised here) and the bitangent's sign (negative for
    /// mirrored UVs). A zero or non-finite direction gives ``none``.
    public init(_ direction: Vector3, bitangentSign: Float = 1) {
        let length = direction.length()
        guard length > 0, length.isFinite else {
            self = .none
            return
        }

        let unit = direction / length
        let sign = bitangentSign < 0 ? Self.negativeSign : Self.positiveSign
        packed = Self.quantize(unit.x) | Self.quantize(unit.y) << Self.componentBits
            | Self.quantize(unit.z) << (2 * Self.componentBits) | sign << Self.signShift
    }

    /// One component as 10-bit two's complement.
    private static func quantize(_ value: Float) -> UInt32 {
        let level = Int32((min(max(value, -1), 1) * componentScale).rounded())
        return UInt32(bitPattern: level) & componentMask
    }

    /// The component in the low 10 bits of `bits`, sign-extended and scaled back to −1…1.
    private static func component(_ bits: UInt32) -> Float {
        let shifted = Int32(bitPattern: (bits & componentMask) << (32 - componentBits))
        return max(Float(shifted >> Int32(32 - componentBits)) / componentScale, -1)
    }
}

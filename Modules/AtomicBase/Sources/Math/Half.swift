//
//  Half.swift
//  AtomicBase
//
//  Created by Artem Shuba on 10/08/2026.
//

import Foundation

/// IEEE 754 binary16, the pixel payload for the engine's `rgba16Float` textures.
///
/// On Apple Silicon this is Swift's native `Float16`, so nothing about the generated code changes.
/// The alias exists for Intel, where `Float16` is `@available(macOS, unavailable)`: the engine does
/// not support x86_64 and never will, but it still has to *compile* there. Xcode builds Swift
/// package targets for every architecture of the build destination, and the Archive action's
/// destination is always the universal "Any Mac" — an arch-qualified destination is rejected
/// outright ("The device 'Any Mac' does not support the following options: arch") and neither
/// `ARCHS` nor `EXCLUDED_ARCHS` in the consuming project reaches package targets. So a host app
/// that is itself `ARCHS = arm64` still cannot archive unless this module compiles for x86_64,
/// whose object files are then discarded unlinked.
///
/// - Important: ``SoftwareHalf`` is therefore dead weight on every supported configuration. It is a
///   complete and correct binary16 implementation regardless — a host that does ship a universal
///   binary must get right answers rather than plausible garbage — and `SoftwareHalfTests` pins it
///   against native `Float16` on Apple Silicon so the unused path cannot rot.
#if arch(arm64)
public typealias Half = Float16
#else
public typealias Half = SoftwareHalf
#endif

/// A software IEEE 754 binary16, laid out as the 2 bytes the GPU expects.
///
/// Compiled on every architecture (not just the one that needs it) so its arithmetic stays under
/// test; see ``Half`` for why it exists at all.
public struct SoftwareHalf: Sendable, Equatable, Hashable {
    /// The raw binary16 encoding: 1 sign bit, 5 exponent bits, 10 significand bits.
    public var bitPattern: UInt16

    public init(bitPattern: UInt16) {
        self.bitPattern = bitPattern
    }

    /// The value nearest `value`, rounding to nearest with ties to even. Magnitudes above binary16's
    /// range become infinity, and those below half of the smallest subnormal become zero.
    public init(_ value: Float) {
        bitPattern = Self.bitPattern(rounding: value)
    }

    public static let greatestFiniteMagnitude = SoftwareHalf(bitPattern: 0x7BFF)
    public static let infinity = SoftwareHalf(bitPattern: 0x7C00)
    public static let zero = SoftwareHalf(bitPattern: 0)
}

extension SoftwareHalf: ExpressibleByIntegerLiteral {
    /// `Int`, matching `Float16`, so magnitudes past the 16-bit integer range still spell the
    /// values they look like (`65504` is the largest finite binary16, not an overflow).
    public init(integerLiteral value: Int) {
        self.init(Float(value))
    }
}

extension SoftwareHalf: ExpressibleByFloatLiteral {
    public init(floatLiteral value: Float) {
        self.init(value)
    }
}

extension SoftwareHalf: CustomStringConvertible {
    public var description: String { Float(self).description }
}

extension Float {
    /// The exact `Float` for a binary16 — every binary16 is representable, so this never rounds.
    public init(_ half: SoftwareHalf) {
        let bits = UInt32(half.bitPattern)
        let sign = (bits & 0x8000) << 16
        let exponent = (bits >> 10) & 0x1F
        let significand = bits & 0x03FF

        switch exponent {
        case 0:
            guard significand != 0 else {
                self = Float(bitPattern: sign) // ±0
                return
            }
            // Subnormal: renormalize by shifting the significand up until the implicit bit appears,
            // paying for each shift with one exponent step.
            var shifted = significand
            var shiftCount: UInt32 = 0
            while shifted & 0x0400 == 0 {
                shifted <<= 1
                shiftCount += 1
            }
            let biasedExponent = 113 - shiftCount // 127 - 15 - shiftCount + 1
            self = Float(bitPattern: sign | (biasedExponent << 23) | ((shifted & 0x03FF) << 13))
        case 0x1F:
            self = Float(bitPattern: sign | 0x7F80_0000 | (significand << 13)) // ±inf or NaN
        default:
            self = Float(bitPattern: sign | ((exponent + 112) << 23) | (significand << 13))
        }
    }
}

private extension SoftwareHalf {
    static func bitPattern(rounding value: Float) -> UInt16 {
        let bits = value.bitPattern
        let sign = UInt16((bits >> 16) & 0x8000)
        let biasedExponent = Int((bits >> 23) & 0xFF)
        let significand = bits & 0x007F_FFFF
        let exponent = biasedExponent - 127 + 15

        if biasedExponent == 0xFF {
            // Preserve NaN-ness; any non-zero payload survives as a quiet NaN.
            return significand == 0 ? sign | 0x7C00 : sign | 0x7E00
        }
        if exponent >= 0x1F {
            return sign | 0x7C00 // Finite but too large for binary16.
        }
        if exponent <= 0 {
            // Below the smallest subnormal's halfway point nothing can round up to a nonzero value.
            guard exponent >= -10 else { return sign }
            // Restore the implicit leading 1 and shift into subnormal position.
            let full = significand | 0x0080_0000
            let shift = UInt32(14 - exponent)
            var rounded = full >> shift
            let roundBit = (full >> (shift - 1)) & 1
            let sticky = full & ((1 << (shift - 1)) - 1) != 0
            if roundBit == 1 && (sticky || rounded & 1 == 1) {
                rounded += 1 // May carry into the smallest normal, which is the correct result.
            }
            return sign | UInt16(rounded)
        }
        // Normal: the exponent and significand fields are adjacent, so a rounding carry out of the
        // significand increments the exponent — including the carry that produces infinity.
        var rounded = UInt16(exponent << 10) | UInt16(significand >> 13)
        let roundBit = (significand >> 12) & 1
        let sticky = significand & 0x0FFF != 0
        if roundBit == 1 && (sticky || rounded & 1 == 1) {
            rounded += 1
        }
        return sign | rounded
    }
}

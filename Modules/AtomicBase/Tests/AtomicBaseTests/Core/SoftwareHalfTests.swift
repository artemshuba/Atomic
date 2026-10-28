//
//  SoftwareHalfTests.swift
//  AtomicBaseTests
//
//  Created by Artem Shuba on 10/08/2026.
//

import Testing
@testable import AtomicBase

/// ``SoftwareHalf`` is only *used* on x86_64, which the engine does not support and nobody tests on
/// — so it is pinned here against the native `Float16` that Apple Silicon provides. Every case
/// compares bit patterns rather than values, because two encodings of the same number (or two NaNs)
/// would compare equal as floats and hide a real encoding bug.
@Suite("Software binary16 matches native Float16")
struct SoftwareHalfTests {
    @Test("Two bytes, matching the GPU pixel stride")
    func layoutMatchesBinary16() {
        #expect(MemoryLayout<SoftwareHalf>.size == 2)
        #expect(MemoryLayout<SoftwareHalf>.stride == MemoryLayout<Float16>.stride)
        #expect(MemoryLayout<SoftwareHalf>.alignment == MemoryLayout<Float16>.alignment)
    }

    @Test("Rounding a Float reproduces Float16's encoding across the interesting magnitudes")
    func roundingMatchesNativeForRepresentativeValues() {
        for value in Self.probeValues {
            #expect(SoftwareHalf(value).bitPattern == Float16(value).bitPattern,
                    "encoding \(value)")
        }
    }

    /// The exhaustive direction: all 65 536 encodings decode to exactly the same `Float`.
    @Test("Every binary16 encoding decodes exactly like Float16")
    func decodingMatchesNativeForEveryEncoding() {
        for raw in UInt16.min...UInt16.max {
            let software = Float(SoftwareHalf(bitPattern: raw))
            let native = Float(Float16(bitPattern: raw))
            if native.isNaN {
                #expect(software.isNaN, "encoding 0x\(String(raw, radix: 16)) should be NaN")
            } else {
                #expect(software.bitPattern == native.bitPattern,
                        "decoding 0x\(String(raw, radix: 16))")
            }
        }
    }

    /// Round-tripping every encoding back through `Float` must be the identity, which catches
    /// rounding that lands one ULP off in the subnormal range.
    @Test("Decode then re-encode is the identity for every finite encoding")
    func roundTripIsLossless() {
        for raw in UInt16.min...UInt16.max {
            let native = Float16(bitPattern: raw)
            guard native.isFinite else { continue }
            #expect(SoftwareHalf(Float(SoftwareHalf(bitPattern: raw))).bitPattern == raw,
                    "round trip 0x\(String(raw, radix: 16))")
        }
    }

    @Test("Saturation and named constants agree with Float16")
    func boundariesMatchNative() {
        #expect(SoftwareHalf.greatestFiniteMagnitude.bitPattern == Float16.greatestFiniteMagnitude.bitPattern)
        #expect(SoftwareHalf.infinity.bitPattern == Float16.infinity.bitPattern)
        #expect(Float(SoftwareHalf.greatestFiniteMagnitude) == Float(Float16.greatestFiniteMagnitude))
        // Overflow saturates to infinity, and the engine's clamp constant is the largest finite.
        #expect(SoftwareHalf(Float.greatestFiniteMagnitude).bitPattern == Float16.infinity.bitPattern)
        #expect(SoftwareHalf(65504).bitPattern == Float16.greatestFiniteMagnitude.bitPattern)
        #expect(SoftwareHalf(-65504).bitPattern == (-Float16.greatestFiniteMagnitude).bitPattern)
    }

    @Test("Literals and NaN behave like the native type")
    func literalsAndNaNMatchNative() {
        let fromIntegerLiteral: SoftwareHalf = 1
        let fromFloatLiteral: SoftwareHalf = 0.5
        #expect(fromIntegerLiteral.bitPattern == Float16(1).bitPattern)
        #expect(fromFloatLiteral.bitPattern == Float16(0.5).bitPattern)
        #expect(Float(SoftwareHalf(Float.nan)).isNaN)
        #expect(SoftwareHalf(Float.infinity).bitPattern == Float16.infinity.bitPattern)
        #expect(SoftwareHalf(-Float.infinity).bitPattern == (-Float16.infinity).bitPattern)
    }

    /// Zero, both subnormal ends, the normal boundary, the ties-to-even cases just under the
    /// smallest subnormal, and the overflow edge — plus a sweep of ordinary colour-range values.
    private static var probeValues: [Float] {
        var values: [Float] = [
            0, -0, 1, -1, 0.5, 2, 65504, -65504, 65520, 65519, 65535, 1e30, -1e30,
            6.103515625e-05,  // smallest normal
            6.097555160522461e-05, // largest subnormal
            5.960464477539063e-08, // smallest subnormal
            2.9802322387695312e-08, // exactly half the smallest subnormal: ties to even → zero
            2.9802322387695318e-08, // a hair above the tie → rounds up
            1.4901161193847656e-08, // far below → zero
            0.1, 0.2, 0.3, 1.0 / 3.0, 2.0 / 255.0, 254.0 / 255.0
        ]
        for step in 0...512 {
            values.append(Float(step) / 512)
            values.append(Float(step) * 127.3)
        }
        return values
    }
}

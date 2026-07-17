//
//  DiagnosticValue.swift
//  AtomicBase
//
//  Created by Artem Shuba on 17/07/2025.
//

import Foundation

/// A single inspected or sampled value in the diagnostics/telemetry model.
///
/// One honest, bounded representation shared by telemetry probes today and, later, world/graph
/// inspection. Unavailable data is represented explicitly by ``unavailable`` — never as a misleading
/// zero — so a consumer can distinguish "value was 0" from "no value this tick".
///
/// - Note: The JSON wire encoding (sorted keys, NaN → null plus a diagnostic, shortest round-trip
///   floats) is defined by the diagnostics envelope and lands with the trace-file writer; this type
///   is the in-memory model those encoders read.
public enum DiagnosticValue: Sendable, Equatable {
    /// A boolean value.
    case bool(Bool)
    /// An integer value.
    case int(Int)
    /// A floating-point value. May be non-finite; callers detect that via ``isFinite``.
    case double(Double)
    /// A text value.
    case string(String)
    /// An ordered numeric tuple, e.g. a position `[x, y, z]`. Components may be non-finite.
    case vector([Double])
    /// No value was available for this sample. Distinct from any zero/empty value.
    case unavailable

    /// A `[x, y, z]` vector value from a ``Vector3``.
    public static func vector3(_ v: Vector3) -> DiagnosticValue {
        .vector([Double(v.x), Double(v.y), Double(v.z)])
    }

    /// The value as a scalar `Double` when it is an ``int`` or ``double``, else `nil`.
    /// Used by scalar predicates; ``vector``/``bool``/``string``/``unavailable`` are not scalars.
    public var scalar: Double? {
        switch self {
        case .int(let value): return Double(value)
        case .double(let value): return value
        case .bool, .string, .vector, .unavailable: return nil
        }
    }

    /// Whether every numeric component of this value is finite.
    ///
    /// `true` for non-numeric values (``bool``/``string``) and for ``unavailable`` (absence of a
    /// value is not a non-finite value). `false` when a ``double`` or any ``vector`` component is
    /// NaN or infinite — the signal an `isFinite` invariant exists to catch.
    public var isFinite: Bool {
        switch self {
        case .bool, .int, .string, .unavailable:
            return true
        case .double(let value):
            return value.isFinite
        case .vector(let components):
            return components.allSatisfy(\.isFinite)
        }
    }

    /// The magnitude of change from `a` to `b`, or `nil` when the two are not comparable.
    ///
    /// Used to bound per-tick change (the teleport/spike detector). Scalars compare by absolute
    /// difference; ``vector`` values of equal length by Euclidean distance; ``bool``/``string`` by a
    /// `0`/`1` changed indicator. Returns `nil` for mismatched cases, ``unavailable`` operands, or a
    /// non-finite result — those are reported through availability and ``isFinite``, not as a delta.
    public static func stepDistance(from a: DiagnosticValue, to b: DiagnosticValue) -> Double? {
        func scalar(_ value: DiagnosticValue) -> Double? {
            switch value {
            case .int(let i): return Double(i)
            case .double(let d): return d
            default: return nil
            }
        }

        let distance: Double?
        switch (a, b) {
        case (.unavailable, _), (_, .unavailable):
            return nil
        case (.bool(let x), .bool(let y)):
            distance = x == y ? 0 : 1
        case (.string(let x), .string(let y)):
            distance = x == y ? 0 : 1
        case (.vector(let x), .vector(let y)):
            guard x.count == y.count else { return nil }
            let sumSquares = zip(x, y).reduce(0.0) { acc, pair in
                let d = pair.0 - pair.1
                return acc + d * d
            }
            distance = sumSquares.squareRoot()
        default:
            guard let x = scalar(a), let y = scalar(b) else { return nil }
            distance = abs(x - y)
        }

        guard let distance, distance.isFinite else { return nil }
        return distance
    }
}

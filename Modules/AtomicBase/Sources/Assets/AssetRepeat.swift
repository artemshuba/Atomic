import Foundation

/// The `repeat` node source: one authored subtree laid out many times along an axis.
///
/// Repetition is the highest-value structural operation in every system the research surveyed, and
/// this is the whole of it: a count (or a run length to fit), a step, and three values every copy can
/// bind to — `$index`, `$total`, `$seed`. "Every third plank darker, each one jittered" is therefore
/// bindings on the authored child, not a new node kind and not code.
///
/// **Copy 0 is the authored subtree itself.** The node's children stay exactly what the document
/// declares; copies `1...n-1` are generated beside them and marked as generated content. That is what
/// keeps a repeat editable (you edit the thing you see) and its document byte-stable (a serializer
/// writes the authored children and skips the copies) — the same split a recipe instance uses.
public struct AssetRepeatDescriptor: Sendable, Equatable {
    /// How a run length and a desired spacing resolve into a count.
    /// Declaration order is menu order, and the default leads: a host renders ``allCases`` directly.
    public enum Fit: String, Sendable, Equatable, CaseIterable {
        /// Adjust the step so the last copy lands exactly on `length` — CGA's repeat-to-fit, and what
        /// a fence between two fixed posts wants.
        case stretch
        /// Keep `spacing` exact and stop before overrunning `length`. The run may end short.
        case keepSpacing
        /// Keep `spacing` exact and overrun `length` rather than leaving a gap.
        case cover
    }

    /// Explicit number of copies. Wins over ``length`` when both are given.
    public var count: Int?
    /// Run length to fill, in metres along ``axis``.
    public var length: Float?
    /// Desired distance between consecutive copies.
    public var spacing: Float
    /// How ``length`` and ``spacing`` resolve into a count.
    public var fit: Fit
    /// Direction copies step along, normalized. Zero-length falls back to `+X`.
    public var axis: Vector3
    /// Base seed for the per-copy `$seed` value.
    public var seed: Int

    /// The most copies one repeat may produce. A document asking for more is clamped rather than
    /// refused: a mistyped length must not be able to hang a load or exhaust memory.
    public static let maximumCount = 4096

    /// Creates a repeat descriptor.
    public init(
        count: Int? = nil,
        length: Float? = nil,
        spacing: Float = 1,
        fit: Fit = .stretch,
        axis: Vector3 = Vector3(1, 0, 0),
        seed: Int = 0
    ) {
        self.count = count
        self.length = length
        self.spacing = spacing
        self.fit = fit
        self.axis = axis
        self.seed = seed
    }

    /// What one repeat resolves to: how many copies, and the step between them.
    public struct Plan: Sendable, Equatable {
        /// Number of copies, at least 1 — copy 0 is the authored subtree.
        public var count: Int
        /// World-space offset between consecutive copies.
        public var step: Vector3
    }

    /// Resolves the descriptor into a concrete count and step.
    ///
    /// - `count` given: used as-is, stepping by `spacing`.
    /// - `length` given: the count comes from the run, by ``fit``.
    /// - neither: a single copy, which makes a repeat with nothing resolved a no-op rather than a
    ///   surprise.
    public func plan() -> Plan {
        let direction = axis.length() > 1e-6 ? axis.normalized() : Vector3(1, 0, 0)
        let spacing = max(self.spacing, 1e-4)

        if let count {
            return Plan(count: clampCount(count), step: direction * spacing)
        }
        guard let length, length > 0 else {
            return Plan(count: 1, step: direction * spacing)
        }

        switch fit {
        case .stretch:
            // Gaps, not copies: a 4 m run at 1 m spacing wants 4 gaps and 5 posts, and rounding the
            // gap count is what makes the step land exactly on `length`.
            let gaps = max(1, Int((length / spacing).rounded()))
            return Plan(count: clampCount(gaps + 1), step: direction * (length / Float(gaps)))
        case .keepSpacing:
            let gaps = max(0, Int((length / spacing).rounded(.down)))
            return Plan(count: clampCount(gaps + 1), step: direction * spacing)
        case .cover:
            let gaps = max(0, Int((length / spacing).rounded(.up)))
            return Plan(count: clampCount(gaps + 1), step: direction * spacing)
        }
    }

    private func clampCount(_ value: Int) -> Int {
        min(max(value, 1), Self.maximumCount)
    }
}

public extension AssetRepeatDescriptor {
    /// Reads a descriptor from a node's authored `repeat` object.
    ///
    /// `values` resolves any `{ param: … }` reference the run carries — a host editing an asset
    /// passes the recipe's declared defaults, so the count it previews is the one the asset ships
    /// with. A reference with no value falls back to its own `default`, exactly as it does on load.
    ///
    /// Returns `nil` when `source` is not an object, which is what a malformed document deserves:
    /// no run rather than a guessed one.
    init?(source: JSONValue, values: [String: Float] = [:]) {
        guard case .object = source,
              let data = try? JSONEncoder().encode(source),
              let file = try? JSONDecoder().decode(SceneRepeatFile.self, from: data) else {
            return nil
        }
        self = file.makeDescriptor(bindings: RecipeParameterBindings(values: values))
    }
}

/// The values a repeated child can bind to, by name.
///
/// Prefixed with `$` so they cannot collide with a recipe's own declared parameters: a recipe is free
/// to declare a parameter called `index`, and it will not be shadowed by the repeat's.
public enum RepeatBindingKeys {
    /// 0-based position in the run.
    public static let index = "$index"
    /// Total number of copies in the run.
    public static let total = "$total"
    /// A deterministic per-copy seed derived from the repeat's own seed and the index.
    public static let seed = "$seed"
    /// Position in the run as `0...1`, so a taper or a gradient needs no division.
    public static let fraction = "$fraction"

    /// Values for one copy of a run.
    ///
    /// The seed derivation is a fixed integer mix, never Swift's `hashValue`: `Hasher` is seeded
    /// per process, so a recipe would render differently on every launch — the exact opposite of the
    /// determinism a seeded recipe promises.
    public static func values(index: Int, total: Int, seed: Int) -> [String: Float] {
        [
            Self.index: Float(index),
            Self.total: Float(total),
            Self.fraction: total > 1 ? Float(index) / Float(total - 1) : 0,
            Self.seed: Float(derivedSeed(base: seed, index: index))
        ]
    }

    /// Whether `key` is one of the repeat's own values rather than a recipe parameter.
    ///
    /// A host uses this to tell "driven by the run" from "driven by a dial" without hard-coding the
    /// four names — they read differently in a panel, and only one of them is something the author
    /// can point at.
    public static func isRepeatValue(_ key: String) -> Bool {
        key == index || key == total || key == seed || key == fraction
    }

    /// SplitMix64's finalizer over `base` and `index`, reduced to a small non-negative integer.
    ///
    /// Deterministic across processes and platforms, and well-mixed enough that neighbouring indices
    /// do not produce neighbouring values — which is what "each one jittered" needs.
    public static func derivedSeed(base: Int, index: Int) -> Int {
        var z = UInt64(bitPattern: Int64(base)) &+ (UInt64(bitPattern: Int64(index)) &* 0x9E37_79B9_7F4A_7C15)
        z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
        z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
        z = z ^ (z >> 31)
        // Kept inside 2^24 so the value survives the Float that carries every binding.
        return Int(z % 16_777_216)
    }
}

/// The `repeat` field as written in an `.ascene`/`.arecipe` node.
///
/// Its scalars accept the ordinary literal-or-reference form, so a run's length is an asset dial like
/// any other value — which is what makes "the fence refits when `length` changes" work with no
/// repeat-specific machinery.
struct SceneRepeatFile: Decodable, Sendable {
    /// The field exactly as authored, references and all.
    ///
    /// Carried so a host can write it back unchanged: the resolved numbers belong to one placement,
    /// and serializing those would turn `length: { param: "length" }` into a literal — silently
    /// unhooking the dial that drives the run.
    let raw: JSONValue
    private let count: RecipeValueComponent?
    private let length: RecipeValueComponent?
    private let spacing: RecipeValueComponent?
    private let fitName: String?
    private let axisComponents: [RecipeValueComponent]?
    private let seed: Int?

    private enum CodingKeys: String, CodingKey {
        case count, length, spacing, fit, axis, seed
    }

    init(from decoder: Decoder) throws {
        raw = (try? JSONValue(from: decoder)) ?? .object([:])
        let container = try decoder.container(keyedBy: CodingKeys.self)
        count = try container.decodeIfPresent(RecipeValueComponent.self, forKey: .count)
        length = try container.decodeIfPresent(RecipeValueComponent.self, forKey: .length)
        spacing = try container.decodeIfPresent(RecipeValueComponent.self, forKey: .spacing)
        fitName = try container.decodeIfPresent(String.self, forKey: .fit)
        axisComponents = try container.decodeIfPresent([RecipeValueComponent].self, forKey: .axis)
        seed = try container.decodeIfPresent(Int.self, forKey: .seed)
    }

    /// The descriptor with every reference resolved against `bindings`.
    ///
    /// An unrecognized `fit` falls back to the default rather than failing the load: the field is a
    /// tuning choice, and refusing a whole scene over a typo in it would be out of proportion.
    func makeDescriptor(bindings: RecipeParameterBindings) -> AssetRepeatDescriptor {
        let axis: Vector3
        if let axisComponents, axisComponents.count == 3 {
            axis = Vector3(
                axisComponents[0].resolve(bindings: bindings),
                axisComponents[1].resolve(bindings: bindings),
                axisComponents[2].resolve(bindings: bindings)
            )
        } else {
            axis = Vector3(1, 0, 0)
        }

        let resolvedLength = length?.resolve(bindings: bindings)
        return AssetRepeatDescriptor(
            count: count.map { Int($0.resolve(bindings: bindings).rounded()) },
            length: resolvedLength,
            spacing: spacing?.resolve(bindings: bindings) ?? 1,
            // `stretch` only makes sense with a run to stretch across; a counted repeat keeps its
            // spacing, so the default follows what the document actually supplied.
            fit: fitName.flatMap(AssetRepeatDescriptor.Fit.init(rawValue:)) ?? (resolvedLength != nil ? .stretch : .keepSpacing),
            axis: axis,
            seed: seed ?? 0
        )
    }
}

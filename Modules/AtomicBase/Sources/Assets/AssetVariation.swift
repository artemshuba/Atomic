import Foundation

/// The two seeded node kinds: `choice` picks one authored alternative, `scatter` spreads copies over
/// a region.
///
/// Both resolve from ``RecipeSeedContext``, so the same recipe and seed reproduce the same instance,
/// and editing one node does not reshuffle its neighbours.

/// A seeded weighted pick among authored alternatives.
///
/// The empty option is deliberately first-class — an option with no `nodes` places nothing. "Half the
/// windows have shutters" is one choice with two options, not a probability field bolted onto every
/// node.
struct SceneChoiceFile: Decodable, Sendable {
    struct Option: Decodable, Sendable {
        /// Relative likelihood. `0` switches an option off without deleting it, which is how an
        /// author auditions a variant.
        let weight: Float
        /// The subtree this option places; absent or empty places nothing.
        let nodes: [SceneNodeFile]

        private enum CodingKeys: String, CodingKey {
            case weight, nodes
        }

        init(from decoder: Decoder) throws {
            let container = try decoder.container(keyedBy: CodingKeys.self)
            weight = try container.decodeIfPresent(Float.self, forKey: .weight) ?? 1
            nodes = try container.decodeIfPresent([SceneNodeFile].self, forKey: .nodes) ?? []
        }
    }

    /// The field exactly as authored, so a host can write it back unchanged.
    let raw: JSONValue
    let options: [Option]
    /// Extra salt, so two choices in one asset can be made to differ (or to agree) deliberately.
    let salt: Int

    private enum CodingKeys: String, CodingKey {
        case options, seed
    }

    init(from decoder: Decoder) throws {
        raw = (try? JSONValue(from: decoder)) ?? .object([:])
        let container = try decoder.container(keyedBy: CodingKeys.self)
        options = try container.decodeIfPresent([Option].self, forKey: .options) ?? []
        salt = try container.decodeIfPresent(Int.self, forKey: .seed) ?? 0
    }

    /// The option this seed picks, or `nil` when the choice declares none.
    func pick(seed: RecipeSeedContext) -> Option? {
        guard !options.isEmpty else { return nil }
        var generator = seed.generator(salt: salt)
        return options[generator.weightedIndex(weights: options.map(\.weight))]
    }
}

/// Seeded placement of a subtree over a region: count, spacing, and per-instance jitter.
///
/// Where ``AssetRepeatDescriptor`` is for content whose position the author cares about, this is for
/// content whose *density* they care about — rocks, tufts, rubble. Instance 0 is the authored subtree
/// at its own transform, exactly as in a repeat: the thing you edit stays where you put it, and the
/// document keeps one authored copy rather than a field of them.
public struct AssetScatterDescriptor: Sendable, Equatable {
    /// Total instances, including the authored one.
    public var count: Int
    /// Region extent on X and Z, centred on the node.
    public var area: Vector2
    /// Smallest allowed distance between instances. `0` disables the check.
    public var minimumDistance: Float
    /// Maximum yaw applied to an instance, in degrees.
    public var rotationJitter: Float
    /// Uniform scale range applied to an instance.
    public var scaleJitter: ClosedRange<Float>
    /// Extra salt for the seed.
    public var salt: Int

    /// The most instances one scatter may produce, for the same reason a repeat is clamped: a
    /// mistyped count must not hang a load.
    public static let maximumCount = 4096

    /// Creates a scatter descriptor.
    public init(
        count: Int = 1,
        area: Vector2 = Vector2(2, 2),
        minimumDistance: Float = 0,
        rotationJitter: Float = 0,
        scaleJitter: ClosedRange<Float> = 1...1,
        salt: Int = 0
    ) {
        self.count = count
        self.area = area
        self.minimumDistance = minimumDistance
        self.rotationJitter = rotationJitter
        self.scaleJitter = scaleJitter
        self.salt = salt
    }

    /// One resolved instance.
    public struct Placement: Sendable, Equatable {
        /// Offset from the scatter node's origin.
        public var position: Vector3
        /// Yaw in radians.
        public var yaw: Float
        /// Uniform scale multiplier.
        public var scale: Float
    }

    /// Resolves the instances **after** the authored one, in order.
    ///
    /// Placement is dart-throwing: sample, reject anything closer than ``minimumDistance``, and give
    /// up on a point after a bounded number of tries. Bounded rather than exhaustive because a region
    /// too small for the count must still finish — it simply ends up denser than asked, which is
    /// visible, instead of hanging, which is not.
    public func placements(seed: RecipeSeedContext) -> [Placement] {
        let total = min(max(count, 1), Self.maximumCount)
        guard total > 1 else { return [] }

        var generator = seed.generator(salt: salt)
        let halfWidth = max(area.x, 0) * 0.5
        let halfDepth = max(area.y, 0) * 0.5
        // The authored instance sits at the node's origin and counts toward spacing, so a scattered
        // rock never lands on top of the one the author placed.
        var accepted: [Vector3] = [.zero]
        var result: [Placement] = []
        result.reserveCapacity(total - 1)

        for _ in 1..<total {
            var candidate = Vector3.zero
            for attempt in 0..<Self.attemptsPerInstance {
                candidate = Vector3(
                    generator.value(in: -halfWidth...halfWidth),
                    0,
                    generator.value(in: -halfDepth...halfDepth)
                )
                let isLast = attempt == Self.attemptsPerInstance - 1
                if isLast || minimumDistance <= 0 || accepted.allSatisfy({ ($0 - candidate).length() >= minimumDistance }) {
                    break
                }
            }
            accepted.append(candidate)
            result.append(Placement(
                position: candidate,
                yaw: generator.value(in: 0...max(rotationJitter, 0)) * .pi / 180,
                scale: generator.value(in: scaleJitter)
            ))
        }
        return result
    }

    /// Tries before a point is accepted where it fell.
    private static let attemptsPerInstance = 24
}

/// The `scatter` field as written in a node.
struct SceneScatterFile: Decodable, Sendable {
    /// The field exactly as authored, so a host can write it back unchanged.
    let raw: JSONValue
    private let count: RecipeValueComponent?
    private let area: [RecipeValueComponent]?
    private let minimumDistance: RecipeValueComponent?
    private let rotationJitter: RecipeValueComponent?
    private let scaleJitter: [RecipeValueComponent]?
    private let salt: Int?

    private enum CodingKeys: String, CodingKey {
        case count, area, minimumDistance, rotationJitter, scaleJitter
        case salt = "seed"
    }

    init(from decoder: Decoder) throws {
        raw = (try? JSONValue(from: decoder)) ?? .object([:])
        let container = try decoder.container(keyedBy: CodingKeys.self)
        count = try container.decodeIfPresent(RecipeValueComponent.self, forKey: .count)
        area = try container.decodeIfPresent([RecipeValueComponent].self, forKey: .area)
        minimumDistance = try container.decodeIfPresent(RecipeValueComponent.self, forKey: .minimumDistance)
        rotationJitter = try container.decodeIfPresent(RecipeValueComponent.self, forKey: .rotationJitter)
        scaleJitter = try container.decodeIfPresent([RecipeValueComponent].self, forKey: .scaleJitter)
        salt = try container.decodeIfPresent(Int.self, forKey: .salt)
    }

    /// The descriptor with every reference resolved against `bindings`.
    func makeDescriptor(bindings: RecipeParameterBindings) -> AssetScatterDescriptor {
        let extent: Vector2
        if let area, area.count >= 2 {
            extent = Vector2(area[0].resolve(bindings: bindings), area[1].resolve(bindings: bindings))
        } else {
            extent = Vector2(2, 2)
        }

        var range: ClosedRange<Float> = 1...1
        if let scaleJitter, scaleJitter.count >= 2 {
            let lower = scaleJitter[0].resolve(bindings: bindings)
            let upper = scaleJitter[1].resolve(bindings: bindings)
            range = lower <= upper ? lower...upper : upper...lower
        }

        return AssetScatterDescriptor(
            count: count.map { Int($0.resolve(bindings: bindings).rounded()) } ?? 1,
            area: extent,
            minimumDistance: minimumDistance?.resolve(bindings: bindings) ?? 0,
            rotationJitter: rotationJitter?.resolve(bindings: bindings) ?? 0,
            scaleJitter: range,
            salt: salt ?? 0
        )
    }
}

public extension AssetScatterDescriptor {
    /// Reads a descriptor from a node's authored `scatter` object, resolving any reference with
    /// `values`. Returns `nil` when the field is not an object.
    init?(source: JSONValue, values: [String: Float] = [:]) {
        guard case .object = source,
              let data = try? JSONEncoder().encode(source),
              let file = try? JSONDecoder().decode(SceneScatterFile.self, from: data) else {
            return nil
        }
        self = file.makeDescriptor(bindings: RecipeParameterBindings(values: values))
    }
}

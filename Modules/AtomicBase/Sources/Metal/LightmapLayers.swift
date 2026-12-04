import Foundation
import simd

/// The layers the scene lightmap keeps its light in (``MetalLightmapPass``): which source each holds, how far
/// its bake has come, and the weight it is shown at.
///
/// Layer 0 holds the environment: the sky a ray meets through the openings, and emissive and unlit
/// surfaces. Each further layer holds one fixture: a light, or the bulbs of one lamp (lights of one kind
/// within ``fixtureRadius`` of the first). It is baked with its first light at unit white and the others
/// relative to it, and shown at the first light's colour times its intensity, so dimming, recolouring or
/// switching a lamp off needs no bake. When the scene has more fixtures than layers, the last layer holds
/// the rest at their own colours. A fixture that leaves the scene keeps its layer, shown at zero, until
/// another needs the room; one that moves takes over the layer of the one it was (same kind, nearest) and
/// re-bakes from that layer's last result.
struct LightmapLayers {
    /// What a layer holds.
    enum Source: Equatable {
        case none
        case environment
        /// One fixture's lights, the first at unit white and the others relative to it.
        case fixture([RenderLight])
        /// Lights at their own colours, when there are more fixtures than layers.
        case group([RenderLight])
    }

    /// A light, or the bulbs of one lamp, as one layer bakes and shows it.
    struct Fixture {
        /// Its lights as the layer bakes them: the first at unit white, the others relative to it.
        var shapes: [RenderLight]
        /// Its lights as they are.
        var lights: [RenderLight]
        /// The first light's colour times its intensity: what the layer is shown at.
        var weight: SIMD3<Float>
    }

    /// One layer's state.
    struct Layer {
        var source: Source = .none
        /// Whether its source is in the scene now; an absent one keeps its light, unshown.
        var isPresent = false
        /// Colour the layer is shown at.
        var weight = SIMD3<Float>(repeating: 0)
        /// Samples per texel in its current sums.
        var samples = 0
        /// Sweeps still to show one by one before its sums restart from settled light.
        var warmupRemaining = 0
        /// Whether its slice of the atlas holds light.
        var holdsLight = false
        /// Whether its sums must be emptied before its next sample.
        var needsReset = false
        /// The lights it bakes, as the bake sees them.
        var bakedLights: [RenderLight] = []
    }

    /// Lights of one kind this close to a fixture's first light, metres, are its bulbs and share its layer.
    static let fixtureRadius: Float = 0.75
    /// Relative colours of a fixture's lights are kept to this step, so float noise does not re-bake it.
    private static let relativeColorStep: Float = 1e-3

    /// Sweeps shown one by one before the sums restart from settled light, after a start from nothing…
    static let initialWarmupSweeps = 8
    /// …and after a change of light, which starts from the layer's last result.
    static let restartWarmupSweeps = 4
    /// Samples per texel the restarted sums need before they are shown instead of the warm-up.
    static let minimumShownSamples = 8
    /// Below this many samples a layer is shown after every sweep, above it every ``laterResolveInterval``.
    static let everySweepSamples = 32
    static let laterResolveInterval = 4

    private(set) var layers: [Layer]
    /// Samples each texel gathers before a layer stops.
    var targetSamples = 0
    /// Whether the shown lightmap must be summed again: a weight changed or a layer was resolved.
    var compositeDirty = true
    /// Whether a layer restarted since the last sweep was encoded, so the sweep must begin again.
    var restartedSinceEncode = false
    /// The weights last set, to tell when the shown lightmap must be summed again.
    private var previousWeights: [SIMD4<Float>] = []

    init(count: Int) {
        layers = Array(repeating: Layer(), count: max(count, 2))
        layers[0].source = .environment
        layers[0].isPresent = true
        layers[0].weight = SIMD3<Float>(repeating: 1)
        restart(0, fresh: true)
    }

    // MARK: - State

    var count: Int { layers.count }

    /// Whether layer `index` gathers samples in the next sweep.
    func isBaking(_ index: Int) -> Bool {
        let layer = layers[index]
        return layer.isPresent && layer.source != .none
            && (layer.warmupRemaining > 0 || layer.samples < targetSamples)
    }

    var isPending: Bool { layers.indices.contains(where: isBaking) }

    /// Layers that gather in the next sweep, as a bit mask.
    var gatheringMask: UInt32 { mask(where: isBaking) }

    /// Layers whose last result a lightmapped hit reads back, as a bit mask.
    var feedbackMask: UInt32 { mask { layers[$0].holdsLight } }

    /// Whether any layer shown holds light.
    var holdsLight: Bool { layers.contains { $0.isPresent && $0.holdsLight } }

    /// Samples of the layer shown that has the fewest; 0 while one warms up.
    var shownSamples: Int {
        let shown = layers.filter { $0.isPresent && $0.source != .none }
        if shown.contains(where: { $0.warmupRemaining > 0 }) {
            return 0
        }
        return shown.map(\.samples).min() ?? 0
    }

    /// Layers that hold a source, present or kept.
    var usedCount: Int { layers.filter { $0.source != .none }.count }

    /// Per layer: rgb = weight, a = 1 when it is shown.
    var weights: [SIMD4<Float>] {
        layers.map { layer in
            let shown = layer.isPresent && layer.holdsLight
            return SIMD4<Float>(layer.weight, shown ? 1 : 0)
        }
    }

    /// Per layer, the lights it bakes.
    var bakedLights: [[RenderLight]] { layers.map(\.bakedLights) }

    /// Layers that hold lamps, as a bit mask; the others hold the daylight: the environment, the sun, and a
    /// group of lights only when all of them are directional.
    var lampMask: UInt32 {
        mask { index in
            switch layers[index].source {
            case .none, .environment:
                return false
            case .fixture(let lights), .group(let lights):
                return lights.contains { $0.type != .directional }
            }
        }
    }

    func layer(_ index: Int) -> Layer { layers[index] }

    // MARK: - Restarts

    /// Starts layer `index`'s samples over: from nothing (`fresh`), or from its last result.
    mutating func restart(_ index: Int, fresh: Bool) {
        layers[index].samples = 0
        layers[index].warmupRemaining = fresh ? Self.initialWarmupSweeps : Self.restartWarmupSweeps
        layers[index].needsReset = true
        if fresh {
            layers[index].holdsLight = false
        }
        compositeDirty = true
        restartedSinceEncode = true
    }

    /// Starts every layer that holds a source over, each from its last result where it has one: the
    /// casters, the shell's materials or the bounce depth changed, which all light passes through.
    mutating func restartAll() {
        for index in layers.indices where layers[index].source != .none {
            restart(index, fresh: !layers[index].holdsLight)
        }
    }

    mutating func didReset(_ index: Int) {
        layers[index].needsReset = false
    }

    // MARK: - Sweeps

    /// What a finished sweep asks of layer `index`.
    enum SweepResult {
        case none
        /// Show the sums.
        case resolve
        /// Show the sums, then empty them: the warm-up is over.
        case resolveAndReset
    }

    mutating func finishSweep(_ index: Int) -> SweepResult {
        if layers[index].warmupRemaining > 0 {
            layers[index].warmupRemaining -= 1
            layers[index].holdsLight = true
            if layers[index].warmupRemaining == 0 {
                layers[index].samples = 0
                return .resolveAndReset
            }
            return .resolve
        }

        layers[index].samples += 1
        let samples = layers[index].samples
        guard samples >= min(Self.minimumShownSamples, targetSamples) else { return .none }

        let due = samples < Self.everySweepSamples || samples % Self.laterResolveInterval == 0
            || samples >= targetSamples
        return due ? .resolve : .none
    }

    // MARK: - Sources

    /// Sets the environment layer's key: a change re-bakes it from its last result.
    mutating func updateEnvironment(changed: Bool) {
        if changed {
            restart(0, fresh: !layers[0].holdsLight)
        }
    }

    /// Gives every fixture a layer, keeping the ones they already have, and sets the weights. Returns
    /// whether the lights any layer bakes changed.
    mutating func assign(lights: [RenderLight]) -> Bool {
        let before = bakedLights
        let fixtures = Self.fixtures(of: lights)
        let overflows = fixtures.count > layers.count - 1
        let singles = Array(1..<(overflows ? layers.count - 1 : layers.count))

        var owner = [Int?](repeating: nil, count: fixtures.count)
        var taken = Set<Int>()
        // A layer that already holds the fixture.
        for (fixture, candidate) in fixtures.enumerated() {
            if let index = singles.first(where: {
                !taken.contains($0) && layers[$0].source == .fixture(candidate.shapes)
            }) {
                owner[fixture] = index
                taken.insert(index)
            }
        }
        // Then the layer of a fixture of the same kind that left (it moved), an empty layer, any other.
        for (fixture, candidate) in fixtures.enumerated() where owner[fixture] == nil {
            let free = singles.filter { !taken.contains($0) }
            guard !free.isEmpty else { break }

            let index: Int
            if let moved = Self.nearestOfSameKind(candidate.shapes[0], among: free, in: layers) {
                index = moved
                restart(index, fresh: !layers[index].holdsLight)
            } else {
                index = free.first { layers[$0].source == .none } ?? free[0]
                restart(index, fresh: true)
            }
            layers[index].source = .fixture(candidate.shapes)
            owner[fixture] = index
            taken.insert(index)
        }

        for index in 1..<layers.count {
            layers[index].isPresent = taken.contains(index)
            layers[index].weight = .zero
        }
        for (fixture, index) in owner.enumerated() {
            guard let index else { continue }
            layers[index].weight = fixtures[fixture].weight
            layers[index].bakedLights = fixtures[fixture].shapes
        }
        if overflows {
            assignGroup(fixtures.indices.filter { owner[$0] == nil }.flatMap { fixtures[$0].lights })
        }

        if bakedLights != before || weights != previousWeights {
            compositeDirty = true
        }
        previousWeights = weights
        return bakedLights != before
    }

    /// The scene's lights as fixtures: each directional light alone, first; then each other light joins
    /// the first fixture of its kind whose first light lies within ``fixtureRadius``.
    static func fixtures(of lights: [RenderLight]) -> [Fixture] {
        let ordered = lights.filter { $0.type == .directional } + lights.filter { $0.type != .directional }
        var groups: [[RenderLight]] = []
        for light in ordered {
            if light.type != .directional,
               let group = groups.firstIndex(where: {
                   $0[0].type == light.type && ($0[0].position - light.position).length() <= fixtureRadius
               }) {
                groups[group].append(light)
            } else {
                groups.append([light])
            }
        }

        return groups.map { members in
            let weight = emitted(by: members[0])
            return Fixture(shapes: members.map { relativeShape(of: $0, to: weight) }, lights: members,
                           weight: weight)
        }
    }

    /// The last layer holds `group` at their own colours.
    private mutating func assignGroup(_ group: [RenderLight]) {
        let index = layers.count - 1
        layers[index].isPresent = true
        layers[index].weight = SIMD3<Float>(repeating: 1)
        guard layers[index].source != .group(group) else { return }

        let wasGroup: Bool
        if case .group = layers[index].source { wasGroup = true } else { wasGroup = false }
        layers[index].source = .group(group)
        layers[index].bakedLights = group
        restart(index, fresh: !(wasGroup && layers[index].holdsLight))
    }

    private func mask(where include: (Int) -> Bool) -> UInt32 {
        layers.indices.reduce(UInt32(0)) { include($1) ? $0 | (1 << UInt32($1)) : $0 }
    }

    /// The colour a light sends out: its colour times its intensity.
    private static func emitted(by light: RenderLight) -> SIMD3<Float> {
        SIMD3<Float>(light.color.x, light.color.y, light.color.z) * light.intensity
    }

    /// `light` as a layer bakes it: its colour relative to the fixture's `weight`, at unit intensity. A
    /// channel the first light does not send out counts as one, so a fixture switched off at its first
    /// light keeps the shape it had when its bulbs were alike.
    private static func relativeShape(of light: RenderLight, to weight: SIMD3<Float>) -> RenderLight {
        let own = emitted(by: light)
        var relative = SIMD3<Float>(repeating: 1)
        for channel in 0..<3 where weight[channel] > 1e-6 {
            relative[channel] = (own[channel] / weight[channel] / relativeColorStep).rounded() * relativeColorStep
        }
        var shape = light
        shape.color = Vector3(relative.x, relative.y, relative.z)
        shape.intensity = 1
        return shape
    }

    /// Among `candidates`, the layer whose fixture's first light is of the same kind as `shape`, nearest to it.
    private static func nearestOfSameKind(_ shape: RenderLight, among candidates: [Int],
                                          in layers: [Layer]) -> Int? {
        var best: (index: Int, distance: Float)?
        for index in candidates {
            guard case .fixture(let others) = layers[index].source, let other = others.first,
                  other.type == shape.type else { continue }

            let offset = other.position - shape.position
            let distance = shape.type == .directional ? 0 : offset.length()
            if best == nil || distance < best!.distance {
                best = (index, distance)
            }
        }
        return best?.index
    }
}

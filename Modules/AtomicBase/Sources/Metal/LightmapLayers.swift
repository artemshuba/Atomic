import Foundation
import simd

/// The layers the scene lightmap keeps its light in (``MetalLightmapPass``): which source each holds, how far
/// its bake has come, and the weight it is shown at.
///
/// Layer 0 holds the environment: the sky a ray meets through the openings, and emissive and unlit
/// surfaces. Each further layer holds one light, baked at unit white and shown at the light's colour times
/// its intensity, so dimming, recolouring or switching a light off needs no bake. When the scene has more
/// lights than layers, the last layer holds the rest at their own colours. A light that leaves the scene
/// keeps its layer, shown at zero, until another light needs the room; a light that moves takes over the
/// layer of the one it was (same kind, nearest) and re-bakes from that layer's last result.
struct LightmapLayers {
    /// What a layer holds.
    enum Source: Equatable {
        case none
        case environment
        /// One light at unit white: its shape, without colour or intensity.
        case light(RenderLight)
        /// Lights at their own colours, when there are more lights than layers.
        case group([RenderLight])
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

    /// Gives every light a layer, keeping the ones they already have, and sets the weights. Returns whether
    /// the lights any layer bakes changed.
    mutating func assign(lights: [RenderLight]) -> Bool {
        let before = bakedLights
        let lightLayers = layers.count - 1
        let overflows = lights.count > lightLayers
        let singles = Array(1..<(overflows ? layers.count - 1 : layers.count))
        // Directional lights (the sun) take their own layers first, then the others in order.
        let order = lights.indices.sorted { first, second in
            let firstSun = lights[first].type == .directional
            let secondSun = lights[second].type == .directional
            return firstSun != secondSun ? firstSun : first < second
        }

        var owner = [Int?](repeating: nil, count: lights.count)
        var taken = Set<Int>()
        // A layer that already holds the light.
        for light in order {
            let shape = Self.shape(of: lights[light])
            if let index = singles.first(where: { !taken.contains($0) && layers[$0].source == .light(shape) }) {
                owner[light] = index
                taken.insert(index)
            }
        }
        // Then the layer of a light of the same kind that left (it moved), an empty layer, any other.
        for light in order where owner[light] == nil {
            let free = singles.filter { !taken.contains($0) }
            guard !free.isEmpty else { break }

            let shape = Self.shape(of: lights[light])
            if let moved = Self.nearestOfSameKind(shape, among: free, in: layers) {
                layers[moved].source = .light(shape)
                restart(moved, fresh: !layers[moved].holdsLight)
                owner[light] = moved
            } else {
                let index = free.first { layers[$0].source == .none } ?? free[0]
                layers[index].source = .light(shape)
                restart(index, fresh: true)
                owner[light] = index
            }
            taken.insert(owner[light]!)
        }

        for index in 1..<layers.count {
            layers[index].isPresent = taken.contains(index)
            layers[index].weight = .zero
        }
        for (light, index) in owner.enumerated() {
            guard let index else { continue }
            let color = lights[light].color
            layers[index].weight = SIMD3<Float>(color.x, color.y, color.z) * lights[light].intensity
            layers[index].bakedLights = [Self.shape(of: lights[light])]
        }
        if overflows {
            assignGroup(lights.indices.filter { owner[$0] == nil }.map { lights[$0] })
        }

        if bakedLights != before || weights != previousWeights {
            compositeDirty = true
        }
        previousWeights = weights
        return bakedLights != before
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

    /// A light as a layer bakes it: unit white, so its colour and intensity become the layer's weight.
    static func shape(of light: RenderLight) -> RenderLight {
        var shape = light
        shape.color = Vector3(1, 1, 1)
        shape.intensity = 1
        return shape
    }

    /// Among `candidates`, the layer whose light is of the same kind as `shape`, nearest to it.
    private static func nearestOfSameKind(_ shape: RenderLight, among candidates: [Int],
                                          in layers: [Layer]) -> Int? {
        var best: (index: Int, distance: Float)?
        for index in candidates {
            guard case .light(let other) = layers[index].source, other.type == shape.type else { continue }

            let offset = other.position - shape.position
            let distance = shape.type == .directional ? 0 : offset.length()
            if best == nil || distance < best!.distance {
                best = (index, distance)
            }
        }
        return best?.index
    }
}

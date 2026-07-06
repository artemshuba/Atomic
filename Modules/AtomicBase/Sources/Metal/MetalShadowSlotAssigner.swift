import Foundation

/// Sticky, budgeted assignment of shadow-map slices to shadow-casting local (point/spot) lights.
///
/// The forward light list is re-prioritized every frame by camera relevance, so which casters reach
/// the shadow passes — and in which order — changes as the camera moves. Assigning slices by list
/// order therefore reassigns them between frames when a scene submits more casters than the
/// configured point/spot shadow budget (`RendererShadowSettings.maxPointShadowLights`/
/// `maxSpotShadowLights`): shadows pop in and out at the
/// budget boundary, and every reassigned slice invalidates the point pass's static-shadow cache (a
/// 6-face cube re-render per light per frame).
///
/// Instead, slot ownership persists across frames with hysteresis:
///
/// - a light that owns a slice keeps it while it remains submitted and shadow-casting;
/// - free slices go to the strongest remaining candidates by camera-relative priority
///   (`intensity · maxChannel · range² / distance²`, the same shape forward light selection uses);
/// - a non-owner evicts the weakest owner only when its priority exceeds the owner's by
///   `takeoverRatio`, so near-equal candidates at the boundary do not thrash slices.
///
/// Lights without a stable identity (`RenderLight.nodeID == nil`) can occupy slices but are never
/// sticky owners. One assigner instance serves one light type; the renderer owns one per shadow pass
/// and must serialize `assign` calls (it mutates owner state).
struct MetalShadowSlotAssigner {
    /// One entry per shadow-map slice: the node identity of the light assigned to it last frame.
    private(set) var owners: [ObjectIdentifier?]

    /// A candidate's priority must exceed the weakest owner's by this factor to steal its slice.
    /// For equal-power lights (priority ∝ 1/distance²) that means moving ~1.4× closer than the
    /// owner — far enough that rank oscillation during smooth camera motion cannot flip slices
    /// every frame, near enough that walking away from the owned lights hands slices over.
    static let takeoverRatio: Float = 2

    init(slotCount: Int) {
        owners = [ObjectIdentifier?](repeating: nil, count: max(0, slotCount))
    }

    /// Assigns slices for this frame and records the resulting owners for the next one.
    /// Returns one `(lightIndex, slice)` pair per granted caster, at most `owners.count` of them.
    mutating func assign(
        ofType type: LightType,
        in lights: [RenderLight],
        cameraPosition: Vector3
    ) -> [(lightIndex: Int, slice: Int)] {
        assign(ofTypes: [type], in: lights, cameraPosition: cameraPosition)
    }

    /// Multi-type variant: one slice pool shared by several light types. The spot pass uses this to
    /// serve `.spot` and `.area` casters from the same budget (area lights fall back to a spot-like
    /// projection map).
    mutating func assign(
        ofTypes types: Set<LightType>,
        in lights: [RenderLight],
        cameraPosition: Vector3
    ) -> [(lightIndex: Int, slice: Int)] {
        let assignments = Self.assignment(
            ofTypes: types, in: lights, owners: owners, cameraPosition: cameraPosition
        )
        for slice in owners.indices {
            owners[slice] = nil
        }
        for assignment in assignments {
            owners[assignment.slice] = lights[assignment.lightIndex].nodeID
        }
        return assignments
    }

    /// Pure assignment used by `assign` and by paths that must not disturb live owner state
    /// (offscreen stills). `owners` is last frame's per-slice light identity.
    static func assignment(
        ofType type: LightType,
        in lights: [RenderLight],
        owners: [ObjectIdentifier?],
        cameraPosition: Vector3
    ) -> [(lightIndex: Int, slice: Int)] {
        assignment(ofTypes: [type], in: lights, owners: owners, cameraPosition: cameraPosition)
    }

    /// Multi-type pure assignment (see `assign(ofTypes:in:cameraPosition:)`).
    static func assignment(
        ofTypes types: Set<LightType>,
        in lights: [RenderLight],
        owners: [ObjectIdentifier?],
        cameraPosition: Vector3
    ) -> [(lightIndex: Int, slice: Int)] {
        guard !owners.isEmpty else { return [] }

        struct Candidate {
            var lightIndex: Int
            var id: ObjectIdentifier?
            var priority: Float
        }
        var candidates: [Candidate] = []
        for (index, light) in lights.enumerated() where types.contains(light.type) && light.castsShadows {
            candidates.append(Candidate(
                lightIndex: index,
                id: light.nodeID,
                priority: priority(of: light, cameraPosition: cameraPosition)
            ))
        }
        guard !candidates.isEmpty else { return [] }

        // Sticky pass: owners still among the candidates keep their slice.
        var assignedLight = [Int?](repeating: nil, count: owners.count)
        var assignedPriority = [Float](repeating: 0, count: owners.count)
        var claimed = Set<Int>()
        for (slice, owner) in owners.enumerated() {
            guard let owner else { continue }
            guard let candidate = candidates.first(where: { $0.id == owner && !claimed.contains($0.lightIndex) })
            else { continue }
            assignedLight[slice] = candidate.lightIndex
            assignedPriority[slice] = candidate.priority
            claimed.insert(candidate.lightIndex)
        }

        // Strongest first; ties broken by submission order so output is deterministic.
        let remaining = candidates
            .filter { !claimed.contains($0.lightIndex) }
            .sorted { lhs, rhs in
                lhs.priority != rhs.priority ? lhs.priority > rhs.priority : lhs.lightIndex < rhs.lightIndex
            }

        for candidate in remaining {
            if let freeSlice = assignedLight.firstIndex(of: nil) {
                assignedLight[freeSlice] = candidate.lightIndex
                assignedPriority[freeSlice] = candidate.priority
                continue
            }
            // Takeover with hysteresis: only a decisively stronger candidate evicts the weakest owner.
            var weakestSlice = 0
            for slice in assignedLight.indices where assignedPriority[slice] < assignedPriority[weakestSlice] {
                weakestSlice = slice
            }
            if candidate.priority > assignedPriority[weakestSlice] * takeoverRatio {
                assignedLight[weakestSlice] = candidate.lightIndex
                assignedPriority[weakestSlice] = candidate.priority
            }
        }

        var result: [(lightIndex: Int, slice: Int)] = []
        for (slice, lightIndex) in assignedLight.enumerated() {
            if let lightIndex {
                result.append((lightIndex: lightIndex, slice: slice))
            }
        }
        return result
    }

    /// Camera-relative caster priority — the same shape the collector uses for forward light
    /// selection, so shadow slices track the lights the forward pass considers most relevant.
    private static func priority(of light: RenderLight, cameraPosition: Vector3) -> Float {
        let channelPower = max(0.001, max(light.color.x, max(light.color.y, light.color.z)))
        let power = max(0, light.intensity) * channelPower
        let toLight = light.position - cameraPosition
        let distanceSquared = max(
            0.01, toLight.x * toLight.x + toLight.y * toLight.y + toLight.z * toLight.z
        )
        let range = max(0.001, light.range)
        return power * range * range / distanceSquared
    }
}

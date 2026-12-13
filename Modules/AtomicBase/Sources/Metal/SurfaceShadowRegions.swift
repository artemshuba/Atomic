import Foundation
import simd

/// Where cached surface shadows may be wrong after shadow casters moved: world boxes around what left and
/// what came, and the light that falls through them. A surface point belongs to a region for a light when
/// a ray from it toward the light, widened by the light's penumbra, passes within ``margin`` of a box.
/// There the forward shader takes the shadow maps over the atlas and the atlas is traced again; everywhere
/// else the atlas stays as it is. The forward shader's `surface_shadow_region_share` mirrors ``share``.
struct SurfaceShadowRegions: Equatable {
    /// The most boxes the frame uniforms carry; more are joined into one.
    static let maximumCount = 4

    /// Metres beyond a box, past the penumbra, where the maps still wholly replace the atlas; the share
    /// then falls to zero over as much again. Covers the trace's own blur and the atlas's bilinear reach.
    static let baseMargin: Float = 0.2

    /// How far a "directional" light's rays reach.
    static let directionalReach: Float = 1.0e5

    /// How far from a moved caster a surface's view of the sky is traced again, in metres: farther away the
    /// caster covers too little of the sky to show.
    static let skyReach: Float = 2.5

    /// The boxes, at most ``maximumCount``.
    let boxes: [AxisAlignedBoundingBox]
    /// Metres beyond a box where the maps wholly replace the atlas, besides the penumbra.
    let margin: Float

    /// Regions around `boxes` for an atlas with `texelSize`-metre texels; nil when there are none.
    init?(boxes: [AxisAlignedBoundingBox], texelSize: Float) {
        guard !boxes.isEmpty else { return nil }

        self.boxes = Self.joined(boxes)
        margin = Self.baseMargin + texelSize
    }

    /// The share of the maps over the atlas, 0...1, at `position` for `light`. For the sky, whole within
    /// ``skyReach`` of a box and none beyond: its rays go every way.
    func share(at position: SIMD3<Float>, light: GPURTShadowLight) -> Float {
        if light.isSky {
            let reach = Self.skyReach + margin
            return boxes.contains { Self.distance(from: position, to: $0) <= reach } ? 1 : 0
        }

        let (direction, reach, cone) = Self.ray(from: position, to: light)
        var share: Float = 0
        for box in boxes {
            let lower = box.min.simd
            let upper = box.max.simd
            let gap = Self.gap(from: position, along: direction, reach: reach, lower: lower, upper: upper)
            let center = (lower + upper) * 0.5
            let radius = simd_length(upper - lower) * 0.5
            let along = min(max(simd_dot(center - position, direction) + radius, 0), reach)
            let allowed = margin + cone * along
            share = max(share, 1 - Self.smoothstep(allowed, allowed + margin, gap))
        }
        return share
    }

    /// Writes the regions into the frame uniforms, with the widest penumbra among `lights`: the shader
    /// does not know which traced light it shades, so it takes the widest.
    func write(to uniforms: inout GPUFrameUniforms, lights: [GPURTShadowLight]) {
        var sunCone: Float = 0
        var sourceExtent: Float = 0
        for light in lights {
            if Self.isDirectional(light) {
                sunCone = max(sunCone, tan(max(light.params.x, 0)))
            } else {
                sourceExtent = max(sourceExtent, Self.sourceExtent(of: light))
            }
        }
        uniforms.surfaceShadowRegionParams = SIMD4(Float(boxes.count), margin, sunCone, sourceExtent)
        var corners = [SIMD4<Float>](repeating: .zero, count: Self.maximumCount * 2)
        for (index, box) in boxes.enumerated() {
            corners[index * 2] = SIMD4(box.min.simd, 0)
            corners[index * 2 + 1] = SIMD4(box.max.simd, 0)
        }
        uniforms.surfaceShadowRegions = (corners[0], corners[1], corners[2], corners[3],
                                         corners[4], corners[5], corners[6], corners[7])
    }

    /// Clears the regions from the frame uniforms: the map weight then covers the whole atlas.
    static func clear(_ uniforms: inout GPUFrameUniforms) {
        uniforms.surfaceShadowRegionParams = .zero
    }

    /// `boxes` without repeats, joined into one when there are more than ``maximumCount``.
    private static func joined(_ boxes: [AxisAlignedBoundingBox]) -> [AxisAlignedBoundingBox] {
        var unique = [AxisAlignedBoundingBox]()
        for box in boxes where !unique.contains(box) {
            unique.append(box)
        }
        guard unique.count > maximumCount, let first = unique.first else { return unique }

        return [unique.dropFirst().reduce(first) { $0.union($1) }]
    }

    /// The unit direction toward `light` from `position`, how far its rays go, and the tangent of the
    /// penumbra's half-angle there.
    private static func ray(from position: SIMD3<Float>, to light: GPURTShadowLight)
        -> (direction: SIMD3<Float>, reach: Float, cone: Float) {
        let place = SIMD3(light.positionOrDirectionAndType.x, light.positionOrDirectionAndType.y,
                          light.positionOrDirectionAndType.z)
        if isDirectional(light) {
            return (simd_normalize(place), directionalReach, tan(max(light.params.x, 0)))
        }
        let toLight = place - position
        let distance = max(simd_length(toLight), 1.0e-3)
        return (toLight / distance, distance, sourceExtent(of: light) / distance)
    }

    /// How much `[lower, upper]` must grow on every side for the ray from `origin` along unit `direction`,
    /// `reach` metres long, to touch it: zero or less when it already does.
    ///
    /// Per axis the ray lies within the grown box's slab for t in [(near - grow)/|d|, (far + grow)/|d|];
    /// the ray touches the box when every such interval and [0, reach] overlap, which each pair of them
    /// turns into one lower bound on the growth.
    static func gap(from origin: SIMD3<Float>, along direction: SIMD3<Float>, reach: Float,
                    lower: SIMD3<Float>, upper: SIMD3<Float>) -> Float {
        let magnitude = simd_abs(direction)
        let forward = direction .>= SIMD3<Float>(repeating: 0)
        let near = SIMD3<Float>.zero.replacing(with: lower - origin, where: forward)
            .replacing(with: origin - upper, where: .!forward)
        let far = SIMD3<Float>.zero.replacing(with: upper - origin, where: forward)
            .replacing(with: origin - lower, where: .!forward)

        var gap = max((near - reach * magnitude).max(), (-far).max())
        for a in 0..<3 {
            for b in 0..<3 where a != b {
                let sum = magnitude[a] + magnitude[b]
                guard sum > 1.0e-6 else { continue }

                gap = max(gap, (near[a] * magnitude[b] - far[b] * magnitude[a]) / sum)
            }
        }
        return gap
    }

    /// How far `position` lies from `box`, zero inside it.
    private static func distance(from position: SIMD3<Float>, to box: AxisAlignedBoundingBox) -> Float {
        let outside = simd_max(simd_max(box.min.simd - position, position - box.max.simd), .zero)
        return simd_length(outside)
    }

    private static func isDirectional(_ light: GPURTShadowLight) -> Bool {
        light.positionOrDirectionAndType.w > 0.5 && light.positionOrDirectionAndType.w < 1.5
    }

    /// The light's radius: its sphere's, or half its rectangle's diagonal.
    private static func sourceExtent(of light: GPURTShadowLight) -> Float {
        let isArea = light.positionOrDirectionAndType.w > 2.5 && light.positionOrDirectionAndType.w < 3.5
        guard isArea else { return max(light.params.x, 0) }

        return simd_length(SIMD2(light.areaTangentAndHalfWidth.w, light.areaBitangentAndHalfHeight.w))
    }

    private static func smoothstep(_ lower: Float, _ upper: Float, _ value: Float) -> Float {
        let t = min(max((value - lower) / max(upper - lower, 1.0e-6), 0), 1)
        return t * t * (3 - 2 * t)
    }
}

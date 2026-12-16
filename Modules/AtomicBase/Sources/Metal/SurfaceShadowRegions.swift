import Foundation
import simd

/// Where cached surface shadows may be wrong after shadow casters moved: world boxes around what left and
/// what came, and the light that falls through them. A surface point belongs to a region for a light when
/// a ray from it toward the light, widened by the light's penumbra, passes within ``margin`` of a box.
/// There the forward shader takes the shadow maps over the atlas and the atlas is traced again; everywhere
/// else the atlas stays as it is. The measure is the shader's `surface_shadow_box_share`: the forward pass shades by it
/// and `surface_shadow_select` picks the texels by it.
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

    /// The lower and the upper corner of each box, as the shaders read them.
    private var packedBoxes: GPUSurfaceShadowBoxes {
        var corners = [SIMD4<Float>](repeating: .zero, count: Self.maximumCount * 2)
        for (index, box) in boxes.enumerated() {
            corners[index * 2] = SIMD4(box.min.simd, 0)
            corners[index * 2 + 1] = SIMD4(box.max.simd, 0)
        }
        return (corners[0], corners[1], corners[2], corners[3], corners[4], corners[5], corners[6], corners[7])
    }

    /// Regions around `boxes` for an atlas with `texelSize`-metre texels; nil when there are none.
    init?(boxes: [AxisAlignedBoundingBox], texelSize: Float) {
        guard !boxes.isEmpty else { return nil }

        self.boxes = Self.joined(boxes)
        margin = Self.baseMargin + texelSize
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
        uniforms.surfaceShadowRegions = packedBoxes
    }

    /// Writes what `surface_shadow_select` needs to pick the texels around the regions for `light`.
    func write(to selection: inout GPUSurfaceShadowSelection, light: GPURTShadowLight) {
        let spread = if light.isSky {
            Self.skyReach + margin
        } else {
            Self.isDirectional(light) ? tan(max(light.params.x, 0)) : Self.sourceExtent(of: light)
        }
        selection.params = SIMD4(Float(boxes.count), margin, spread, Self.directionalReach)
        selection.boxes = packedBoxes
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

    private static func isDirectional(_ light: GPURTShadowLight) -> Bool {
        light.positionOrDirectionAndType.w > 0.5 && light.positionOrDirectionAndType.w < 1.5
    }

    /// The light's radius: its sphere's, or half its rectangle's diagonal.
    private static func sourceExtent(of light: GPURTShadowLight) -> Float {
        let isArea = light.positionOrDirectionAndType.w > 2.5 && light.positionOrDirectionAndType.w < 3.5
        guard isArea else { return max(light.params.x, 0) }

        return simd_length(SIMD2(light.areaTangentAndHalfWidth.w, light.areaBitangentAndHalfHeight.w))
    }
}

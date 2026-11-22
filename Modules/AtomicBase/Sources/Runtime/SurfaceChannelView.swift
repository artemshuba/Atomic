import Foundation

/// A group of a host surface's own channels, which its forward shading writes instead of its lighting.
///
/// Set ``MetalRenderer/surfaceChannelView`` and render the surface over a plane to read it back into
/// textures: baking a procedural material. Only host surface shaders (`atomic_shade_surface` and its
/// sheen and fibre forms) write the groups; built-in materials draw their debug view. Pair it with a
/// non-shaded ``RendererDebugViewMode`` such as `.albedo`, so temporal and post features stay off, and
/// switch specular anti-aliasing off, so the clearcoat roughness is the surface's own.
///
/// Every group is RGB with values in 0…1, linear. The readback target may encode them as sRGB.
public enum SurfaceChannelView: Int, CaseIterable, Sendable, Equatable {
    /// Base colour (linear albedo).
    case baseColor = 1
    /// World-space shading normal as `n * 0.5 + 0.5`.
    case normal = 2
    /// Ambient occlusion, roughness, metallic: the glTF ORM layout.
    case occlusionRoughnessMetallic = 3
    /// Dielectric specular strength halved (it runs 0…2), clearcoat amount, clearcoat roughness.
    case specularClearcoat = 4
    /// Emission `e` as `e / (1 + e)`, which keeps it in range; `x / (1 - x)` recovers it.
    case emission = 5
    /// Sheen tint.
    case sheenTint = 6
    /// Sheen amount, sheen roughness, zero.
    case sheenParameters = 7

    /// The surface channel views start past every debug view in the shader's view code.
    static let shaderCodeBase = 100

    /// The value the forward shader reads as its view code.
    var shaderCode: Float {
        Float(Self.shaderCodeBase + rawValue)
    }
}

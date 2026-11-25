import Metal

extension RenderFrameSnapshot {
    /// Whether any visible surface is smooth enough for injected reflections to reach it: the test the
    /// prepass (`f_gbuffer_smoothest`) and the forward shader make per pixel, made once per material, so
    /// a frame with nothing glossy in it spends nothing on them.
    func hasSurfaceSmoother(than maxRoughness: Float) -> Bool {
        var seen = Set<ObjectIdentifier>()
        for cold in visibleItems.cold where seen.insert(ObjectIdentifier(cold.materialBox)).inserted {
            if let surface = Self.surface(of: cold.material), Self.smoothestLobe(of: surface) < maxRoughness {
                return true
            }
        }
        return false
    }

    /// The surface the raster prepasses bind for `material`.
    private static func surface(of material: RasterMaterialSnapshot) -> SurfaceProperties? {
        switch material {
        case .basic(let basic): basic.surface
        case .grid(let grid): grid.surface
        case .texture(let texture): texture.surface
        case .shader(let shader): shader.fallback.surface
        case .portalBackdrop, .fallback: nil
        }
    }

    /// Least clear coat that makes the coat what a reflection follows (`ssrMinCoat`).
    private static let minCoat: Float = 0.05

    private static func smoothestLobe(of surface: SurfaceProperties) -> Float {
        surface.clearcoat > minCoat ? min(surface.roughness, surface.clearcoatRoughness) : surface.roughness
    }
}

import Metal

extension RenderFrameSnapshot {
    /// Whether any visible surface is smooth enough for injected reflections to reach it: the test the
    /// prepass (`f_gbuffer_smoothest`) and the forward shader make per pixel, made once per material, so
    /// a frame with nothing glossy in it spends nothing on them.
    func hasSurfaceSmoother(than maxRoughness: Float) -> Bool {
        visibleItems.cold.contains { $0.materialBox.reflectionSurface.x < maxRoughness }
    }

    /// What injected reflections see of `material`: `x` the roughness of its smoothest lobe, `y` its
    /// metallic. A material without a surface reads as fully rough, so nothing is traced on it.
    static func reflectionSurface(of material: RasterMaterialSnapshot) -> SIMD2<Float> {
        guard let surface = surface(of: material) else { return SIMD2<Float>(1, 0) }
        return SIMD2<Float>(min(max(smoothestLobe(of: surface), 0), 1), min(max(surface.metallic, 0), 1))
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

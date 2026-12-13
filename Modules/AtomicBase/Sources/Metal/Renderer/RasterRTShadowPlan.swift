import Metal
import simd

/// Immutable per-frame RT light packing from captured values and a captured capability.
struct RasterRTShadowPlan {
    /// Packed ray-traced lights, one per assigned mask layer (index = layer).
    let lights: [GPURTShadowLight]
    /// Mask layer per light in `snapshot.lights` order (-1 = shadow-map path). Aligned so the
    /// forward pass can index it by the same light index it packs `GPULight` from.
    let layerForLightIndex: [Int]
    /// Whether the surface atlas traces the sky's visibility too (`RendererInteriorDaylightSettings`), after the
    /// lights' layers. Only with cached surface shadows.
    var tracesSkyOnSurfaces = false

    var isActive: Bool { !lights.isEmpty || tracesSkyOnSurfaces }

    static let inactive = RasterRTShadowPlan(lights: [], layerForLightIndex: [])

    /// Mask layers one frame may trace: one directional plus the local budget. Bounds the whole
    /// plan, directional lights included, because `rt_shadow_denoise` filters at most
    /// `RT_SHADOW_MAX_MASK_LAYERS` (which must equal this) — a layer above it would reach the forward
    /// pass unwritten. Ray-traced lights past the bound fall back to their shadow map.
    static let maxMaskLayers = RendererShadowSettings.maxRayTracedShadowLights + 1

    static func make(
        lights: [RenderLight],
        settings: RendererShadowSettings,
        supportsRayTracing: Bool
    ) -> RasterRTShadowPlan {
        // Gate on device capability (not `rtShadowPass`, which is created lazily with the shader
        // library on first render). `encodeRayTracedShadowMask` re-checks the pass before tracing.
        guard settings.isEnabled,
              settings.allowsRayTracedShadows,
              supportsRayTracing else {
            return .inactive
        }

        let forwardLights = Array(lights.prefix(MetalRenderer.maxRasterForwardLights))
        var layerForLightIndex = [Int](repeating: -1, count: forwardLights.count)
        var packed: [GPURTShadowLight] = []
        var localCount = 0
        let localBudget = RendererShadowSettings.maxRayTracedShadowLights

        for (index, light) in forwardLights.enumerated() {
            guard light.castsShadows, light.shadowTechnique == .rayTraced else { continue }
            if light.type == .ambient { continue }
            guard packed.count < maxMaskLayers else { break }
            let isDirectional = light.type == .directional
            if !isDirectional {
                guard localCount < localBudget else { continue }
                localCount += 1
            }
            let layer = packed.count
            layerForLightIndex[index] = layer

            let typeValue: Float
            let positionOrDirection: SIMD3<Float>
            let radiusParam: Float
            var areaTangentAndHalfWidth = SIMD4<Float>.zero
            var areaBitangentAndHalfHeight = SIMD4<Float>.zero
            switch light.type {
            case .directional:
                typeValue = 1
                // Store the unit direction *toward* the light (light.direction is the travel direction).
                let dir = simd_normalize(SIMD3<Float>(light.direction.x, light.direction.y, light.direction.z))
                positionOrDirection = -dir
                radiusParam = max(0, light.angularRadius)
            case .spot:
                typeValue = 2
                positionOrDirection = SIMD3<Float>(light.position.x, light.position.y, light.position.z)
                radiusParam = max(0, light.sourceRadius)
            case .area:
                // Rect area light: the trace kernel samples shadow-ray targets uniformly across the
                // rect itself, so the penumbra matches the LTC shading's anisotropic footprint.
                typeValue = 3
                positionOrDirection = SIMD3<Float>(light.position.x, light.position.y, light.position.z)
                radiusParam = 0
                let tangent = simd_normalize(SIMD3<Float>(
                    light.areaTangent.x, light.areaTangent.y, light.areaTangent.z))
                let forward = simd_normalize(SIMD3<Float>(
                    light.direction.x, light.direction.y, light.direction.z))
                let bitangent = simd_cross(tangent, forward)
                areaTangentAndHalfWidth = SIMD4<Float>(tangent, max(light.areaWidth * 0.5, 0.0001))
                areaBitangentAndHalfHeight = SIMD4<Float>(bitangent, max(light.areaHeight * 0.5, 0.0001))
            default:
                typeValue = 0
                positionOrDirection = SIMD3<Float>(light.position.x, light.position.y, light.position.z)
                radiusParam = max(0, light.sourceRadius)
            }

            packed.append(GPURTShadowLight(
                positionOrDirectionAndType: SIMD4<Float>(positionOrDirection, typeValue),
                params: SIMD4<Float>(radiusParam, max(light.range, 0.001), Float(layer), 0),
                areaTangentAndHalfWidth: areaTangentAndHalfWidth,
                areaBitangentAndHalfHeight: areaBitangentAndHalfHeight
            ))
        }

        let tracesSky = settings.cachesRayTracedShadowsOnSurfaces && settings.interiorDaylight.tracesSkyOnSurfaces
        guard !packed.isEmpty || tracesSky else { return .inactive }
        return RasterRTShadowPlan(lights: packed, layerForLightIndex: layerForLightIndex,
                                  tracesSkyOnSurfaces: tracesSky)
    }
}

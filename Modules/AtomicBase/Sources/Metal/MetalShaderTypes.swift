import Metal
import simd

struct GPUFrameUniforms {
    var viewProj: simd_float4x4
    var cameraPositionAndTime: SIMD4<Float>
    var ambientColorAndLightCount: SIMD4<Float>
    var rendererOptions: SIMD4<Float>
    var environmentLighting: SIMD4<Float>
    var environmentSpecularLighting: SIMD4<Float>
    // Cascaded shadow maps: one light view-projection per cascade (4 slots, `shadowParameters.z`
    // gives the active count). The shader picks a cascade with `shadowCascadeSplits`.
    var shadowCascade0: simd_float4x4
    var shadowCascade1: simd_float4x4
    var shadowCascade2: simd_float4x4
    var shadowCascade3: simd_float4x4
    /// Far view-space depth of each cascade (x...w), for cascade selection by fragment view depth.
    var shadowCascadeSplits: SIMD4<Float>
    /// World size of one shadow-map texel in each cascade (x...w) — for constant-width penumbra and
    /// resolution-aware normal bias.
    var shadowCascadeTexelSizes: SIMD4<Float>
    var shadowOptions: SIMD4<Float>
    /// x = strength, y = softness texels, z = active cascade count, w = normal bias (texels).
    var shadowParameters: SIMD4<Float>
    /// xyz = camera forward (world space), for computing a fragment's view depth.
    var cameraForward: SIMD4<Float>
    /// x = diffuse IBL enabled, y = specular IBL enabled, z = max specular mip level, w = IBL intensity.
    var iblParameters: SIMD4<Float>
    // Spot-light shadow maps: one perspective light view-projection per shadow-casting spot (4 slots,
    // `spotShadowParams.y` gives the active count). A light's `shadowData.y` indexes into these.
    var spotShadowViewProj0: simd_float4x4
    var spotShadowViewProj1: simd_float4x4
    var spotShadowViewProj2: simd_float4x4
    var spotShadowViewProj3: simd_float4x4
    /// x = 1 / spot shadow map size (texel size), y = active spot shadow count, z = world-space
    /// normal offset for the spot shadow lookup (acne control), w = reserved.
    var spotShadowParams: SIMD4<Float>
    /// x = tile size in pixels, y = tile columns, z = tile rows, w = max lights per tile.
    var forwardTileOptions: SIMD4<Float>
    /// rgb = linear fog color, w = exponential fog density. Packed by ``RendererFogSettings``.
    var fogColorAndDensity: SIMD4<Float>
    /// x = fog enabled (0/1), y = start distance, z = max opacity, w = reserved.
    var fogParams: SIMD4<Float>
    /// x = volumetrics enabled, y = scattering, z = absorption, w = anisotropy.
    var volumetricParams: SIMD4<Float>
    /// rgb = ambient in-scatter color, w = ambient intensity.
    var volumetricAmbient: SIMD4<Float>
    /// x = max distance, y = sample count, z = height falloff, w = height.
    var volumetricOptions: SIMD4<Float>
    /// x = specular AA enabled, y = normal-variance strength, z = max roughness increase, w = reserved.
    var specularAAOptions: SIMD4<Float>
    var atmosphereEnabledRadii: SIMD4<Float> = .zero
    var atmosphereRayleigh: SIMD4<Float> = .zero
    var atmosphereMie: SIMD4<Float> = .zero
    var atmospherePlanetCenter: SIMD4<Float> = .zero
    /// x = volumetric raymarch jitter strength, y = temporal dither frame, z = local-light anisotropy. Packed by
    /// ``RendererVolumetricSettings``. Appended slot — never reorder (shared GPU-layout rule).
    var volumetricRender: SIMD4<Float> = .zero
    /// Section-cut clip plane equation `(nx, ny, nz, -distance)`: a fragment is kept when
    /// `dot(clipPlane, float4(worldPos, 1)) >= 0` and discarded otherwise. `.zero` (default) disables
    /// the cut (`w = 0` and a zero normal make the test always pass), so a scene with no clip plane is
    /// byte-identical. Appended slot — never reorder (shared GPU-layout rule).
    var clipPlane: SIMD4<Float> = .zero
    /// Section-cut cap fill: rgb = linear cap color, w = cut enabled (1 when ``clipPlane`` is active,
    /// 0 otherwise). Used by the cap draw to shade flattened back-faces. Appended slot.
    var clipCapColorAndEnabled: SIMD4<Float> = .zero
    /// Ray-traced shadows: x = RT shadow mask active (0/1), y = mask layer
    /// count, z = surface atlas, w = reserved. When x == 0 the forward path samples no RT mask and matches
    /// the shadow-map-only build. Appended slot — never reorder (shared GPU-layout rule).
    var rtShadowOptions: SIMD4<Float> = .zero
    /// HDR render-space ordering: x = defer view transform (0/1). When x >= 0.5 the
    /// forward / sky / particle writers emit **scene-referred linear HDR** (skipping exposure +
    /// tone mapping), and the post composite applies the view transform at the end — so temporal
    /// (TAA) and screen-space GI accumulation happen in HDR, and weighted-OIT composites before the
    /// tone map. When x == 0 (the default) each writer tone-maps inline exactly as before, so the
    /// display-referred post chain is byte-identical. yzw = reserved. Appended slot — never reorder
    /// (shared GPU-layout rule).
    var viewTransformOptions: SIMD4<Float> = .zero
    /// Screen-space GI injection: x = active (0/1), y = intensity, z/w = 1/viewport
    /// width/height in pixels (to map `fragCoord` to the injection texture's uv). When x >= 0.5 the
    /// forward shader samples the bound SSGI irradiance texture (texture 26) and, weighted by its
    /// confidence, replaces the constant-ambient/IBL diffuse irradiance with the gathered bounce.
    /// `.zero` (the default, every SSGI-off frame) skips the sample — byte-identical. Appended
    /// slot — never reorder (shared GPU-layout rule).
    var ssgiOptions: SIMD4<Float> = .zero
    /// Rect area-light shadow-map PCSS source radius per spot-shadow slice. Each lane stores the
    /// rect half-diagonal divided by the spot projection width factor; the shader divides by the
    /// receiver light-space distance to get a UV footprint. Zero keeps ordinary spot shadows on
    /// their historical PCF path. Appended slot — never reorder (shared GPU-layout rule).
    var spotShadowAreaRadii: SIMD4<Float> = .zero
    /// Atmosphere transport parity: rgb = ozone-like absorption, w = atmosphere shell thickness.
    /// Appended (rather than inserted beside the original atmosphere fields) so every established
    /// `ShaderMaterialFrame` offset remains stable. A zero slot is the no-ozone legacy behavior.
    var atmosphereOzone: SIMD4<Float> = .zero
    /// Scene and sky inputs for shader materials (appended):
    /// clip space to world, for turning a depth sample into a position.
    var inverseViewProj: simd_float4x4 = matrix_identity_float4x4
    /// xy = the pass target's size in pixels, zw = its reciprocal. Set per pass.
    var viewportSize: SIMD4<Float> = .zero
    /// x = texture(16) holds the opaque scene colour behind the draw, y = texture(32) holds its depth;
    /// 0 = the slot holds a placeholder. Set per pass.
    var sceneInputs: SIMD4<Float> = .zero
    /// The frame's sky for reflections: rgb = linear zenith colour, w = sky kind (0 none, 1 gradient,
    /// 2 environment cube in texture(9)).
    var skyZenith: SIMD4<Float> = .zero
    /// rgb = linear horizon colour, w = environment intensity.
    var skyHorizon: SIMD4<Float> = .zero
    /// rgb = linear ground colour, w = highest mip of texture(9).
    var skyGround: SIMD4<Float> = .zero
    /// xyz = direction toward the sky's sun, w = glow exponent.
    var skySunDirection: SIMD4<Float> = .zero
    /// rgb = linear sun colour, w = intensity.
    var skySunColor: SIMD4<Float> = .zero
    /// Per cascade (x..w): the offset added to the cascade's uv to reach its window in the wrapped
    /// map (``DirectionalShadowWindow/wrapOffset``), across and down.
    var shadowCascadeWrapU: SIMD4<Float> = .zero
    var shadowCascadeWrapV: SIMD4<Float> = .zero
    /// Section-cut bound (``ClipPlane/bound``) equation: with a bound, a fragment is cut only where
    /// it is also on the culled side of this plane (`max(dot(clipPlane, p), dot(clipBound, p)) < 0`).
    /// `.zero` (default) means no bound, so single-plane cuts are unchanged. Appended slot.
    var clipBound: SIMD4<Float> = .zero
    /// World → clip of the top-down sky-occlusion map (texture 33). Appended slot.
    var skyOcclusionViewProj: simd_float4x4 = matrix_identity_float4x4
    /// x = enabled (0/1), y = strength, z = ray reach (m), w = world height of the map's top plane.
    var skyOcclusionParams: SIMD4<Float> = .zero
    /// x = depth range (m) below the top plane, y = texel world size (m), z = normal offset (m),
    /// w = softness (m).
    var skyOcclusionDepth: SIMD4<Float> = .zero
    /// xyz = world position of probe (0,0,0), w = enabled (0/1). Appended slot.
    var probeVolumeOrigin: SIMD4<Float> = .zero
    /// xyz = metres between probes per axis, w = distance cap of the depth maps (m).
    var probeVolumeSpacing: SIMD4<Float> = .zero
    /// xyz = probes per axis, w = probe tiles per atlas row.
    var probeVolumeCounts: SIMD4<Float> = .zero
    /// x = intensity open to the sky, y = intensity under cover, z = normal bias (m), w = view bias (m).
    var probeVolumeParams: SIMD4<Float> = .zero
    /// Per cascade: the part of its clip xy where a shadow lookup can meet a caster, xy = minimum,
    /// zw = maximum (``setCascadeCasterReach(_:)``). Appended slot.
    var shadowCascadeCasterReach0: SIMD4<Float> = MetalShadowFrame.wholeCascadeRect
    var shadowCascadeCasterReach1: SIMD4<Float> = MetalShadowFrame.wholeCascadeRect
    var shadowCascadeCasterReach2: SIMD4<Float> = MetalShadowFrame.wholeCascadeRect
    var shadowCascadeCasterReach3: SIMD4<Float> = MetalShadowFrame.wholeCascadeRect
    /// Reflection injection: x = active (0/1), y = the roughness past which a surface keeps the
    /// environment, zw = 1/viewport size in pixels. When active the forward shader reads this frame's
    /// traced reflections (texture 37) and, weighted by their confidence, they replace the environment
    /// in the specular lobes. Appended slot.
    var reflectionOptions: SIMD4<Float> = .zero
    /// Scene lightmap (``RendererLightmapSettings``): x = active (0/1), y = intensity open to the sky,
    /// z = the daylight's intensity under cover, w = the lamps'. When active a draw with a place in the atlas
    /// (`MaterialUniforms.lightmap`) reads its indirect light from textures 38 (the daylight) and 39 (the
    /// lamps) instead of the ambient, the probes and SSGI. Appended slot.
    var lightmapParams: SIMD4<Float> = .zero
    /// Sky occlusion's light (``RendererSkyOcclusionSettings/shelteredDirectionalIntensity``): x = scale of
    /// the directional lights on surfaces under cover, 1 = none; y = classified, z = sheltered channels, w = roof Y. Appended slot.
    var skyOcclusionLight = SIMD4<Float>(1, 0, 0, 0)
    /// Where the shadow maps stand in for the cached surface shadows (``SurfaceShadowRegions``): x = box count, 0 when
    /// the map weight covers the whole atlas; y = margin in metres; z = the widest directional penumbra's tangent;
    /// w = the widest lamp's radius in metres. Appended slot.
    var surfaceShadowRegionParams: SIMD4<Float> = .zero
    /// The boxes, two entries each: xyz = the lower corner, then the upper. Appended slot.
    var surfaceShadowRegions: (SIMD4<Float>, SIMD4<Float>, SIMD4<Float>, SIMD4<Float>,
                               SIMD4<Float>, SIMD4<Float>, SIMD4<Float>, SIMD4<Float>) =
        (.zero, .zero, .zero, .zero, .zero, .zero, .zero, .zero)
    /// Daylight in closed rooms (``RendererInteriorDaylightSettings``): x = the surface atlas layer of sky
    /// visibility, -1 none; y = 1 where the room grid (texture 41) is bound, plus the share of the old light it
    /// holds below the new, else 0; z = how far in front of a surface its room is looked up, metres; w = cell size,
    /// metres. Appended slot.
    var interiorDaylightParams = SIMD4<Float>(-1, 0, 0, 0)
    /// The room grid's world (x, z) origin, then its columns and rows. Appended slot.
    var interiorDaylightGrid: SIMD4<Float> = .zero
    /// The room grid's world Y range: x = floor, y = ceiling; z = the daylight's gain in a room; w = the weight of
    /// the sky's layer over what stands in for it (``setSkyLayer(_:weight:)``). Appended slot.
    var interiorDaylightHeights: SIMD4<Float> = .zero
    var volumetricBoundsMin: SIMD4<Float> = .zero
    var volumetricBoundsMax: SIMD4<Float> = .zero
    var volumetricFootprint: SIMD32<UInt32> = .zero

    /// Sets the surface atlas's layer of the sky, nil for none, and its weight while it eases in: 0...1 over the
    /// room's mean share of the sky, 1...2 over the layer after it, which holds the sky as it was before.
    mutating func setSkyLayer(_ layer: Int?, weight: Float) {
        interiorDaylightParams.x = Float(layer ?? -1)
        interiorDaylightHeights.w = weight
    }
}

/// Uniforms for the raster post pass (`f_raster_bloom_composite`). Carries the color-grade controls
/// screen-space ambient occlusion controls, and public bloom controls applied after opaque raster
/// shading. Built from ``RendererBloomSettings``, ``RendererColorGradeSettings``, and
/// ``RendererAmbientOcclusionSettings``; ``identity`` preserves the renderer's default post look.
struct GPURasterPostUniforms {
    /// rgb = multiplicative tint, w = saturation.
    var tintAndSaturation: SIMD4<Float>
    /// x = grade enabled (0/1), y = contrast, z = lift, w = reserved.
    var gradeParams: SIMD4<Float>
    /// x = AO enabled (0/1), y = intensity, z = radius pixels, w = depth bias.
    var aoParams: SIMD4<Float>
    /// x = bloom enabled (0/1), y = threshold, z = intensity, w = radius multiplier.
    var bloomParams: SIMD4<Float>
    /// x = bloom soft knee, yzw = reserved.
    var bloomOptions: SIMD4<Float>
    /// x = AO radius-mode flag (0 = pixels, 1 = world), y = world radius in metres, z = projection
    /// vertical scale (P11), w = SSGI occlusion handoff (composite only: `1` fades AO toward 1 by
    /// the SSGI hit confidence bound at texture 6; `0` everywhere else). xyz are packed by
    /// ``RendererAmbientOcclusionSettings/gpuWorldParams(projectionMatrix:)``. Appended slot —
    /// never reorder (shared GPU-layout rule).
    var aoWorldParams: SIMD4<Float> = SIMD4<Float>(0, 0.5, 1, 0)
    /// x/y = perspective depth→view-distance terms A/B (`viewDistance = B / (depth + A)`).
    /// z enables per-channel AO shares, w marks OIT composed into HDR before post. Packed by ``RendererAmbientOcclusionSettings/gpuDepthParams(projectionMatrix:)``.
    /// Appended slot — never reorder.
    var aoDepthParams: SIMD4<Float> = .zero
    /// x = post-composite AO source mode (`0` inline full-resolution estimate, `1` reduced-resolution
    /// bilinear upsample, `2` reduced-resolution depth-aware bilateral upsample), y = bilateral depth
    /// sigma in view metres, z = the frame's resolution over that of the view at rest (0 = 1), w = reserved. Packed by
    /// ``RendererAmbientOcclusionSettings/gpuUpsampleParams(reducedActive:)``. When mode is `0` the
    /// composite estimates AO inline and never samples the reduced AO texture. Appended slot — never
    /// reorder (shared GPU-layout rule).
    var aoUpsampleParams: SIMD4<Float> = .zero
    /// x = AO technique (0 = SSAO paired-sample estimator, 1 = GTAO horizon-slice),
    /// y = GTAO slice count, z = GTAO steps per horizon side, w = GTAO temporal dither frame (the
    /// TAA frame index while TAA is active, 0 otherwise — grazing-angle banding fix). Packed by
    /// ``RendererAmbientOcclusionSettings/gpuTechniqueParams``. `.zero` default keeps SSAO, so
    /// pre-item-25 callers are byte-identical. Appended slot — never reorder (shared GPU-layout rule).
    var aoTechniqueParams: SIMD4<Float> = .zero
    /// HDR render-space ordering: x = view transform deferred to this composite (0/1),
    /// y = exposure in stops, z = tone-mapping mode (``RendererToneMappingMode`` raw value), w =
    /// reserved. When x >= 0.5 the scene color sampled by the composite is scene-referred linear HDR
    /// (the forward writers skipped exposure + tone mapping) and the composite applies
    /// exposure → tone map after AO/bloom compose and before grading. `.zero` default keeps the
    /// display-referred path byte-identical. Appended slot — never reorder (shared GPU-layout rule).
    var viewTransformParams: SIMD4<Float> = .zero
    /// Vignette (shared raster + PT still): x = intensity (0 = off — the appended-slot
    /// default, so every pre-item-27 caller is byte-identical), y = radius (corner-normalized distance
    /// where the darkening completes; ~1 reaches the corners), z = softness (smoothstep width inward
    /// from the radius), w = reserved. Applied at the very end of `f_raster_bloom_composite`, after
    /// color grade, so it darkens the final image edges independently of whether grading is enabled.
    /// Packed by ``RendererColorGradeSettings/gpuVignette``. Appended slot — never reorder (shared
    /// GPU-layout rule).
    var vignette: SIMD4<Float> = .zero

    static let identity = GPURasterPostUniforms(
        tintAndSaturation: SIMD4<Float>(1, 1, 1, 1),
        gradeParams: SIMD4<Float>(0, 1, 0, 0),
        aoParams: SIMD4<Float>(0, 0.35, 4, 0.002),
        bloomParams: RendererBloomSettings().gpuParams,
        bloomOptions: RendererBloomSettings().gpuOptions
    )
}

struct GPUDrawUniforms {
    var model: simd_float4x4
    var normalMatrix: simd_float3x3
    /// x = participates in the section-cut clip plane (1) or opts out / renders whole (0); y = cap
    /// pass flag (1 = flatten back-faces onto the plane and shade with the cap color, 0 = normal
    /// forward draw); zw = reserved. Appended slot — kept `.zero`-default so the stock forward path
    /// (no clip) is unchanged. `setVertexBytes` per draw, so appending is layout-safe.
    var clipControl: SIMD4<Float> = .zero
}

/// Frame uniforms for the raster velocity pass (`v_velocity`/`f_velocity`).
///  Mirrors the MSL `VelocityFrameUniforms`. A dedicated struct — not an appended
/// ``GPUFrameUniforms`` slot — so the shared forward layout is untouched by the velocity lane.
struct GPUVelocityFrameUniforms {
    /// Current view-projection, **jitter-free** — motion vectors stay jitter-free while TAA
    /// jitters the color projection (the PT/MetalFX convention, test-locked on the PT side).
    var viewProj: simd_float4x4
    /// Previous frame's jitter-free view-projection.
    var prevViewProj: simd_float4x4
    /// xy = motion target size in pixels, zw = reserved.
    var viewport: SIMD4<Float>
}

/// The section cut's two equations as the shadow passes bind them at vertex buffer(3): the plane and
/// its bound (``ClipPlane/boundEquation``), zero for no cut and no bound. Mirrors the MSL
/// `SectionCutEquations`.
struct GPUSectionCutEquations: Equatable {
    var plane: SIMD4<Float> = .zero
    var bound: SIMD4<Float> = .zero

    /// The equations of `clipPlane`, or zeros without one.
    init(_ clipPlane: ClipPlane?) {
        plane = clipPlane?.equation ?? .zero
        bound = clipPlane?.boundEquation ?? .zero
    }
}

/// Per-draw uniforms for the raster velocity pass. Mirrors the MSL `VelocityDrawUniforms`.
/// `setVertexBytes` per draw, so layout changes are append-only like every shared GPU struct.
struct GPUVelocityDrawUniforms {
    /// Current object-to-world transform.
    var model: simd_float4x4
    /// Previous-frame object-to-world transform — `model` unless the object is a tracked rigid
    /// mover (see ``ObjectMotionTracker``), in which case `delta * model` reconstructs it.
    var prevModel: simd_float4x4
    /// World-space section equation; zero for no cut or an exempt object. Appended to the
    /// velocity-only ABI; both scalar and instanced shaders evaluate it before writing depth.
    var clipPlane: SIMD4<Float> = .zero
    /// The section's bound equation (``ClipPlane/boundEquation``); zero for none. Appended.
    var clipBound: SIMD4<Float> = .zero
}

/// Uniforms for the TAA resolve pass (`f_taa_resolve`). Mirrors the MSL
/// `TAAUniforms`.
struct GPUTemporalAAUniforms {
    /// x = history feedback (`RendererAntiAliasingSettings/temporalFeedback`), y = history valid
    /// (0 = output the current frame unblended and restart accumulation), z = HDR resolve
    /// (scene-referred inputs, Karis luminance-weighted blend — HDR ordering), w = carry the current
    /// frame's alpha (the indirect share the post AO reads) instead of writing 1.
    var params: SIMD4<Float>
}

/// Uniforms for the screen-space GI passes (`f_ssgi_gather` / `f_ssgi_temporal` /
/// `f_ssgi_upsample`). Mirrors the MSL `SSGIUniforms`.
struct GPUSSGIUniforms {
    /// Unjittered current view-projection — matches the velocity-pass depth the gather marches.
    var viewProj: simd_float4x4
    /// Inverse of ``viewProj`` for world-position reconstruction.
    var invViewProj: simd_float4x4
    /// xyz = world camera position.
    var cameraPos: SIMD4<Float>
    /// x = gather radius (world metres), y = ray count, z = march step count, w = hit thickness (m).
    var params0: SIMD4<Float>
    /// x = temporal jitter frame index, y = history feedback, z = history valid (0/1), w = reserved.
    var params1: SIMD4<Float>
    /// x/y = perspective depth→view-distance terms A/B (`viewDistance = B / (depth + A)`),
    /// z = bilateral upsample depth sigma (view metres), w = reserved.
    var depthParams: SIMD4<Float>
}

/// Uniforms for the light-source visual pass (`f_light_visual`). Carries the
/// inverse view-projection for per-pixel ray reconstruction, the world direction *toward* the light,
/// and the disc/glare parameters. Angular sizes are cosines so the fragment shader compares against a
/// dot product directly.
struct GPULightVisualUniforms {
    /// Inverse view-projection, matching the sky pass, for reconstructing the world ray per pixel.
    var inverseViewProj: simd_float4x4
    /// xyz = normalized world direction toward the light; w = cos(angular radius) (the disc edge).
    var lightDirectionAndCosRadius: SIMD4<Float>
    /// xyz = linear HDR disc color; w reserved (kept for 16-byte alignment).
    var discColorAndCosInner: SIMD4<Float>
    /// xyz = linear HDR glare color (discColor * glareIntensity); w = glare falloff exponent.
    var glareColorAndFalloff: SIMD4<Float>
}

/// Per-mip parameters for the specular prefilter compute kernel (`ibl_prefilter`).
struct GPUIBLPrefilterParams {
    var roughness: Float
    var mipSize: UInt32
    var mipLevel: UInt32
    var envBaseSize: UInt32
}

struct GPUViewportGridVertex {
    var position: SIMD3<Float>
    var color: SIMD4<Float>
}

struct GPUViewportGridPlaneVertex {
    var position: SIMD3<Float>
}

struct GPUViewportGridUniforms {
    var minorColorAlpha: SIMD4<Float>
    var majorColorAlpha: SIMD4<Float>
    var xAxisColorAlpha: SIMD4<Float>
    var zAxisColorAlpha: SIMD4<Float>
    /// x = spacing, y = major line interval, z = minor line width in pixels, w = major line width.
    var spacingAndLineWidths: SIMD4<Float>
    /// x = axis line width in pixels, y = fade start distance, z = fade end distance, w = reserved.
    var axisAndFade: SIMD4<Float>
}

struct GPUViewportIconVertex {
    var position: SIMD2<Float>
    var color: SIMD4<Float>
}

/// One vertex of an instanced viewport-icon glyph template, in icon-local pixels. `base` scales with
/// the per-instance size; `normal` is the constant-thickness offset (so line width stays fixed while
/// the glyph scales). Final screen position = `base * instance.size + normal + instance.center`.
struct GPUViewportIconTemplateVertex {
    var base: SIMD2<Float>
    var normal: SIMD2<Float>
}

/// Per-instance data for an instanced viewport icon (one per light/camera gizmo).
struct GPUViewportIconInstance {
    var center: SIMD2<Float>
    var size: Float
    var pad: Float
    var color: SIMD4<Float>
}

/// One vertex of the shared viewport-billboard quad template.
struct GPUViewportBillboardTemplateVertex {
    var localPosition: SIMD2<Float>
}

/// Per-instance data for world-anchored viewport billboards.
struct GPUViewportBillboardInstance {
    /// xyz = world position, w = screen-space size in pixels.
    var worldPositionAndSize: SIMD4<Float>
    /// rgba = linear color and alpha.
    var colorAndAlpha: SIMD4<Float>
    /// x = rotation radians, yzw = reserved.
    var options: SIMD4<Float>
}

/// Per-batch viewport-billboard uniforms.
struct GPUViewportBillboardUniforms {
    /// xy = drawable size in pixels, z = shape raw value, w = reserved.
    var drawableSizeAndShape: SIMD4<Float>
}

struct GPUSelectionOutlineUniforms {
    var color: SIMD4<Float>
    var options: SIMD4<Float> // x=texel width, y=texel height, z=thickness pixels
}

struct GPUObjectHighlightUniforms {
    var color: SIMD4<Float> // rgb = linear colour, a = opacity
}

struct GPUSelectionWireUniforms {
    var color: SIMD4<Float>
}

struct GPUSkyUniforms {
    var inverseViewProj: simd_float4x4
    var cameraPosition: SIMD4<Float>   // xyz
    var zenithColor: SIMD4<Float>      // linear rgb
    var horizonColor: SIMD4<Float>     // linear rgb
    var groundColor: SIMD4<Float>      // linear rgb
    var sunDirection: SIMD4<Float>     // xyz = normalized direction toward sun, w = glow exponent
    var sunColor: SIMD4<Float>         // rgb linear, w = intensity
    var environment: SIMD4<Float>      // x = sample equirect texture (0/1), y = intensity
    var stars: SIMD4<Float>            // x = enabled, y = density, z = brightness, w = size
    var starColorSeed: SIMD4<Float>    // rgb = linear color, w = seed
    /// x = enabled, y = scale, z = opacity, w = coverage.
    var noiseLayer0: SIMD4<Float>
    /// rgb = linear color, w = blend mode raw value.
    var noiseLayer0ColorMode: SIMD4<Float>
    /// xy = drift, z = seed, w = softness.
    var noiseLayer0MotionSeedSoftness: SIMD4<Float>
    /// x = enabled, y = scale, z = opacity, w = coverage.
    var noiseLayer1: SIMD4<Float>
    /// rgb = linear color, w = blend mode raw value.
    var noiseLayer1ColorMode: SIMD4<Float>
    /// xy = drift, z = seed, w = softness.
    var noiseLayer1MotionSeedSoftness: SIMD4<Float>
    /// x = atmosphere enabled, y = bottom radius, z = top radius, w = intensity.
    var atmosphereEnabledRadii: SIMD4<Float>
    /// rgb = Rayleigh scattering coefficient, w = Rayleigh scale height.
    var atmosphereRayleigh: SIMD4<Float>
    /// x = Mie scattering, y = Mie scale height, z = anisotropy g, w = Mie extinction.
    var atmosphereMie: SIMD4<Float>
    /// xyz = planet center (world), w unused.
    var atmospherePlanetCenter: SIMD4<Float>
    /// rgb = ozone-like absorption coefficient, w = atmosphere thickness (append-only).
    var atmosphereOzone: SIMD4<Float>
}

/// Mirrors `DownsampleUniforms` in `EditorOverlays.metal`.
struct GPUDownsampleUniforms {
    var sourceTexelSize: SIMD2<Float>
    var factor: UInt32
    var pad: UInt32 = 0
    /// Output-dither amplitude in sRGB-encoded units (one 8-bit step = `1/255`); `0` disables the
    /// dither. Set only when this pass performs the still path's *last* quantisation — the HDR
    /// offscreen path, whose post composite writes a float intermediate. Appended slot — never
    /// reorder (shared GPU-layout rule); the `0` default keeps every pre-existing caller
    /// byte-identical.
    var ditherAmplitude: Float = 0
    var pad2: UInt32 = 0
}

/// One camera-facing particle billboard instance uploaded to `v_particle`.
///
/// Mirrors `ParticleInstance` in `Particles.metal`; the 48-byte layout is asserted by
/// `ParticleRenderTests`.
struct GPUParticleInstance {
    /// xyz = world-space center, w = billboard edge length in world units.
    var worldPositionAndSize: SIMD4<Float>
    /// rgb = linear tint, a = alpha.
    var colorAndAlpha: SIMD4<Float>
    /// x = rotation radians, y = sprite-sheet frame index, zw = reserved.
    var params: SIMD4<Float>
}

/// Per-batch uniforms for the particle pass, shared by every instance in one draw.
///
/// Mirrors `ParticleBatchUniforms` in `Particles.metal`.
struct GPUParticleBatchUniforms {
    /// xyz = world-space camera right vector used to expand the billboard quad.
    var cameraRight: SIMD4<Float>
    /// xyz = world-space camera up vector used to expand the billboard quad.
    var cameraUp: SIMD4<Float>
    /// x = sprite columns, y = sprite rows, z = has-texture (0/1), w = soft-circle (0/1).
    var atlas: SIMD4<Float>
}

/// Uniforms for the screen-space reflection ray-march pass. Mirrors `SSRUniforms` in
/// `ScreenSpaceReflection.metal`.
struct GPUSSRUniforms {
    /// World→clip transform used to project marched ray points to screen UVs.
    var viewProj: simd_float4x4
    /// Clip→world transform used to reconstruct world positions from depth.
    var invViewProj: simd_float4x4
    /// xyz = world-space camera position.
    var cameraPos: SIMD4<Float>
    /// x = intensity, y = max ray distance, z = thickness, w = max roughness.
    var params0: SIMD4<Float>
    /// x = edge fade, y = step count, z = cone-blur strength (0 = legacy sharp), w = reserved.
    var params1: SIMD4<Float>
    /// Ray-traced miss fallback (stage 2): x = enabled (0/1), y = temporal jitter frame index
    /// (−1 = no jitter, sharp rays), z = diffuse-IBL bound (0/1), w = reserved.
    var rtOptions: SIMD4<Float> = .zero
    /// xyz = brightest directional light's world direction (from the light), w = 1 when present.
    var rtSunDirection: SIMD4<Float> = .zero
    /// rgb = that light's color × intensity, w = reserved.
    var rtSunColor: SIMD4<Float> = .zero
    /// rgb = constant ambient light applied at RT hit points, w = reserved.
    var rtAmbient: SIMD4<Float> = .zero
}

/// Uniforms of the injected reflection trace (`f_reflection_trace`).
struct GPUReflectionTraceUniforms {
    /// This frame's world→clip transform, the one its prepass depth was drawn with.
    var viewProj: simd_float4x4
    /// Its inverse, to rebuild world positions from that depth.
    var invViewProj: simd_float4x4
    /// World→clip of the frame the scene color was kept from.
    var previousViewProj: simd_float4x4
    /// xyz = world-space camera position.
    var cameraPos: SIMD4<Float>
    /// x = intensity, y = max ray distance, z = thickness, w = max roughness.
    var params0: SIMD4<Float>
    /// x = edge fade, y = step count, z = cone-blur strength, w = dither frame.
    var params1: SIMD4<Float>
}


struct GPUPathTracerTriangle {
    var v0: SIMD4<Float>
    var v1: SIMD4<Float>
    var v2: SIMD4<Float>
    /// xyz = geometric normal, w = lighting enabled (0/1).
    var normalAndLighting: SIMD4<Float>
    /// rgb = linear base color, w = roughness.
    var baseColorAndRoughness: SIMD4<Float>
    /// x = metallic, y = specular strength, z = emissive (0/1), w = reserved.
    var material: SIMD4<Float>
    /// rgb = linear explicit emission color, w = emission strength.
    var emissionColorAndStrength: SIMD4<Float>
    /// x = clearcoat amount, y = clearcoat roughness, zw = reserved.
    var clearcoat: SIMD4<Float>
    /// rgb = linear sheen tint, w = sheen amount.
    var sheen: SIMD4<Float>
    /// x = anisotropy amount, y = anisotropy rotation radians, z = sheen roughness, w = reserved.
    var anisotropy: SIMD4<Float>
    /// xy = vertex 0 uv, zw = vertex 1 uv.
    var uv0uv1: SIMD4<Float>
    /// xy = vertex 2 uv, z = legacy diffuse texture slot for compatibility, w = reserved.
    var uv2AndTexture: SIMD4<Float>
    /// x=diffuse, y=roughness, z=metallic, w=ambient-occlusion texture slot (-1 if absent).
    var textureSlots: SIMD4<Float>
    /// x=packed ORM, y=specular, z=normal, w=displacement texture slot (-1 if absent).
    var textureSlots2: SIMD4<Float>
    /// x=emission texture slot, y=alpha-cutout mask slot, z=subsurface mask slot (-1 if absent),
    /// w=reserved.
    var textureSlots3: SIMD4<Float>
    /// x=roughness factor, y=metallic factor, z=AO strength, w=displacement scale.
    var textureFactors: SIMD4<Float>
    /// x = transmission, y = ior, z = thickness, w = attenuation distance.
    var transmission: SIMD4<Float>
    /// rgb = linear attenuation color, w = subsurface amount.
    var attenuationAndSubsurface: SIMD4<Float>
    /// rgb = linear subsurface color, w = subsurface radius.
    var subsurfaceColorAndRadius: SIMD4<Float>
    /// Per-object motion delta `prevWorld * inverse(curWorld)` — the affine transform mapping this frame's
    /// world-space hit point to that surface point's world position LAST frame (per-object motion
    /// vectors). Stored as three rows of a 4x4; the affine bottom row is implicit `[0,0,0,1]`. Identity for
    /// a static object and for deformers (camera-only fallback), so the motion AOV stays bit-identical to
    /// the camera-only path on static scenes. Appended — GPU-struct layout is append-only.
    var motionRow0: SIMD4<Float>
    var motionRow1: SIMD4<Float>
    var motionRow2: SIMD4<Float>
    /// Secondary (baked-lighting) UV set: xy = vertex 0 uv1, zw = vertex 1 uv1. The raster path samples
    /// baked-lighting layers by `Vertex.uv1`; the path tracer needs the same per-corner set to interpolate
    /// it at a hit. Zero for meshes with no second UV set. Appended — layout is append-only.
    var lightmapUV01: SIMD4<Float>
    /// xy = vertex 2 uv1, z = active baked-lighting layer count (0 disables the whole stack), w = the
    /// material's diffuse transmission (``SurfaceProperties/diffuseTransmission``).
    var lightmapUV2AndCount: SIMD4<Float>
    /// Atlas slots for baked-lighting layers 0…3 (-1 if absent). Layer 0 is `TextureMaterial.lightmapTexture`.
    var lightmapSlots: SIMD4<Float>
    /// Per-layer scalar weights matching ``lightmapSlots``; `TextureMaterial.lightLayerWeights` with
    /// missing entries defaulted to 1. A weight is per-frame animation state, not material identity.
    var lightLayerWeights: SIMD4<Float>
    /// World-space vertex normals at `v0`/`v1`/`v2` (xyz; w unused). The hit interpolates them into the
    /// shading normal — the smooth normal the raster path interpolates — while `normalAndLighting.xyz`
    /// stays the face normal for ray offsets and facing. Zero lanes fall back to the face normal on the
    /// GPU. Appended — GPU-struct layout is append-only.
    var vertexNormal0: SIMD4<Float>
    var vertexNormal1: SIMD4<Float>
    var vertexNormal2: SIMD4<Float>
    /// World-space authored tangents at `v0`/`v1`/`v2` (xyz, packed as ``VertexTangent``'s
    /// `int1010102Normalized`; w reserved). Zero lanes derive the normal-map frame from the UVs.
    /// Appended — GPU-struct layout is append-only.
    var vertexTangents: SIMD4<UInt32>
}

struct GPUPathTracerBVHNode {
    /// xyz = bounds minimum, w = reserved.
    var boundsMin: SIMD4<Float>
    /// xyz = bounds maximum, w = reserved.
    var boundsMax: SIMD4<Float>
    /// x = left child, y = right child, z = triangle start, w = triangle count. Child indices
    /// are UInt32.max for leaves.
    var data: SIMD4<UInt32>
}

struct GPUPathTracerTextureRegion {
    /// xy = atlas origin, zw = atlas scale for local wrapped UVs.
    var originAndScale: SIMD4<Float>
    /// xy = local texel size for finite-difference normal fallback, zw = reserved.
    var texelSizeAndFlags: SIMD4<Float>
}

struct GPUPathTracerUniforms {
    var cameraPosition: SIMD4<Float>
    var cameraForward: SIMD4<Float>
    var cameraRight: SIMD4<Float>
    var cameraUp: SIMD4<Float>
    /// x = width, y = height, z = tan(fovY / 2), w = aspect ratio.
    var viewport: SIMD4<Float>
    /// x/y = principal point offset, z = triangle count, w = light count.
    var principalPointAndCounts: SIMD4<Float>
    /// rgb = linear ambient light, w = reserved.
    var ambient: SIMD4<Float>
    /// rgb = linear zenith/constant color, w = background mode (0 constant, 1 procedural sky).
    var backgroundZenith: SIMD4<Float>
    var backgroundHorizon: SIMD4<Float>
    var backgroundGround: SIMD4<Float>
    /// x = exposure stops, y = tone mapping mode, z = denoise strength, w = reserved.
    var viewOptions: SIMD4<Float>
    /// x = BVH node count, y = root node index, zw = reserved.
    var acceleration: SIMD4<UInt32>
    /// x = progressive sample index, yzw = reserved.
    var accumulation: SIMD4<UInt32>
    /// View-projection matrix for exporting RT hit distances into a raster depth target.
    var viewProjection: simd_float4x4
    /// x = volumetrics enabled, y = scattering, z = absorption, w = anisotropy.
    var volumetricParams: SIMD4<Float>
    /// rgb = ambient in-scatter color, w = ambient intensity.
    var volumetricAmbient: SIMD4<Float>
    /// x = max distance, y = sample count, z = height falloff, w = height.
    var volumetricOptions: SIMD4<Float>
    /// Previous frame's view-projection matrix, used to reproject hits into the prior frame for the
    /// screen-space motion-vector AOV (temporal reprojection / MetalFX temporal denoised upscaler).
    var previousViewProjection: simd_float4x4
    /// Sampling-quality knobs (appended — GPU-struct append-only). x = MIS mode for the single-sample-NEE
    /// vs BSDF-hit emitter pair (0 = binary lobe-split, 1 = balance heuristic). y = total emissive power
    /// (sum of `luminance(radiance) * area` over all emitters), so a BSDF continuation that hits an emitter
    /// can reconstruct that emitter's NEE selection pdf without the emitter-buffer index. z = environment
    /// importance sampling (0/1). w = diagnostic force-uniform emitter selection (0/1).
    var samplingParams: SIMD4<Float>
    /// ReSTIR reuse knobs (appended — GPU-struct append-only). x = spatial reuse enabled (0/1); the kernel
    /// merges neighbouring pixels' previous-frame reservoirs when this and the temporal reservoir state are
    /// both active. y = spatial tap count, z = spatial radius in pixels, w = reserved.
    var restirReuse: SIMD4<Float>
    /// Thin-lens depth-of-field knobs (appended — GPU-struct append-only). x = lens aperture radius in
    /// world units (`0` = pinhole, byte-identical to the classic primary ray). y = focus-plane distance in
    /// world units along the forward axis. z = keep resolve denoise active past the live-preview early-sample
    /// window (used by still renders). w = reserved.
    var cameraLens: SIMD4<Float>
    /// Environment lighting as light transport sees it: rgb = linear radiance of the surroundings (the
    /// scene's `SceneEnvironment.lighting` colour × intensity, or the image-based diffuse constant),
    /// w = 1 when authored. With w = 0 the background colour doubles as the environment light (the legacy
    /// behaviour). Appended — GPU-struct layout is append-only.
    var environmentLighting: SIMD4<Float>
    /// Frame slicing and light selection (appended — GPU-struct layout is append-only). x = this frame's
    /// slice of the image, y = slices per sample (0 or 1 traces the whole image every frame), z = slice tile
    /// side in pixels, w = analytic light sampling (0 = every light, 1 = one light per vertex).
    var frameSlice: SIMD4<UInt32> = .zero
    var volumetricBoundsMin: SIMD4<Float> = .zero
    var volumetricBoundsMax: SIMD4<Float> = .zero
    var volumetricFootprint: SIMD32<UInt32> = .zero
    var volumetricRender: SIMD4<Float> = .zero // z = local-light anisotropy, as in raster
}

struct GPUSelectionWireVertex {
    var position: SIMD3<Float>
}

/// One emissive triangle for path-tracer next-event estimation (P2). World-space and self-contained
/// so it is independent of acceleration-structure triangle ordering (works for both PT backends).
struct GPUPathTracerEmissiveLight {
    /// xyz = world-space triangle vertex 0; w = power CDF upper bound (emitter selection scan).
    var v0: SIMD4<Float>
    /// xyz = world-space triangle vertex 1; w = selection pdf (power / totalPower).
    var v1: SIMD4<Float>
    /// xyz = world-space triangle vertex 2; w = total emissive power (broadcast to every emitter).
    var v2: SIMD4<Float>
    /// rgb = emitted radiance (emission colour * strength), w = triangle area.
    var emissionAndArea: SIMD4<Float>
    /// Walker alias table for O(1) power-proportional emitter selection on many-emitter scenes (appended,
    /// GPU-struct append-only). x = alias emitter index (as float), y = accept threshold q in [0,1]:
    /// draw a bucket `i = floor(u * n)` and a second uniform `v`; keep emitter `i` if `v < q_i`, else its
    /// alias `x`. The per-emitter selection pdf stays `v1.w` (used for the NEE / MIS pdf math). zw reserved.
    /// A one-element identity table is written when the alias build is skipped (empty / zero-power lists),
    /// so the GPU can always take the alias path. The CDF in `v0.w` is retained as a documented fallback.
    var aliasData: SIMD4<Float>

    init(
        v0: SIMD4<Float>,
        v1: SIMD4<Float>,
        v2: SIMD4<Float>,
        emissionAndArea: SIMD4<Float>,
        aliasData: SIMD4<Float> = .zero
    ) {
        self.v0 = v0
        self.v1 = v1
        self.v2 = v2
        self.emissionAndArea = emissionAndArea
        self.aliasData = aliasData
    }
}

/// Per-pixel ReSTIR DI reservoir (temporal + spatial reuse). Stores the *selected light sample* (so its
/// target pdf can be re-evaluated at the reusing pixel), not shaded colour, plus the store-time surface
/// geometry so a spatial-reuse neighbour can be rejected across depth/normal discontinuities. 48 bytes,
/// 16-byte aligned.
struct GPUReservoir {
    /// x = selected emitter index (as float; emitter counts are small so exactly representable),
    /// y/z = barycentric (u, v) of the sample point on that emitter, w = M (effective sample count).
    var sample: SIMD4<Float>
    /// x = W (unbiased contribution weight), y = target pdf of the selected sample at store time,
    /// z = valid (0/1), w = reserved.
    var weight: SIMD4<Float>
    /// Store-time surface geometry, for the spatial-reuse validity guard (appended —
    /// GPU-struct append-only). xyz = world-space shading normal at the storing pixel's primary hit,
    /// w = primary-hit distance (view depth proxy). Spatial reuse compares a neighbour's geometry against
    /// the current pixel's and rejects the tap on a normal or depth discontinuity (avoids bias across edges).
    var geometry: SIMD4<Float>

    init() {
        self.sample = .zero
        self.weight = .zero
        self.geometry = .zero
    }
}

struct GPULight {
    /// xyz = world position, w = type (0 point / 1 directional / 2 spot).
    var positionAndType: SIMD4<Float>
    var directionAndRange: SIMD4<Float>
    var colorAndIntensity: SIMD4<Float>
    /// x = point-light shadow cube-array slice (-1 = none), y = spot-light shadow map slice
    /// (-1 = none), z = cos(inner cone half-angle), w = cos(outer cone half-angle). z/w are only
    /// meaningful for spot lights.
    var shadowData: SIMD4<Float>
    /// x = participates in renderer volumetrics (0/1), y = volumetric multiplier, z = distance
    /// falloff mode for point/spot (0 = smooth quadratic window, 1 = linear), w = lighting channels
    /// (``LightingChannels/shaderValue``; 0 = every channel).
    var volumetricData: SIMD4<Float>
    /// Ray-traced shadows: x = RT shadow-mask layer index (-1 = this light has no RT mask; it uses its
    /// shadow map, unchanged), yzw = reserved. Appended field, default -1 so a non-RT light is
    /// byte-identical. Never reorder (append-only GPU-layout rule).
    var rtShadowData: SIMD4<Float> = SIMD4<Float>(-1, 0, 0, 0)
    /// Rect area light (type 3, LTC): xyz = world-space unit tangent (the axis the rect's width
    /// spans; the bitangent is `cross(direction, tangent)`), w = half-width in meters. Appended
    /// field, zero for non-area lights (never read for types 0-2). Never reorder (append-only
    /// GPU-layout rule).
    var areaTangentAndHalfWidth: SIMD4<Float> = .zero
    /// Rect area light (type 3, LTC): x = half-height in meters, y = two-sided flag (0 one-sided /
    /// 1 both faces emit). Point light (type 0): xy = its shade's bottom and top opening half-angles
    /// (`LightShade`, with the axis and edge in ``areaTangentAndHalfWidth`` and the transmittance in
    /// `rtShadowData.yzw`). zw = reserved.
    /// Appended field, zero otherwise.
    var areaData: SIMD4<Float> = .zero

    static let empty = GPULight(
        positionAndType: SIMD4<Float>(0, 0, 0, 0),
        directionAndRange: SIMD4<Float>(0, -1, 0, 1),
        colorAndIntensity: SIMD4<Float>(0, 0, 0, 0),
        shadowData: SIMD4<Float>(-1, -1, 1, 1),
        volumetricData: .zero
    )
}

/// One ray-traced light entry for ``MetalRTShadowPass`` — mirrors the MSL `RTShadowLight`.
struct GPURTShadowLight: Equatable {
    /// The type of the sky's layer on the surface atlas (`rt_sky_bake`): not a light the forward pass shades.
    static let skyType: Float = 4

    /// xyz = world position (point/spot/area rect center) or unit direction toward the light
    /// (directional), w = type (0 point / 1 directional / 2 spot / 3 area rect / 4 the sky).
    var positionOrDirectionAndType: SIMD4<Float>
    /// x = source radius (point/spot) or angular radius in radians (directional), y = range,
    /// z = mask layer index, w = reserved (the sky: a key of the rooms its rays may end in).
    var params: SIMD4<Float>
    /// Area rect (type 3): xyz = world-space unit tangent (the rect's width axis), w = half-width
    /// in meters. Appended field, zero for non-area lights (append-only GPU-layout rule).
    var areaTangentAndHalfWidth: SIMD4<Float> = .zero
    /// Area rect (type 3): xyz = world-space unit bitangent (`cross(tangent, forward)`, the rect's
    /// height axis — same corner layout the LTC shading uses), w = half-height in meters. Appended
    /// field, zero for non-area lights.
    var areaBitangentAndHalfHeight: SIMD4<Float> = .zero

    /// Whether this is the sky's layer rather than a light.
    var isSky: Bool { positionOrDirectionAndType.w == Self.skyType }
}

/// The rooms a sky ray may end in, for `rt_sky_bake` — mirrors the MSL `RTSkyRooms`.
struct GPURTSkyRooms {
    /// xy = world (x, z) of the grid's origin, z = columns, w = rows.
    var grid: SIMD4<Float> = .zero
    /// x = cell size (m), y = world Y of the storey's floor, z = of its ceiling, w = grid bound (0/1).
    var params: SIMD4<Float> = .zero
    /// x = portal count, y = samples along each side of a portal, z = room lookup offset (m).
    var portals: SIMD4<Float> = .zero
}

/// An opening the sky's rays aim at, for `rt_sky_bake` — mirrors the MSL `RTSkyPortal`.
struct GPURTSkyPortal {
    /// xyz = centre, w = half the width (m).
    var centerAndHalfWidth: SIMD4<Float> = .zero
    /// xyz = unit plane normal, w = half the height (m).
    var normalAndHalfHeight: SIMD4<Float> = .zero
    /// xyz = unit axis the width runs along.
    var widthAxis: SIMD4<Float> = .zero

    init() {}

    init(_ portal: RendererSkyPortal) {
        let normal = simd_normalize(portal.normal.simd)
        let widthAxis = simd_normalize(portal.widthAxis.simd)
        centerAndHalfWidth = SIMD4(portal.center.simd, max(portal.width, 0) / 2)
        normalAndHalfHeight = SIMD4(normal, max(portal.height, 0) / 2)
        self.widthAxis = SIMD4(widthAxis, 0)
    }
}

/// The lower and the upper corner of each ``SurfaceShadowRegions`` box, as the shaders read them.
typealias GPUSurfaceShadowBoxes = (SIMD4<Float>, SIMD4<Float>, SIMD4<Float>, SIMD4<Float>,
                                   SIMD4<Float>, SIMD4<Float>, SIMD4<Float>, SIMD4<Float>)

/// Which atlas texels to trace again for one light, for `surface_shadow_select` — mirrors the MSL
/// `SurfaceShadowSelection`.
struct GPUSurfaceShadowSelection {
    /// xyz = world position or unit direction toward the light, w = type, as in ``GPURTShadowLight``.
    var light: SIMD4<Float>
    /// x = box count, y = margin (m), z = a directional light's penumbra tangent, the radius of any other, or the
    /// sky's reach around a box (m), w = how far a directional light's rays go (m).
    var params: SIMD4<Float> = .zero
    /// The boxes around moved casters.
    var boxes: GPUSurfaceShadowBoxes = (.zero, .zero, .zero, .zero, .zero, .zero, .zero, .zero)
    /// xy = world (x, z) of the room grid's origin, z = columns, w = rows; no columns where no openings changed.
    var grid: SIMD4<Float> = .zero
    /// x = cell size (m), y = world Y of the storey's floor, z = of its ceiling, w = room lookup offset (m).
    var gridParams: SIMD4<Float> = .zero

    init(light: GPURTShadowLight) {
        self.light = light.positionOrDirectionAndType
    }
}

/// Uniforms for the ray-traced shadow trace/denoise kernels — mirrors the MSL `RTShadowUniforms`.
struct GPURTShadowUniforms {
    /// Clip → world, to reconstruct each pixel's world position from device depth.
    var invViewProj: simd_float4x4
    /// xyz = camera world position, w = ray-traced light count.
    var cameraAndCounts: SIMD4<Float>
    /// x = samples per light, y = mask width, z = mask height, w = frame seed.
    var traceOptions: SIMD4<Float>
}

/// Per-face uniforms for the point-light cube shadow pass (`v_point_shadow` / `f_point_shadow`).
struct GPUPointShadowFaceUniforms {
    var viewProjection: simd_float4x4
    var lightPositionAndRange: SIMD4<Float> // xyz = light world position, w = range
}

struct GPUMeshBuffers {
    var vertexBuffer: MTLBuffer
    var indexBuffer: MTLBuffer?
    var vertexCount: Int
    var indexCount: Int
    var memoryByteCount: Int
    var contentVersion: UInt64
    var vertexContentVersion: UInt64
    var topologyContentVersion: UInt64
}

struct MetalShadowFrame {
    /// One light view-projection per active cascade (count ≤ `RendererShadowSettings.maxCascades`).
    var cascadeViewProjections: [Matrix4x4]
    /// Far view-space depth (distance along the camera forward axis) of each cascade — the shader
    /// picks a cascade by comparing a fragment's view depth against these.
    var cascadeSplitDepths: [Float]
    /// World size one shadow-map texel covers in each cascade — for constant-width penumbra across
    /// cascades and resolution-aware normal bias.
    var cascadeTexelWorldSizes: [Float]
    /// Where each cascade's map lies on its world-fixed texel grid and how it is stored; the shader
    /// takes each one's ``DirectionalShadowWindow/wrapOffset``. May be shorter than the matrices when a
    /// cascade could not be fitted; such a cascade is drawn unwrapped.
    var cascadeWindows: [DirectionalShadowWindow] = []
    /// The rectangle of each cascade's clip space that the casters can draw into, xy = minimum,
    /// zw = maximum. The map outside holds no caster, so the shader skips its taps there. Empty means
    /// anywhere (``wholeCascadeRect``).
    var cascadeCasterRects: [SIMD4<Float>] = []
    /// Camera forward (world space), used to compute a fragment's view depth for cascade selection.
    var cameraForward: Vector3
    var isEnabled: Bool
    var lightIndex: Int

    /// All of a cascade's clip space.
    static let wholeCascadeRect = SIMD4<Float>(-1, -1, 1, 1)

    static let disabled = MetalShadowFrame(
        cascadeViewProjections: [.identity()],
        cascadeSplitDepths: [0],
        cascadeTexelWorldSizes: [1],
        cameraForward: Vector3(0, 0, -1),
        isEnabled: false,
        lightIndex: 0
    )
}

extension Matrix4x4 {
    var metalSIMD: simd_float4x4 {
        simdMatrix
    }
}

extension GPUFrameUniforms {
    /// The shader's Poisson disk reaches this many kernel radii (its outermost tap lies 1.22 out).
    private static let shadowDiskReach: Float = 1.25
    /// Texels past the disk that a tap's bilinear footprint and rounding may still read.
    private static let shadowTapFootprint: Float = 2

    /// Widens each cascade's caster rectangle by the disk the shader looks up around a point, with the
    /// kernel it takes from ``shadowParameters``, and keeps it within the map. Cascades past `rects` stay
    /// ``MetalShadowFrame/wholeCascadeRect``.
    mutating func setCascadeCasterReach(_ rects: [SIMD4<Float>]) {
        let slots: [WritableKeyPath<GPUFrameUniforms, SIMD4<Float>>] = [
            \.shadowCascadeCasterReach0, \.shadowCascadeCasterReach1,
            \.shadowCascadeCasterReach2, \.shadowCascadeCasterReach3
        ]
        let whole = MetalShadowFrame.wholeCascadeRect

        for (index, (slot, rect)) in zip(slots, rects).enumerated() {
            let texelRatio = max(shadowCascadeTexelSizes[0], 1e-6) / max(shadowCascadeTexelSizes[index], 1e-6)
            let kernelTexels = max(max(shadowParameters.y, 0) * texelRatio, 1)
            // A clip-space unit is half the map.
            let margin = (kernelTexels * Self.shadowDiskReach + Self.shadowTapFootprint)
                * max(shadowOptions.y, 0.000001) * 2
            self[keyPath: slot] = SIMD4<Float>(
                max(rect.x - margin, whole.x), max(rect.y - margin, whole.y),
                min(rect.z + margin, whole.z), min(rect.w + margin, whole.w))
        }
    }
}

#include <metal_stdlib>
#include "IndirectShare.h"
using namespace metal;

struct RasterPostOut {
    float4 position [[position]];
    float2 uv;
};

// Post-process controls for the raster path. Mirrors Swift `GPURasterPostUniforms`.
struct RasterPostUniforms {
    float4 tintAndSaturation; // rgb = multiplicative tint, w = saturation
    float4 gradeParams;       // x = grade enabled (0/1), y = contrast, z = lift, w = reserved
    float4 aoParams;          // x = enabled (0/1), y = intensity, z = radius pixels, w = depth bias
    float4 bloomParams;       // x = enabled (0/1), y = threshold, z = intensity, w = radius multiplier
    float4 bloomOptions;      // x = soft knee, yzw = reserved
    float4 aoWorldParams;     // x = radius mode (0 pixels / 1 world), y = world radius (m), z = proj P11, w = SSGI occlusion handoff (0/1, composite only)
    float4 aoDepthParams;     // x/y = depth→view-distance terms A/B (viewDist = B / (depth + A)),
                              // z = RGB share encoded in scene alpha, w = OIT already in HDR colour
    float4 aoUpsampleParams;  // x = AO source mode (0 inline / 1 reduced bilinear / 2 reduced depth-aware), y = depth sigma (m),
                              // z = the frame's resolution over the view's at rest, w = reserved; the AO chain's own passes use xzw otherwise (see each)
    float4 aoTechniqueParams; // x = technique (0 SSAO / 1 GTAO), y = GTAO slices, z = GTAO steps/side, w = GTAO temporal dither frame (0 when TAA is off)
    float4 viewTransformParams; // x = view transform deferred here (0/1), y = exposure stops, z = tone-map mode (1 Reinhard / 2 ACES / 3 ACES normalized-white), w = output dither amplitude in sRGB-encoded units (0 = off)
    float4 vignette;          // x = intensity (0 = off), y = radius (corner-normalized), z = softness, w = reserved
};

// Deferred view transform (HDR ordering): exposure + tone mapping applied at the END of the post
// composite when the forward writers emitted scene-referred linear HDR (viewTransformParams.x >= 0.5).
// Mirrors `apply_view_transform` in Shaders.metal exactly (same exposure clamp, same Reinhard /
// Narkowicz-ACES operators), so toggling the deferral moves *where* the transform runs, not *what* it
// computes. In the linear (no tone map) mode the exposed color is clamped to [0,1] here, matching the
// implicit store clamp of the display-referred 8-bit path.
static float3 raster_post_apply_view_transform(float3 linearColor, constant RasterPostUniforms& post) {
    uint toneMappingMode = (uint)round(post.viewTransformParams.z);
    float exposureMultiplier = exp2(clamp(post.viewTransformParams.y, -10.0, 10.0));
    float3 exposedColor = max(linearColor, float3(0.0)) * exposureMultiplier;

    if (toneMappingMode == 1) { // Reinhard
        return exposedColor / (exposedColor + float3(1.0));
    }
    if (toneMappingMode == 2) { // ACES approximation (Narkowicz 2015)
        const float a = 2.51;
        const float b = 0.03;
        const float c = 2.43;
        const float d = 0.59;
        const float e = 0.14;
        return saturate((exposedColor * (a * exposedColor + b)) / (exposedColor * (c * exposedColor + d) + e));
    }
    if (toneMappingMode == 3) { // ACES approximation, normalized to white at the ACES white point
        // Same rational as mode 2, divided by its own value at 11.2 so display white is reached there
        // instead of at ≈7.2. Mode 2's plateau starts inside the useful highlight range, which puts a
        // hard edge across smooth speculars/bloom cores; at 11.2 the curve is nearly flat, so the
        // approach to white is gradual. Mirrors `aces_fitted_approximation_normalized` in
        // Shaders.metal / AtomicSurfaceShader.h — keep the three in sync.
        const float a = 2.51;
        const float b = 0.03;
        const float c = 2.43;
        const float d = 0.59;
        const float e = 0.14;
        const float whitePoint = 11.2;
        const float whiteScale = (whitePoint * (a * whitePoint + b))
                               / (whitePoint * (c * whitePoint + d) + e);
        float3 mapped = (exposedColor * (a * exposedColor + b))
                      / (exposedColor * (c * exposedColor + d) + e);
        return saturate(mapped / whiteScale);
    }
    return min(exposedColor, float3(1.0));
}

// --- Output dithering at the final 8-bit quantisation ---
//
// sRGB transfer pair (IEC 61966-2-1), used only by the output dither below so it can work in the same
// space the hardware quantises in. Local copies: this translation unit is standalone (no ShaderCommon).
static float3 linear_to_srgb_encoded(float3 linearColor) {
    float3 low = linearColor * 12.92;
    float3 high = 1.055 * pow(max(linearColor, float3(1e-8)), float3(1.0 / 2.4)) - 0.055;
    return select(high, low, linearColor <= float3(0.0031308));
}

static float3 srgb_encoded_to_linear(float3 encoded) {
    float3 low = encoded / 12.92;
    float3 high = pow((encoded + 0.055) / 1.055, float3(2.4));
    return select(high, low, encoded <= float3(0.04045));
}

// Interleaved gradient noise (Jorge Jimenez, "Next Generation Post Processing in Call of Duty:
// Advanced Warfare"): a cheap, well-distributed, *static* screen-space pattern. Static is the point —
// stills and no-TAA frames must be deterministic (a frame rendered twice has to be bit-identical), so
// no frame index is folded in here, unlike the GTAO dither above.
static float raster_post_ign(float2 pixel) {
    return fract(52.9829189 * fract(dot(pixel, float2(0.06711056, 0.00583715))));
}

// Applies a ±½-step ordered offset before the store, so an 8-bit quantised gradient breaks into a fine
// interleaved pattern instead of flat plateaus separated by hard 1-LSB edges (the concentric rings in
// a sun glint, the bands across a sky ramp).
//
// IMPORTANT — the offset is applied in **sRGB-encoded space**, not in the linear value this shader
// returns. The render target is `bgra8Unorm_srgb`: the hardware encodes linear → sRGB *after* this
// function and quantises the encoded result, so the quantisation grid is uniform in encoded space and
// wildly non-uniform in linear space (the sRGB slope is 12.92 near black and ~0.08 near white). A
// linear-space offset of one 8-bit step would therefore over-dither shadows by ~12x and under-dither
// highlights — visible noise in the dark, no effect where the banding actually is. So: encode, offset
// by the amplitude the renderer passed (already in encoded units), decode back.
//
// `amplitude <= 0` returns the input untouched — the default, byte-identical path.
static float3 raster_post_apply_output_dither(float3 color, float2 fragCoord, float amplitude) {
    if (amplitude <= 0.0) {
        return color;
    }
    float offset = (raster_post_ign(floor(fragCoord)) - 0.5) * amplitude;
    float3 encoded = linear_to_srgb_encoded(saturate(color)) + float3(offset);
    return srgb_encoded_to_linear(saturate(encoded));
}

vertex RasterPostOut v_raster_post_fullscreen(uint vertexID [[vertex_id]]) {
    float2 positions[3] = {
        float2(-1.0, -1.0),
        float2( 3.0, -1.0),
        float2(-1.0,  3.0)
    };
    float2 uvs[3] = {
        float2(0.0, 1.0),
        float2(2.0, 1.0),
        float2(0.0, -1.0)
    };

    RasterPostOut out;
    out.position = float4(positions[vertexID], 0.0, 1.0);
    out.uv = uvs[vertexID];
    return out;
}

static float raster_post_luminance(float3 color) {
    return dot(color, float3(0.2126, 0.7152, 0.0722));
}

static float3 raster_bloom_extract(float3 color, constant RasterPostUniforms& post) {
    if (post.bloomParams.x <= 0.5 || post.bloomParams.z <= 0.0) {
        return float3(0.0);
    }
    float3 safeColor = max(color, float3(0.0));
    float luminance = raster_post_luminance(safeColor);
    float threshold = max(post.bloomParams.y, 0.0);
    float softKnee = max(post.bloomOptions.x, 0.001);
    float weight = smoothstep(threshold, threshold + softKnee, luminance) * 0.08 * post.bloomParams.z;
    return safeColor * weight;
}

static float3 composite_weighted_oit(float3 opaqueColor,
                                     float2 uv,
                                     texture2d<float> accumulationTexture,
                                     texture2d<float> revealageTexture) {
    if (accumulationTexture.get_width() <= 1 || revealageTexture.get_width() <= 1) {
        return opaqueColor;
    }

    constexpr sampler oitSampler(coord::normalized, address::clamp_to_edge, filter::nearest);
    float4 accumulation = accumulationTexture.sample(oitSampler, uv);
    float revealage = saturate(revealageTexture.sample(oitSampler, uv).r);
    if (accumulation.a <= 0.00001 || revealage >= 0.9999) {
        return opaqueColor;
    }

    float3 transparentColor = accumulation.rgb / max(accumulation.a, 0.00001);
    return opaqueColor * revealage + transparentColor * (1.0 - revealage);
}

// --- GTAO: horizon-slice AO with cosine-weighted visibility integration ---
//
// Ground-truth-based ambient occlusion (Jimenez et al. 2016), depth-only variant: the surface
// normal is reconstructed from depth differences (no G-buffer normal is available in this post
// stage), then `sliceCount` screen-space slices through the view vector each march the depth
// buffer both ways to find the horizon angles, and the visible arc is integrated with cosine
// (projected-solid-angle) weighting against the projected normal. Compared to the paired-sample
// SSAO estimator this darkens by the actual unoccluded arc: grazing surfaces do not self-occlude,
// creases integrate to their true occlusion instead of a saturating contact term, and occlusion
// falls off physically with distance inside the world radius.
//
// Thickness heuristic: while marching outward, a sample BELOW the current horizon decays the
// horizon slightly toward it (`GTAO_THICKNESS_DECAY`) instead of keeping the maximum forever —
// distant thin silhouettes (wires, leaves) then stop occluding what is far behind them, the
// standard thin-occluder approximation.
//
// Reuses the world-radius plumbing: `aoWorldParams.y` (radius, metres), `aoWorldParams.z` (P11),
// `aoDepthParams` (view-distance terms), `aoParams.y` (intensity). Slice rotation and step jitter
// dither with an interleaved-gradient-noise pair evaluated on this pass's own fragment grid,
// advanced per frame while TAA runs — see the noise block in `raster_gtao_factor` for why the
// grid choice and the temporal offset matter (grazing-angle banding fix).

#define GTAO_THICKNESS_DECAY 0.1
// Upper bound on the projected radius as a fraction of the render-target height (never below
// 64 texels, the historical fixed clamp).
#define GTAO_MAX_RADIUS_FRACTION 0.2
// Closest horizon sample, in texels (see the step distribution in `raster_gtao_factor`).
#define GTAO_MIN_STEP_TEXELS 1.5

// The frame's resolution over that of the same view at rest. What the AO chain measures in texels is meant for the
// view at rest: in a frame drawn smaller while it moves the same counts would reach further over the surfaces, and
// the occlusion would lighten and darken with every change of the resolution. The chain's passes carry it in
// `aoUpsampleParams.x`, which is 0 where the composite estimates inline.
static float raster_ao_resting_share(constant RasterPostUniforms& post) {
    return post.aoUpsampleParams.x > 0.0 ? min(post.aoUpsampleParams.x, 1.0) : 1.0;
}

// Where an AO texel at `uv` reads the depth, whose texture has `dims` texels. At rest its centre lies on the corner of
// four of them and the fetch takes the next one, half a texel on. Where the grids do not line up the fetch has no such
// lean, and the occlusion would step aside by it.
static float2 raster_ao_depth_uv(float2 uv, float2 dims, float restingShare) {
    return restingShare > 0.0 && restingShare < 1.0 ? uv + 0.5 * restingShare / dims : uv;
}

// Reconstructs the view-space position (right-handed, camera looking down -Z) of a depth sample.
// `viewZ = B / (depth + A)` is the positive view distance; xy invert the projection's scales
// (P00 = P11 / aspect).
static float3 gtao_view_position(float2 uv, float depth, float2 dims,
                                 constant RasterPostUniforms& post) {
    float viewZ = post.aoDepthParams.y / (depth + post.aoDepthParams.x);
    float p11 = post.aoWorldParams.z;
    float p00 = p11 * (dims.y / dims.x);
    float2 ndc = float2(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0); // y-down uv -> NDC (y up)
    return float3(ndc.x * viewZ / p00, ndc.y * viewZ / p11, -viewZ);
}

static float raster_gtao_factor(float2 uv,
                                float2 fragCoord,
                                float centerDepth,
                                depth2d<float> sceneDepth,
                                constant RasterPostUniforms& post) {
    constexpr sampler depthSampler(coord::normalized, address::clamp_to_edge, filter::nearest);
    float2 dims = float2(sceneDepth.get_width(), sceneDepth.get_height());
    float2 texel = 1.0 / dims;
    float2 minUV = texel * 0.5;
    float2 maxUV = float2(1.0) - minUV;

    // Depth-lattice snap (grazing-angle banding fix): every (position, depth) pair the estimator
    // builds must come from the same depth texel. The reduced pass evaluates at half-resolution
    // fragment centers, which land exactly ON full-resolution texel boundaries — the nearest
    // fetch resolves to a texel whose center is half a texel away from the assumed coordinate, so
    // the reconstructed point sits off the true surface by the depth gradient across that half
    // texel. A flat wall at grazing view turns into a per-column zigzag whose sign follows FP
    // rounding, and the horizon max() below amplifies it into coherent static bands (the SSAO
    // estimator's paired-sample mean cancels the same zigzag, which is why `.ssao` looks clean).
    // Snapping the coordinate to the fetched texel's center puts every reconstructed point exactly
    // on the sampled surface, whichever side of the boundary the fetch resolved to.
    uv = (floor(uv * dims) + 0.5) * texel;
    centerDepth = sceneDepth.sample(depthSampler, uv);
    if (centerDepth >= 0.9999 || centerDepth <= 0.0) {
        return 1.0;
    }

    float3 P = gtao_view_position(uv, centerDepth, dims, post);
    if (!isfinite(P.z) || P.z >= 0.0) {
        return 1.0;
    }
    float3 V = -normalize(P); // toward the camera

    // Normal from depth differences, picking the flatter side of each axis so silhouette edges
    // do not smear the reconstruction across depth discontinuities. The snapped center makes the
    // ±1-texel neighbours land on exact texel centers, so their pairs are consistent too.
    float3 Pxp = gtao_view_position(clamp(uv + float2(texel.x, 0.0), minUV, maxUV),
                                    sceneDepth.sample(depthSampler, clamp(uv + float2(texel.x, 0.0), minUV, maxUV)), dims, post);
    float3 Pxn = gtao_view_position(clamp(uv - float2(texel.x, 0.0), minUV, maxUV),
                                    sceneDepth.sample(depthSampler, clamp(uv - float2(texel.x, 0.0), minUV, maxUV)), dims, post);
    float3 Pyp = gtao_view_position(clamp(uv + float2(0.0, texel.y), minUV, maxUV),
                                    sceneDepth.sample(depthSampler, clamp(uv + float2(0.0, texel.y), minUV, maxUV)), dims, post);
    float3 Pyn = gtao_view_position(clamp(uv - float2(0.0, texel.y), minUV, maxUV),
                                    sceneDepth.sample(depthSampler, clamp(uv - float2(0.0, texel.y), minUV, maxUV)), dims, post);
    float3 dPdx = (fabs(Pxp.z - P.z) < fabs(P.z - Pxn.z)) ? (Pxp - P) : (P - Pxn);
    float3 dPdy = (fabs(Pyp.z - P.z) < fabs(P.z - Pyn.z)) ? (Pyp - P) : (P - Pyn);
    float3 n = cross(dPdy, dPdx);
    float nLength = length(n);
    if (nLength < 1e-8) {
        return 1.0;
    }
    n /= nLength;
    if (dot(n, V) < 0.0) {
        n = -n;
    }

    // Projected sampling radius. The upper clamp bounds the march footprint; it is relative to the
    // target height so the world radius stays honest across resolutions. It used to be a fixed 64
    // texels — at 1200 rows a 0.5 m radius already projects to ~240 px three metres from the
    // camera, so near geometry got a 64-px screen-space band instead of its world radius: the AO
    // under a sphere on a plinth ended on a clean arc exactly 64 px from the silhouette, and the
    // world-radius setting had no visible effect there.
    float worldRadius = max(post.aoWorldParams.y, 0.01);
    float viewDistance = -P.z;
    float projScale = 0.5 * post.aoWorldParams.z * dims.y;
    float restingShare = raster_ao_resting_share(post);
    float maxRadiusPixels = max(64.0 * restingShare, GTAO_MAX_RADIUS_FRACTION * dims.y);
    float radiusPixels = clamp(worldRadius * projScale / viewDistance, 1.0, maxRadiusPixels);
    // The same radius in the view at rest, which the thresholds below are in.
    float restingRadius = radiusPixels / restingShare;

    // Per-pixel rotation + step jitter: a decorrelated interleaved-gradient-noise pair over this
    // pass's own fragment grid. The coordinate must be the render-target pixel index — derived
    // from the full-resolution depth dims (the pre-fix behavior), the reduced pass evaluated IGN
    // on a stride-2 lattice where its per-pixel increment folds from ~0.556 to ~0.111, a slow
    // horizontal sawtooth (~9-texel period) instead of the intended high-frequency dither.
    // `aoTechniqueParams.w` carries the TAA frame index (0 otherwise): both jitters advance along
    // an R2 low-discrepancy sequence so the dither realization changes every frame instead of
    // gliding over surfaces as a static screen-space pattern during camera motion. With w = 0 the
    // offsets are exact no-ops (fract of an in-range value), so TAA-off output stays deterministic.
    float2 pixel = floor(fragCoord);
    float temporalFrame = post.aoTechniqueParams.w;
    float noise = fract(fract(52.9829189 * fract(dot(pixel, float2(0.06711056, 0.00583715))))
                        + temporalFrame * 0.7548776662);
    float stepJitter = fract(fract(52.9829189 * fract(dot(pixel + 71.31, float2(0.00583715, 0.06711056))))
                             + temporalFrame * 0.5698402910);

    uint sliceCount = max(1u, uint(post.aoTechniqueParams.y));
    uint stepsPerSide = max(1u, uint(post.aoTechniqueParams.z));

    float occlusionSum = 0.0;
    float emptySum = 0.0;
    for (uint s = 0; s < sliceCount; ++s) {
        float phi = M_PI_F * (float(s) + noise) / float(sliceCount);
        float2 dir2 = float2(cos(phi), sin(phi));         // screen space, y-down pixels
        float3 dirV = float3(dir2.x, -dir2.y, 0.0);       // view space (y up)

        // Slice basis: planeN spans the slice plane's normal; tangent is the in-plane direction
        // orthogonal to V on the positive-dir side.
        float3 planeN = normalize(cross(dirV, V));
        float3 tangent = cross(V, planeN);

        // Projected normal and its signed angle from V (positive toward `tangent`).
        float3 nProj = n - planeN * dot(n, planeN);
        float nProjLen = length(nProj);
        if (nProjLen < 1e-6) {
            continue;
        }
        float cosGamma = clamp(dot(nProj, V) / nProjLen, -1.0, 1.0);
        float gamma = sign(dot(nProj, tangent)) * acos(cosGamma);

        // Horizon march, both sides of the pixel.
        float2 horizonCos = float2(-1.0, -1.0);
        for (uint side = 0; side < 2; ++side) {
            float sideSign = (side == 0) ? -1.0 : 1.0;
            for (uint j = 0; j < stepsPerSide; ++j) {
                // Stratified: the jitter walks the *whole* of each step's interval, so across the
                // temporal sequence every distance along the slice gets sampled. The earlier
                // `0.5 + 0.5 * jitter` covered only the outer half of each interval; the uncovered
                // inner halves were rings at fixed fractions of the radius in which an occluder's
                // silhouette was never hit — concentric light bands in the AO under a large occluder.
                float t = (float(j) + stepJitter) / float(stepsPerSide);
                // Step distribution: uniform while the projected radius is a few texels (every
                // step is already fine-grained), blending to quadratic (XeGTAO's sample-distribution
                // power 2) as the radius grows toward the clamp above — with a 240-px radius and
                // four steps, uniform steps would put the first sample 30+ texels out and miss the
                // contact region entirely. Dense near the pixel, sparse toward the radius; the last
                // interval still reaches the radius. Never closer than 1.5 texels: the snapped
                // neighbour texel's reconstruction sits a depth-quantum off the surface, and at a
                // sub-texel distance that reads as a horizon (grazing planes self-occluded by a few
                // percent).
                float distributionBlend = saturate((restingRadius - 16.0) / 48.0);
                t = max(mix(t, t * t, distributionBlend), GTAO_MIN_STEP_TEXELS / radiusPixels);
                float2 sampleUV = clamp(uv + sideSign * dir2 * (t * radiusPixels) * texel, minUV, maxUV);
                // Same depth-lattice snap as the center: the reconstructed occluder must sit on
                // the surface of the texel the fetch actually resolved to.
                sampleUV = (floor(sampleUV * dims) + 0.5) * texel;
                float sampleDepth = sceneDepth.sample(depthSampler, sampleUV);
                if (sampleDepth >= 0.9999) {
                    continue; // background: no occluder
                }
                float3 S = gtao_view_position(sampleUV, sampleDepth, dims, post);
                float3 delta = S - P;
                float dist = length(delta);
                if (dist < 1e-5) {
                    continue;
                }
                float cosH = dot(delta, V) / dist;
                // Range falloff: full contribution inside 0.75·radius, fading to nothing at the
                // radius (mixing toward -1 makes an out-of-range sample a no-op under the max()
                // below). A plateau — not a linear-from-zero ramp — so nearby occluders keep
                // their full horizon while the radius stays a hard physical bound.
                float falloff = saturate((worldRadius - dist) / (0.25 * worldRadius));
                cosH = mix(-1.0, cosH, falloff);
                if (cosH > horizonCos[side]) {
                    horizonCos[side] = cosH;
                } else {
                    // Thickness heuristic: decay the horizon toward lower *in-range* samples so
                    // thin occluders do not shadow everything behind them forever. Scaled by the
                    // sample's falloff — an out-of-range sample (forced to -1 above) must not
                    // erode a valid horizon.
                    horizonCos[side] = mix(horizonCos[side], cosH, GTAO_THICKNESS_DECAY * falloff);
                }
            }
        }

        // Horizon angles about V: side 0 marches toward -tangent (negative angles), side 1
        // toward +tangent. Clamp both to the hemisphere around the projected normal.
        float h1 = -acos(clamp(horizonCos[0], -1.0, 1.0));
        float h2 = acos(clamp(horizonCos[1], -1.0, 1.0));
        h1 = gamma + max(h1 - gamma, -M_PI_2_F);
        h2 = gamma + min(h2 - gamma, M_PI_2_F);

        // Cosine-weighted visible-arc integral (Jimenez et al. 2016, eq. for inner integral).
        float a = 0.25 * (-cos(2.0 * h1 - gamma) + cos(gamma) + 2.0 * h1 * sin(gamma))
                + 0.25 * (-cos(2.0 * h2 - gamma) + cos(gamma) + 2.0 * h2 * sin(gamma));
        occlusionSum += nProjLen * a;
        // The same slice's unoccluded (empty-horizon) arc: h = gamma ± π/2 collapses the integral
        // to cos γ + γ·sin γ.
        emptySum += nProjLen * (cos(gamma) + gamma * sin(gamma));
    }

    // Ratio normalization instead of dividing by the slice count: the finite slice grid is an
    // unbiased but high-variance quadrature of the hemisphere integral — its per-pixel average
    // swings above and below 1, and the final saturate() clips only the >1 tail, which biased
    // grazing surfaces (largest per-slice spread) up to ~12% dark with 2 slices — the "AO smear on
    // slanted floors" artifact. Dividing by the *same grid's* unoccluded quadrature makes every
    // unoccluded surface evaluate to exactly 1 for any slice rotation/jitter realization
    // (numerator == denominator term by term), removing the clipping bias where it lived; occluded
    // pixels get a consistent self-normalized estimate. Verified against a converged CPU reference
    // in ScreenSpaceEstimatorCorrectnessTests.
    float visibility = saturate(occlusionSum / max(emptySum, 0.0001));
    // Below a few texels of projected radius the horizon march carries no signal — every jittered
    // sample snaps into the same one or two texels — and its residual is a systematic dark bias on
    // distant grazing surfaces. Fade to unoccluded across that information floor (the standard
    // far-field AO fade; XeGTAO/HBAO+ do the same for the same reason).
    float texelFade = saturate((restingRadius - 1.5) / 4.0);
    visibility = mix(1.0, visibility, texelFade);
    return saturate(1.0 - (1.0 - visibility) * clamp(post.aoParams.y, 0.0, 2.0));
}

// `fragCoord` is the invoking fragment's render-target position (`[[position]].xy`) — the GTAO
// dither grid. The SSAO estimators keep deriving their noise from `uv` times the depth dims
// (byte-identity for every pre-item-25 output).
static float raster_ssao_factor(float2 uv,
                                float2 fragCoord,
                                depth2d<float> sceneDepth,
                                constant RasterPostUniforms& post) {
    if (post.aoParams.x <= 0.5 || sceneDepth.get_width() <= 1 || sceneDepth.get_height() <= 1) {
        return 1.0;
    }

    constexpr sampler depthSampler(coord::normalized, address::clamp_to_edge, filter::nearest);
    float centerDepth = sceneDepth.sample(depthSampler, uv);
    if (centerDepth >= 0.9999 || centerDepth <= 0.0) {
        return 1.0;
    }

    // GTAO: the technique selector routes to the horizon-slice estimator; `.zero`
    // technique params (every pre-item-25 caller) keep the historical estimators byte-identical.
    if (post.aoTechniqueParams.x > 0.5) {
        return raster_gtao_factor(uv, fragCoord, centerDepth, sceneDepth, post);
    }

    // World-radius mode routes to the horizon-slice kernel regardless of technique: the paired-
    // sample world heuristic it replaced failed the correctness harness's view-distance invariance
    // (mean |Δ| 0.18 for the same corner at 2× distance — AO strength visibly swam with camera
    // distance), while the horizon kernel passes it. The legacy paired-sample estimator remains
    // only for pixel-radius mode, whose byte-identity is contractual (pre-item-25 outputs).
    if (post.aoWorldParams.x > 0.5) {
        return raster_gtao_factor(uv, fragCoord, centerDepth, sceneDepth, post);
    }

    float2 texelSize = 1.0 / float2(sceneDepth.get_width(), sceneDepth.get_height());
    float2 minUV = texelSize * 0.5;
    float2 maxUV = float2(1.0) - minUV;
    float radiusPixels = clamp(post.aoParams.z, 1.0, 24.0);
    float bias = max(post.aoParams.w, 0.0);

    float2 offsets[8] = {
        float2( 1.0,  0.0),
        float2(-1.0,  0.0),
        float2( 0.0,  1.0),
        float2( 0.0, -1.0),
        float2( 0.7071,  0.7071),
        float2(-0.7071,  0.7071),
        float2( 0.7071, -0.7071),
        float2(-0.7071, -0.7071)
    };

    float occlusion = 0.0;
    for (uint i = 0; i < 8; ++i) {
        float2 sampleUV = clamp(uv + offsets[i] * radiusPixels * texelSize, minUV, maxUV);
        float sampleDepth = sceneDepth.sample(depthSampler, sampleUV);
        float delta = centerDepth - sampleDepth;
        float nearRange = 1.0 - smoothstep(0.02, 0.12, abs(delta));
        occlusion += smoothstep(bias, bias + 0.015, delta) * nearRange;
    }

    float averageOcclusion = occlusion * 0.125;
    return saturate(1.0 - averageOcclusion * clamp(post.aoParams.y, 0.0, 2.0));
}

// The dedicated AO chain runs as compute, one thread per AO texel, all three stages in one encoder.
// A thread reads the texel centre a fullscreen triangle would interpolate: `uv` is the centre over
// the target size and the dither position is the centre in texels.
static float2 raster_ao_texel_centre(uint2 gid) {
    return float2(gid) + 0.5;
}

// Reduced-resolution SSAO: evaluates `raster_ssao_factor` (the same estimator the inline post
// path uses) at `RendererAmbientOcclusionSettings.resolutionScale × native`, sampling the
// full-resolution resolved depth. The result is a single-channel occlusion factor (1 = unoccluded)
// reconstructed to full resolution by `raster_ssao_upsample` in the composite. AO is low-frequency,
// so a quarter of the invocations is nearly lossless while the paired-sample world estimator —
// otherwise resolution-bound at Retina sizes — costs about a quarter as much.
kernel void k_raster_ao_reduced(depth2d<float> sceneDepth [[texture(0)]],
                                texture2d<float, access::write> target [[texture(1)]],
                                constant RasterPostUniforms& post [[buffer(0)]],
                                uint2 gid [[thread_position_in_grid]]) {
    uint2 size = uint2(target.get_width(), target.get_height());
    if (any(gid >= size)) {
        return;
    }
    float2 centre = raster_ao_texel_centre(gid);
    float2 uv = raster_ao_depth_uv(centre / float2(size), float2(sceneDepth.get_width(), sceneDepth.get_height()),
                                   raster_ao_resting_share(post));
    float factor = raster_ssao_factor(uv, centre, sceneDepth, post);
    target.write(float4(factor, 0.0, 0.0, 1.0), gid);
}

// Temporal accumulation over the AO factor texture (TAA frames only): the animated estimator
// dither gives every frame a different realization of a high-variance estimate, and the color-space
// TAA clamp downstream rejects exactly those swings on high-contrast grazing regions — visible as
// AO shimmer/boiling under camera motion. Accumulating the *scalar AO signal* itself (before it
// multiplies lighting) converges the dither where color TAA cannot: reproject through the velocity
// target (same convention as the SSGI/TAA resolves: pixel deltas current→previous, added), clamp
// the history into the current 3×3 min-max box (bounds disocclusion ghosting to the local range —
// AO is low-frequency, so it re-converges within ~1/(1−feedback) frames), then blend with
// `aoUpsampleParams.w` feedback (0 on the first frame after a resize: history invalid → pass
// through). Runs between the estimate and the spatial denoise, so the blur sees a stable signal.
//
// The thread writes the result twice: into the pass's next history slot and into the frame's own
// target, which the denoise and the composite read.
//
// The box and the denoise's kernel read neighbours every thread shares with the ones beside it, so a
// threadgroup fetches its tile with a margin once (`raster_ao_fill_tile`) instead of each thread fetching
// its own 9 or 25 texels: the host dispatches whole 8x8 groups, and a thread past the target only fetches.
#define RASTER_AO_TILE 8
#define RASTER_AO_THREADS (RASTER_AO_TILE * RASTER_AO_TILE)
#define RASTER_AO_BOX_SIDE (RASTER_AO_TILE + 2)
#define RASTER_AO_MAX_RADIUS 3
#define RASTER_AO_KERNEL_SIDE (RASTER_AO_TILE + 2 * RASTER_AO_MAX_RADIUS)

// The texel a fetch at `coordinate` lands on, clamped to the target's edge.
static uint2 raster_ao_clamped_texel(int2 coordinate, uint2 size) {
    return uint2(clamp(coordinate, int2(0), int2(size) - 1));
}

kernel void k_raster_ao_temporal(texture2d<float> currentAO [[texture(0)]],
                                 texture2d<float> historyAO [[texture(1)]],
                                 texture2d<float> motionTexture [[texture(2)]],
                                 texture2d<float, access::write> nextHistory [[texture(3)]],
                                 texture2d<float, access::write> target [[texture(4)]],
                                 constant RasterPostUniforms& post [[buffer(0)]],
                                 threadgroup float* tile [[threadgroup(0)]],
                                 uint2 gid [[thread_position_in_grid]],
                                 uint2 lid [[thread_position_in_threadgroup]],
                                 uint threadIndex [[thread_index_in_threadgroup]]) {
    constexpr sampler pointSampler(coord::normalized, address::clamp_to_edge, filter::nearest);
    constexpr sampler linearSampler(coord::normalized, address::clamp_to_edge, filter::linear);

    uint2 size = uint2(target.get_width(), target.get_height());
    float feedback = clamp(post.aoUpsampleParams.w, 0.0, 0.98);
    int2 tileOrigin = int2(gid) - int2(lid) - 1;
    for (uint i = threadIndex; i < RASTER_AO_BOX_SIDE * RASTER_AO_BOX_SIDE; i += RASTER_AO_THREADS) {
        int2 cell = int2(i % RASTER_AO_BOX_SIDE, i / RASTER_AO_BOX_SIDE);
        tile[i] = currentAO.read(raster_ao_clamped_texel(tileOrigin + cell, size)).r;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (any(gid >= size)) {
        return;
    }

    uint centre = (lid.y + 1) * RASTER_AO_BOX_SIDE + lid.x + 1;
    float current = tile[centre];
    float accumulated = current;
    float2 uv = raster_ao_texel_centre(gid) / float2(size);
    float2 motion = motionTexture.sample(pointSampler, uv).xy;
    float2 historyUV = uv + motion / float2(motionTexture.get_width(), motionTexture.get_height());
    if (feedback > 0.0 && all(historyUV >= float2(0.0)) && all(historyUV <= float2(1.0))) {
        float minBox = current;
        float maxBox = current;
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dx = -1; dx <= 1; ++dx) {
                float neighbor = tile[int(centre) + dy * RASTER_AO_BOX_SIDE + dx];
                minBox = min(minBox, neighbor);
                maxBox = max(maxBox, neighbor);
            }
        }
        float history = clamp(historyAO.sample(linearSampler, historyUV).r, minBox, maxBox);
        accumulated = mix(current, history, feedback);
    }

    float4 result = float4(accumulated, 0.0, 0.0, 1.0);
    nextHistory.write(result, gid);
    target.write(result, gid);
}

// Depth-aware bilateral blur over the AO factor texture, run between the AO estimate and the
// composite when `RendererAmbientOcclusionSettings.denoiseStrength > 0`. The estimators dither by
// design (IGN rotation/step jitter), and dithered AO is meant to be paired with exactly this
// filter — raw noise at high intensity is otherwise visible even under TAA, whose neighborhood
// clamp keeps rejecting a high-variance history. Uniforms contract (this pass's own uniforms
// instance — the composite never sees it): aoUpsampleParams.y = bilateral depth sigma in view
// metres, aoUpsampleParams.z = kernel radius in AO-target texels (1..3), x = the AO texels' share of those of the
// view at rest and w = the frame's (see `raster_ao_resting_share`); aoDepthParams linearizes
// sampled depth exactly like the composite's upsample, so edge behavior matches. Each tap weighs a
// spatial gaussian against the view-depth difference to the center — occlusion smears across flat
// surfaces (where the noise lives) but not across silhouettes.
//
// A tap is the factor (x) and the depth metric (y) of one texel, from the threadgroup's shared tile.
kernel void k_raster_ao_denoise(texture2d<float> aoTexture [[texture(0)]],
                                depth2d<float> sceneDepth [[texture(1)]],
                                texture2d<float, access::write> target [[texture(2)]],
                                constant RasterPostUniforms& post [[buffer(0)]],
                                threadgroup float2* tile [[threadgroup(0)]],
                                uint2 gid [[thread_position_in_grid]],
                                uint2 lid [[thread_position_in_threadgroup]],
                                uint threadIndex [[thread_index_in_threadgroup]]) {
    constexpr sampler pointSampler(coord::normalized, address::clamp_to_edge, filter::nearest);

    uint2 size = uint2(target.get_width(), target.get_height());
    float depthA = post.aoDepthParams.x;
    float depthB = post.aoDepthParams.y;
    bool linearDepth = depthB != 0.0;
    int radius = clamp(int(post.aoUpsampleParams.z), 1, RASTER_AO_MAX_RADIUS);
    int side = RASTER_AO_TILE + 2 * radius;
    int2 tileOrigin = int2(gid) - int2(lid) - radius;
    float2 depthSize = float2(sceneDepth.get_width(), sceneDepth.get_height());
    for (int i = int(threadIndex); i < side * side; i += RASTER_AO_THREADS) {
        uint2 texel = raster_ao_clamped_texel(tileOrigin + int2(i % side, i / side), size);
        float depth = sceneDepth.sample(pointSampler, raster_ao_depth_uv(raster_ao_texel_centre(texel) / float2(size),
                                                                         depthSize, post.aoUpsampleParams.w));
        tile[i] = float2(aoTexture.read(texel).r, linearDepth ? depthB / (depth + depthA) : depth);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (any(gid >= size)) {
        return;
    }

    int centre = (int(lid.y) + radius) * side + int(lid.x) + radius;
    float centerMetric = tile[centre].y;
    float inverseSigmaDepth = 1.0 / max(post.aoUpsampleParams.y, 1e-4);
    // Spatial gaussian scaled to the kernel so the outermost ring still contributes (~0.32 weight).
    float sigmaSpatial = max(float(radius) * 0.66 * raster_ao_resting_share(post), 1e-3);
    float invTwoSigmaSq = 1.0 / (2.0 * sigmaSpatial * sigmaSpatial);

    float aoAccum = 0.0;
    float weightSum = 0.0;
    for (int oy = -radius; oy <= radius; ++oy) {
        for (int ox = -radius; ox <= radius; ++ox) {
            float2 tap = tile[centre + oy * side + ox];
            float weight = exp(-float(ox * ox + oy * oy) * invTwoSigmaSq
                               - fabs(tap.y - centerMetric) * inverseSigmaDepth);
            aoAccum += tap.x * weight;
            weightSum += weight;
        }
    }
    float factor = weightSum > 1e-4 ? aoAccum / weightSum : tile[centre].x;
    target.write(float4(factor, 0.0, 0.0, 1.0), gid);
}

// Reconstructs the full-resolution AO factor from the reduced-resolution pass (aoUpsampleParams.x:
// 1 = bilinear, 2 = depth-aware bilateral). The bilateral weights the four nearest reduced texels by
// how well their representative depth — the full-resolution depth at the reduced texel center, the
// same depth the reduced pass estimated against — matches this pixel's depth, in view metres when
// the projection depth terms are present, so contact darkening stays crisp against silhouette edges
// instead of haloing across depth discontinuities.
static float raster_ssao_upsample(float2 uv,
                                  texture2d<float> aoTexture,
                                  depth2d<float> sceneDepth,
                                  constant RasterPostUniforms& post) {
    constexpr sampler linearSampler(coord::normalized, address::clamp_to_edge, filter::linear);
    if (post.aoUpsampleParams.x < 1.5) {
        return aoTexture.sample(linearSampler, uv).r;
    }

    constexpr sampler pointSampler(coord::normalized, address::clamp_to_edge, filter::nearest);
    float2 dims = float2(aoTexture.get_width(), aoTexture.get_height());
    float2 texel = 1.0 / dims;
    float depthA = post.aoDepthParams.x;
    float depthB = post.aoDepthParams.y;
    bool linear = depthB != 0.0;
    float centerDepth = sceneDepth.sample(pointSampler, uv);
    float centerMetric = linear ? depthB / (centerDepth + depthA) : centerDepth;
    float sigma = max(post.aoUpsampleParams.y, 1e-4);

    // Gather the 2x2 reduced-texel neighbourhood straddling the sample point.
    float2 baseTexel = floor(uv * dims - 0.5);
    // At rest a pixel sits between its four texels the same way everywhere, and they count alike. In a frame drawn
    // smaller the two grids drift past each other: a texel counts by how near it is, or their beat shows.
    float2 nearness = uv * dims - 0.5 - baseTexel;
    float restingShare = post.aoUpsampleParams.z;
    float2 depthSize = float2(sceneDepth.get_width(), sceneDepth.get_height());
    float aoAccum = 0.0;
    float weightSum = 0.0;
    for (int oy = 0; oy <= 1; ++oy) {
        for (int ox = 0; ox <= 1; ++ox) {
            float2 tapUV = (baseTexel + float2(float(ox), float(oy)) + 0.5) * texel;
            float tapDepth = sceneDepth.sample(pointSampler, raster_ao_depth_uv(tapUV, depthSize, restingShare));
            float tapMetric = linear ? depthB / (tapDepth + depthA) : tapDepth;
            float weight = exp(-abs(tapMetric - centerMetric) / sigma);
            if (restingShare > 0.0 && restingShare < 1.0) {
                weight *= (ox == 1 ? nearness.x : 1.0 - nearness.x) * (oy == 1 ? nearness.y : 1.0 - nearness.y);
            }
            aoAccum += aoTexture.sample(pointSampler, tapUV).r * weight;
            weightSum += weight;
        }
    }
    if (weightSum < 1e-4) {
        return aoTexture.sample(linearSampler, uv).r;
    }
    return aoAccum / weightSum;
}

// Contrast as an S-curve through black, mid-gray and white, evaluated on sRGB-encoded channels. Each half
// is a power curve that starts at its end of the range, and the halves meet at encoded 0.5 with slope
// `contrast`. Shadows and highlights therefore compress towards the ends without reaching them. A straight
// line through mid-gray would cut everything below a threshold to zero, one channel at a time, which loses
// the detail in dark areas and shifts their hue.
static float3 raster_post_apply_contrast(float3 color, float contrast) {
    float3 encoded = linear_to_srgb_encoded(saturate(color));
    bool3 isBright = encoded > float3(0.5);
    float3 distanceToEnd = select(encoded, 1.0 - encoded, isBright);
    // The floor keeps the power defined at contrast 0, which turns every color into mid-gray.
    float3 curve = 0.5 * pow(max(2.0 * distanceToEnd, float3(1e-6)), float3(contrast));
    return srgb_encoded_to_linear(select(curve, 1.0 - curve, isBright));
}

// Final-image color grade applied after the bloom composite and tone mapping. Order: tint multiply,
// contrast about mid-gray, saturation, then lift; result clamped to [0,1]. Identity params
// (tint 1, contrast 1, saturation 1, lift 0) leave the input unchanged.
static float3 apply_color_grade(float3 color, constant RasterPostUniforms& post) {
    float3 graded = color * post.tintAndSaturation.rgb;
    float contrast = post.gradeParams.y;
    // Neutral contrast skips the round trip through the encoding and its rounding.
    if (contrast != 1.0) {
        graded = raster_post_apply_contrast(graded, contrast);
    }
    float luma = raster_post_luminance(graded);
    graded = mix(float3(luma), graded, post.tintAndSaturation.w);
    graded += float3(post.gradeParams.z);
    return saturate(graded);
}

// Post-composite vignette (shared raster + PT still). Darkens the frame toward the
// corners with a smooth radial falloff. `vignette.x` = intensity in [0,1] (0 = off, a hard no-op so
// the appended-slot default stays byte-identical), `vignette.y` = radius (corner-normalized distance
// where the darkening completes; ~1 reaches the corners), `vignette.z` = softness (smoothstep width
// inward from the radius). The distance is normalized so every corner reads ~1 regardless of aspect,
// keeping the falloff symmetric on non-square outputs. Applied after color grade so it darkens the
// final image edges whether or not grading is enabled.
static float3 raster_apply_vignette(float3 color, float2 uv, constant RasterPostUniforms& post) {
    float intensity = post.vignette.x;
    if (intensity <= 0.0) {
        return color;
    }
    float radius = max(post.vignette.y, 1e-3);
    float softness = max(post.vignette.z, 1e-3);
    // Corner-normalized radial distance: 0 at the center, ~1 at each corner (0.5*sqrt(2) reciprocal).
    float dist = length(uv - float2(0.5)) * 1.4142135;
    // 1 in the center, ramping to 0 past the radius (edge0 > edge1 flips the smoothstep direction).
    float falloff = smoothstep(radius, radius - softness, dist);
    float factor = mix(1.0, falloff, clamp(intensity, 0.0, 1.0));
    return color * factor;
}

fragment float4 f_raster_bloom_composite(RasterPostOut in [[stage_in]],
                                         texture2d<float> sceneColor [[texture(0)]],
                                         texture2d<float> oitAccumulation [[texture(1)]],
                                         texture2d<float> oitRevealage [[texture(2)]],
                                         depth2d<float> sceneDepth [[texture(3)]],
                                         texture2d<float> bloomTexture [[texture(4)]],
                                         texture2d<float> aoTexture [[texture(5)]],
                                         texture2d<float> ssgiTexture [[texture(6)]],
                                         constant RasterPostUniforms& post [[buffer(0)]]) {
    constexpr sampler colorSampler(coord::normalized, address::clamp_to_edge, filter::linear);
    float2 texelSize = 1.0 / float2(sceneColor.get_width(), sceneColor.get_height());
    float4 sceneSample = sceneColor.sample(colorSampler, in.uv);
    float3 centerColor = max(sceneSample.rgb, float3(0.0));
    bool composed = post.aoDepthParams.w > 0.5;
    float3 foreground = float3(0.0);
    if (oitAccumulation.get_width() > 1) {
        // Separate the transmitted/emissive foreground even when HDR already combined it
        // before TAA. Only the remaining opaque radiance carries the forward AO shares.
        constexpr sampler oitSampler(coord::normalized, address::clamp_to_edge, filter::nearest);
        float4 accum = oitAccumulation.sample(oitSampler, in.uv);
        float reveal = saturate(oitRevealage.sample(oitSampler, in.uv).r);
        if (accum.a > 0.00001 && reveal < 0.9999) {
            foreground = (accum.rgb / accum.a) * (1.0 - reveal);
            if (!composed) {
                centerColor = max(centerColor * reveal + foreground, float3(0.0));
            }
        }
    }
    // aoUpsampleParams.x > 0 selects the reduced-resolution AO pass (bilinear/bilateral upsample);
    // otherwise the estimator runs inline here at full resolution (the historical path).
    float ao = post.aoUpsampleParams.x > 0.5
        ? raster_ssao_upsample(in.uv, aoTexture, sceneDepth, post)
        : raster_ssao_factor(in.uv, in.position.xy, sceneDepth, post);
    // SSGI occlusion handoff (aoWorldParams.w): where the screen-space GI gather hit geometry
    // (confidence in .a), the forward pass already replaced that share of the ambient/IBL irradiance
    // with the measured bounce, so the occlusion is counted there. AO darkens only the share SSGI
    // missed: ao' = 1 - (1 - ao)(1 - confidence). Off (0) on every SSGI-off frame — byte-identical.
    if (post.aoWorldParams.w > 0.5) {
        float ssgiConfidence = saturate(ssgiTexture.sample(colorSampler, in.uv).a);
        ao = mix(ao, 1.0, ssgiConfidence);
    }
    float3 occluded = centerColor;
    if (post.aoDepthParams.z > 0.5) {
        constexpr sampler point(coord::normalized, address::clamp_to_edge, filter::nearest);
        float3 share = decode_indirect_share(sceneColor.sample(point, in.uv).a);
        occluded -= max(centerColor - foreground, float3(0.0)) * share * (1.0 - ao);
    }

    float3 bloom;
    if (post.bloomOptions.y > 0.5) {
        // Mip-chain bloom: the precomputed, already-blurred glow is sampled (bilinear upscale) and scaled
        // by intensity. No inline kernel, so there is no ring/stripe undersampling.
        bloom = max(bloomTexture.sample(colorSampler, in.uv).rgb, float3(0.0)) * max(post.bloomParams.z, 0.0);
    } else {
        // Fixed-kernel bloom (historical): a single-pass 8-tap gather scaled by radius.
        bloom = raster_bloom_extract(centerColor, post) * 0.30;
        float2 offsets[8] = {
            float2( 2.0,  0.0),
            float2(-2.0,  0.0),
            float2( 0.0,  2.0),
            float2( 0.0, -2.0),
            float2( 4.0,  4.0),
            float2(-4.0,  4.0),
            float2( 4.0, -4.0),
            float2(-4.0, -4.0)
        };
        float weights[8] = {
            0.11,
            0.11,
            0.11,
            0.11,
            0.055,
            0.055,
            0.055,
            0.055
        };

        for (uint i = 0; i < 8; ++i) {
            float2 sampleUV = in.uv + offsets[i] * texelSize * post.bloomParams.w;
            float3 sampleColor = max(sceneColor.sample(colorSampler, sampleUV).rgb, float3(0.0));
            if (!composed) {
                sampleColor = max(composite_weighted_oit(sampleColor, sampleUV, oitAccumulation, oitRevealage), float3(0.0));
            }
            bloom += raster_bloom_extract(sampleColor, post) * weights[i];
        }
    }

    // HDR ordering: with the view transform deferred here, AO/bloom composed above happened in
    // scene-referred HDR; exposure + tone mapping run now, and grading stays display-referred (after
    // the transform), matching its display-referred meaning on the classic path. With the deferral
    // inactive (`viewTransformParams.x == 0`, every display-referred caller) the classic clamp is byte-identical.
    float3 composited;
    if (post.viewTransformParams.x >= 0.5) {
        composited = raster_post_apply_view_transform(occluded + bloom, post);
    } else {
        composited = min(occluded + bloom, float3(1.0));
    }
    if (post.gradeParams.x > 0.5) {
        composited = apply_color_grade(composited, post);
    }
    // Vignette runs last, after grade, so it darkens the final edges independently of
    // whether grading is enabled. Neutral (intensity 0) is a hard no-op — byte-identical to today.
    composited = raster_apply_vignette(composited, in.uv, post);
    // Output dither is the very last operation: it must sit immediately before the store, because it
    // is calibrated against *that* store's quantisation step and any later operation (grade, vignette)
    // would rescale the offset away from half a step. Amplitude 0 (the default) is a hard no-op.
    composited = raster_post_apply_output_dither(composited, in.position.xy, post.viewTransformParams.w);
    return float4(composited, 1.0);
}

// Weighted-OIT HDR compose (HDR ordering): folds the transparent layer into the scene color
// *before* the TAA resolve — so the temporal history sees transparents — instead of inside the final
// composite. Fullscreen pass over the OIT accumulation/revealage targets; the pipeline blends with
// sourceFactor = one / destinationFactor = sourceAlpha, so writing premultiplied
// `(transparent * (1 - revealage), revealage)` yields exactly the classic compose
// `opaque * revealage + transparent * (1 - revealage)`. Pixels with no transparent coverage output
// `(0, 0, 0, 1)`, leaving the destination untouched. Encoded only on the HDR-ordering path; the
// classic display-referred path keeps composing OIT in `f_raster_bloom_composite`.
fragment float4 f_weighted_oit_compose(RasterPostOut in [[stage_in]],
                                       texture2d<float> oitAccumulation [[texture(0)]],
                                       texture2d<float> oitRevealage [[texture(1)]]) {
    constexpr sampler oitSampler(coord::normalized, address::clamp_to_edge, filter::nearest);
    float4 accumulation = oitAccumulation.sample(oitSampler, in.uv);
    float revealage = saturate(oitRevealage.sample(oitSampler, in.uv).r);
    if (accumulation.a <= 0.00001 || revealage >= 0.9999) {
        return float4(0.0, 0.0, 0.0, 1.0);
    }
    float3 transparentColor = accumulation.rgb / max(accumulation.a, 0.00001);
    return float4(max(transparentColor, float3(0.0)) * (1.0 - revealage), revealage);
}

// --- Mip-chain bloom (dual-filter): prefilter → 13-tap downsample chain → 3x3-tent upsample-accumulate ---

constexpr sampler bloom_sampler(coord::normalized, address::clamp_to_edge, filter::linear);

// Soft-knee bright-pass extraction (no intensity; the composite applies intensity).
static float3 bloom_threshold(float3 color, constant RasterPostUniforms& post) {
    float3 c = max(color, float3(0.0));
    float lum = raster_post_luminance(c);
    float threshold = max(post.bloomParams.y, 0.0);
    float knee = max(post.bloomOptions.x, 0.001);
    return c * smoothstep(threshold, threshold + knee, lum);
}

// One prefilter tap: OIT-composite the scene color, then bright-pass extract.
static float3 bloom_prefilter_tap(texture2d<float> sceneColor,
                                  texture2d<float> oitAccumulation,
                                  texture2d<float> oitRevealage,
                                  float2 uv, constant RasterPostUniforms& post) {
    float3 c = max(sceneColor.sample(bloom_sampler, uv).rgb, float3(0.0));
    c = max(composite_weighted_oit(c, uv, oitAccumulation, oitRevealage), float3(0.0));
    return bloom_threshold(c, post);
}

// 13-tap downsample weights (Jimenez / Call of Duty); the four 2x2 groups sum to weight 1.
static float3 bloom_downsample_weighted(float3 j, float3 k, float3 l, float3 m,
                                        float3 a, float3 b, float3 c, float3 d, float3 e,
                                        float3 f, float3 g, float3 h, float3 i) {
    float3 r = (j + k + l + m) * (0.25 * 0.5);
    r += (a + b + d + e) * (0.25 * 0.125);
    r += (b + c + e + f) * (0.25 * 0.125);
    r += (d + e + g + h) * (0.25 * 0.125);
    r += (e + f + h + i) * (0.25 * 0.125);
    return r;
}

// Prefilter + downsample full-res scene color into half-res mip 0.
fragment float4 f_bloom_prefilter(RasterPostOut in [[stage_in]],
                                  texture2d<float> sceneColor [[texture(0)]],
                                  texture2d<float> oitAccumulation [[texture(1)]],
                                  texture2d<float> oitRevealage [[texture(2)]],
                                  constant RasterPostUniforms& post [[buffer(0)]]) {
    float2 t = 1.0 / float2(sceneColor.get_width(), sceneColor.get_height());
    float2 uv = in.uv;
#define P(ox, oy) bloom_prefilter_tap(sceneColor, oitAccumulation, oitRevealage, uv + t * float2(ox, oy), post)
    float3 r = bloom_downsample_weighted(
        P(-1, 1), P(1, 1), P(-1, -1), P(1, -1),
        P(-2, 2), P(0, 2), P(2, 2), P(-2, 0), P(0, 0), P(2, 0), P(-2, -2), P(0, -2), P(2, -2));
#undef P
    return float4(r, 1.0);
}

// Plain 13-tap downsample of `input` into the next (smaller) mip.
fragment float4 f_bloom_downsample(RasterPostOut in [[stage_in]],
                                   texture2d<float> input [[texture(0)]],
                                   constant RasterPostUniforms& post [[buffer(0)]]) {
    float2 t = 1.0 / float2(input.get_width(), input.get_height());
    float2 uv = in.uv;
#define S(ox, oy) input.sample(bloom_sampler, uv + t * float2(ox, oy)).rgb
    float3 r = bloom_downsample_weighted(
        S(-1, 1), S(1, 1), S(-1, -1), S(1, -1),
        S(-2, 2), S(0, 2), S(2, 2), S(-2, 0), S(0, 0), S(2, 0), S(-2, -2), S(0, -2), S(2, -2));
#undef S
    return float4(r, 1.0);
}

// 3x3 tent upsample of the smaller `input` mip; the pipeline blends this additively onto the larger mip.
// The glow width comes from the mip-pyramid depth, so the tent must stay within neighbouring texels — a
// large per-texel offset would create a box-shaped ring. `radius` (bloomParams.w) only gently scales it.
fragment float4 f_bloom_upsample(RasterPostOut in [[stage_in]],
                                 texture2d<float> input [[texture(0)]],
                                 constant RasterPostUniforms& post [[buffer(0)]]) {
    float scale = clamp(0.85 + max(post.bloomParams.w, 0.25) * 0.1, 0.85, 1.6);
    float2 t = (1.0 / float2(input.get_width(), input.get_height())) * scale;
    float2 uv = in.uv;
#define S(ox, oy) input.sample(bloom_sampler, uv + t * float2(ox, oy)).rgb
    float3 r = S(-1, 1) * 1.0 + S(0, 1) * 2.0 + S(1, 1) * 1.0
             + S(-1, 0) * 2.0 + S(0, 0) * 4.0 + S(1, 0) * 2.0
             + S(-1, -1) * 1.0 + S(0, -1) * 2.0 + S(1, -1) * 1.0;
#undef S
    return float4(r * (1.0 / 16.0), 1.0);
}

// --- Reduced-resolution upsample-composite ---
// Composites a reduced-resolution **premultiplied** HDR source (e.g. a raymarched transparent shell drawn
// at scale x native) back to full resolution. The pipeline blends the result source-over onto the target
// (premultiplied: srcRGB = one, dstRGB = oneMinusSourceAlpha). `mode`: 0 = bilinear; 1 = depth-aware
// bilateral — weights the reduced taps by how well their depth matches the full-res depth at this pixel,
// so the shell's edge against opaque geometry stays crisp instead of bleeding.
struct ReducedResolutionCompositeUniforms {
    float4 params; // x = mode (0 bilinear / 1 depth-aware), y = depthSigma, z = output dither amplitude, w = reserved
};

fragment float4 f_reduced_resolution_composite(
    RasterPostOut in [[stage_in]],
    texture2d<float> source [[texture(0)]],
    texture2d<float> sourceDepth [[texture(1)]],
    texture2d<float> fullDepth [[texture(2)]],
    constant ReducedResolutionCompositeUniforms& u [[buffer(0)]]) {
    constexpr sampler linearSampler(mag_filter::linear, min_filter::linear, address::clamp_to_edge);
    if (u.params.x < 0.5) {
        float4 color = source.sample(linearSampler, in.uv);
        return float4(raster_post_apply_output_dither(color.rgb, in.position.xy, u.params.z), color.a);
    }
    constexpr sampler pointSampler(mag_filter::nearest, min_filter::nearest, address::clamp_to_edge);
    float2 texel = 1.0 / float2(source.get_width(), source.get_height());
    float centerDepth = fullDepth.sample(pointSampler, in.uv).r;
    float sigma = max(u.params.y, 1e-4);
    float4 accum = float4(0.0);
    float weightSum = 0.0;
    for (int oy = 0; oy <= 1; ++oy) {
        for (int ox = 0; ox <= 1; ++ox) {
            float2 uv = in.uv + texel * (float2(float(ox), float(oy)) - 0.5);
            float sampleDepth = sourceDepth.sample(pointSampler, uv).r;
            float weight = exp(-abs(sampleDepth - centerDepth) / sigma);
            accum += source.sample(linearSampler, uv) * weight;
            weightSum += weight;
        }
    }
    return accum / max(weightSum, 1e-4);
}

// MARK: - Debug buffer visualization
//
// Presents an intermediate render target instead of the composited image. The frame renders its
// normal shaded pipeline — these views inspect what that pipeline produced — and this pass overwrites
// the drawable afterwards, before editor chrome. `params` is `float4(mode, maxMotionPixels, 0, 0)`.
//
// Radiance buffers are shown through a fixed Reinhard curve at exposure 1, deliberately *not* the
// scene's exposure/tone map: a debug view has to read the same whatever look the scene authored, and
// a scene graded to darkness would otherwise hide the buffer's contents.

static float3 debug_preview_curve(float3 radiance) {
    float3 c = max(radiance, float3(0.0));
    return c / (c + float3(1.0));
}

fragment float4 f_debug_buffer_view(RasterPostOut in [[stage_in]],
                                    texture2d<float> source [[texture(0)]],
                                    constant float4& params [[buffer(0)]]) {
    constexpr sampler linearSampler(coord::normalized, address::clamp_to_edge, filter::linear);
    uint mode = (uint)round(params.x);
    float4 texel = source.sample(linearSampler, in.uv);

    if (mode == 0) { // Velocity: screen-space pixel deltas (current→previous) as red (x) / green (y).
        // Neutral grey is "no motion", so a static frame reads flat and any drift is immediately
        // visible. Scaled by `maxMotionPixels` and clamped, because raw deltas are unbounded.
        float2 motion = clamp(texel.rg / max(params.y, 1e-4), -1.0, 1.0);
        return float4(0.5 + 0.5 * motion, 0.5, 1.0);
    }
    // mode 1 — radiance buffer (SSGI injection, SSR target).
    return float4(debug_preview_curve(texel.rgb), 1.0);
}

// Layered variant for the ray-traced shadow mask (a texture array, one layer per traced light).
// Layer 0 is the directional caster when one traces; white = lit, black = fully shadowed.
fragment float4 f_debug_buffer_view_array(RasterPostOut in [[stage_in]],
                                          texture2d_array<float> source [[texture(0)]],
                                          constant float4& params [[buffer(0)]]) {
    constexpr sampler linearSampler(coord::normalized, address::clamp_to_edge, filter::linear);
    uint layer = (uint)max(round(params.z), 0.0);
    float visibility = source.sample(linearSampler, in.uv, layer).r;
    return float4(float3(visibility), 1.0);
}

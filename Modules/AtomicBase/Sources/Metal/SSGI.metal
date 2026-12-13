#include <metal_stdlib>
using namespace metal;

// Screen-space diffuse global illumination for the raster path.
//
// Three fullscreen passes, owned by `MetalScreenSpaceGIPass`:
//
// 1. `f_ssgi_gather` (half resolution): for each pixel, reconstruct the world position from the
//    opaque depth (the velocity pass depth — single-sample, jitter-free) and take the world normal
//    the velocity pass wrote beside it (interpolated vertex normals, octahedral; when absent, a
//    normal rebuilt from min-side depth differences — the GTAO reconstruction), then march
//    `rayCount` cosine-weighted hemisphere rays through the depth buffer (the SSR world-space
//    march). A ray that passes behind a surface within the thickness tolerance is a hit and
//    samples the **TAA-resolved scene-referred HDR scene color** — the lit image of the frame the
//    velocity/depth targets describe — as the bounce radiance. Output: rgb = mean radiance over
//    the *hits* (the units of the forward shader's `diffuseIrradiance` term — see the injection
//    note below), a = hit fraction (confidence). A second target holds the direction the bounce comes
//    from: the light is gathered around the geometric normal, at half resolution, so relief (a normal
//    map, a surface shader's own normal) is not in it and has to be shaded where it is, in the
//    forward pass. For a cosine-weighted gather the irradiance on a nearby normal n is
//    `dot(n, V)`, V the sum of `L d / dot(N, d)` over the rays: the target stores V's direction (of its
//    luminance), as `V * 0.5 + 0.5`.
//
// 2. `f_ssgi_temporal` (half resolution): TAA-style accumulation into a history ping-pong —
//    reproject through the velocity target (full-resolution pixel deltas current→previous),
//    rectify against the current gather's 3x3 min-max box, blend with the Karis luminance-weighted
// feedback (HDR firefly control, same scheme as the TAA resolve). The direction accumulates
//    with it; the forward pass reads it at half resolution. History invalidation shares the TAA
//    triggers (resize, scene swap, camera teleport, mode toggle).
//
// 3. `f_ssgi_upsample` (full resolution): depth-aware bilateral upsample of the accumulated
//    half-resolution result (the reduced-AO upsample pattern) into the full-resolution injection
//    texture the *next* frame's forward pass samples.
//
// Injection semantics (AtomicForwardShading.h): the forward shader's `diffuseIrradiance` is a
// radiance-like quantity (the irradiance cube stores the cosine-convolved E/π, and the constant
// ambient adds linearly to it), so the gather's per-hit *mean radiance* injects unit-consistently:
// `diffuseIrradiance = mix(diffuseIrradiance, ssgi.rgb * intensity, ssgi.a)` — where rays hit
// geometry the constant ambient/IBL is replaced by the measured bounce (that part of the
// hemisphere is occluded from the environment); misses keep ambient/IBL (energy fallback).
//
// The injected bounce lags one frame (the gather runs after the TAA resolve, its output feeds the
// next frame's forward pass) — standard for forward-pipeline SSGI; the temporal accumulation and
// the TAA settle window absorb it. This is a realtime approximation: offscreen occluders and
// hidden emitters contribute nothing (R2's documented contract).

struct SSGIVertexOut {
    float4 position [[position]];
    float2 uv;
};

vertex SSGIVertexOut v_ssgi_fullscreen(uint vertexID [[vertex_id]]) {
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
    SSGIVertexOut out;
    out.position = float4(positions[vertexID], 0.0, 1.0);
    out.uv = uvs[vertexID];
    return out;
}

// Uniform layout mirrors the Swift `GPUSSGIUniforms`.
struct SSGIUniforms {
    float4x4 viewProj;    // unjittered view-projection (matches the velocity-pass depth)
    float4x4 invViewProj; // its inverse
    float4 cameraPos;     // xyz = world camera position
    float4 params0;       // x = radius (m), y = ray count, z = step count, w = thickness (m)
    float4 params1;       // x = temporal jitter frame index, y = feedback, z = history valid (0/1), w = scene normals bound (0/1)
    float4 depthParams;   // x/y = depth→view-distance terms A/B (viewDist = B / (depth + A)), z = bilateral depth tolerance, w = projection P11 (= 1/tan(fovY/2))
};

static float3 ssgi_world_position(float2 uv, float deviceDepth, float4x4 invViewProj) {
    float2 ndc = float2(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    float4 world = invViewProj * float4(ndc, deviceDepth, 1.0);
    return world.xyz / world.w;
}

static float ssgi_interleaved_gradient_noise(float2 pixel) {
    return fract(52.9829189 * fract(dot(pixel, float2(0.06711056, 0.00583715))));
}

// A uniform value in [0, 1) per pixel, uncorrelated with its neighbours (PCG-style integer hash).
static float ssgi_pixel_hash(uint2 pixel) {
    uint state = pixel.x * 1973u + pixel.y * 9277u + 26699u;
    state = state * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    word = (word >> 22u) ^ word;
    return float(word) * (1.0 / 4294967296.0);
}

// Second, decorrelated IGN realization: the weights are *swapped*, not offset. An offset IGN is the
// same gradient shifted, so using it as a second dimension would leave both dimensions on one line
// of the sample square — every pixel along an iso-noise line would then draw the same ray set, which
// is what turns a march's discretization error into coherent bands instead of noise.
static float ssgi_interleaved_gradient_noise_alt(float2 pixel) {
    return fract(52.9829189 * fract(dot(pixel + 71.31, float2(0.00583715, 0.06711056))));
}

// World size of one full-resolution depth texel at view distance `z`: the vertical extent of the
// frustum at that distance divided by the texture height. The march uses it as its length unit so a
// step is a screen-space stride rather than a fixed number of metres — near the camera the steps are
// small enough not to jump over the surface the ray is grazing, far away they are large enough not to
// resample one texel a dozen times.
static float ssgi_texel_world_size(float z, float p11, float heightPixels) {
    if (p11 <= 0.0 || heightPixels <= 0.0) {
        return 0.0;
    }
    return z * 2.0 / (p11 * heightPixels);
}

static float ssgi_luminance(float3 c) {
    return dot(c, float3(0.2126, 0.7152, 0.0722));
}

/// What the gather and the temporal pass write: the bounce, and the direction it comes from.
struct SSGITargets {
    float4 radiance [[color(0)]];
    float4 direction [[color(1)]];
};

/// The least cosine a ray's share of the direction is divided by: a ray along the surface says little about
/// the light a tilted facet gets, and would drown the others.
constant float ssgiMinDirectionCosine = 0.2;

// World normal from min-side depth differences (the GTAO reconstruction): for each screen axis,
// take the neighbor whose depth is closer to the center (avoids crossing silhouettes), build the
// two tangent vectors from the reconstructed world positions, and cross them.
static float3 ssgi_reconstruct_normal(float2 uv,
                                      float centerDepth,
                                      float3 centerWorld,
                                      depth2d<float> sceneDepth,
                                      float4x4 invViewProj) {
    constexpr sampler pointSampler(coord::normalized, address::clamp_to_edge, filter::nearest);
    float2 texel = 1.0 / float2(sceneDepth.get_width(), sceneDepth.get_height());

    float depthL = sceneDepth.sample(pointSampler, uv - float2(texel.x, 0.0));
    float depthR = sceneDepth.sample(pointSampler, uv + float2(texel.x, 0.0));
    float depthD = sceneDepth.sample(pointSampler, uv - float2(0.0, texel.y));
    float depthU = sceneDepth.sample(pointSampler, uv + float2(0.0, texel.y));

    bool useRight = abs(depthR - centerDepth) <= abs(depthL - centerDepth);
    bool useUp = abs(depthU - centerDepth) <= abs(depthD - centerDepth);

    float3 horizontal = useRight
        ? ssgi_world_position(uv + float2(texel.x, 0.0), depthR, invViewProj) - centerWorld
        : centerWorld - ssgi_world_position(uv - float2(texel.x, 0.0), depthL, invViewProj);
    float3 vertical = useUp
        ? ssgi_world_position(uv + float2(0.0, texel.y), depthU, invViewProj) - centerWorld
        : centerWorld - ssgi_world_position(uv - float2(0.0, texel.y), depthD, invViewProj);

    // uv.y grows downward while NDC y grows upward, so "up" in uv space is -y in world reconstruction;
    // the sample choices above already account for it through the reconstructed positions.
    //
    // Normalize the tangents *before* the cross product. Adjacent texels a metre or two from the
    // camera are about a millimetre apart in world space, so the raw cross product is ~1e-6 m² and an
    // absolute length threshold on it rejected the reconstruction over most of any nearby surface —
    // the fallback normal then pointed every hemisphere straight up, and the boundary where the
    // depth-quantized tangents crossed the threshold drew stair-stepped "facets" of bounce light on
    // smooth geometry, in a pattern that changed with the output resolution. Only a genuinely
    // degenerate tangent (zero-length) falls back now.
    float horizontalLength = length(horizontal);
    float verticalLength = length(vertical);
    if (horizontalLength <= 0.0 || verticalLength <= 0.0) {
        return float3(0.0, 1.0, 0.0);
    }
    float3 n = cross(vertical / verticalLength, horizontal / horizontalLength);
    float len = length(n);
    return len > 1e-4 ? n / len : float3(0.0, 1.0, 0.0);
}

/// Halvings of the step in which a ray went behind the depth surface, to find where it crossed.
constant uint ssgiCrossingRefinements = 4;
/// Fixed-point iterations for the march's step growth; eight converge to well under a percent of the radius.
constant uint ssgiGrowthIterations = 8;
/// Share of the radius after which a hit's weight fades to zero at the radius.
constant float ssgiFadeStart = 0.8;

/// What one march sample found.
constant int ssgiMarchSurface = 0;
constant int ssgiMarchSky = 1;
constant int ssgiMarchOffscreen = 2;

/// The growth `g` of a geometric march whose `steps` steps, the first `firstStep` long, add up to `radius`:
/// the root of `firstStep · (g^steps − 1) / (g − 1) = radius`, by the fixed point `g = (1 + radius (g − 1) /
/// firstStep)^(1 / steps)`.
static float ssgi_march_growth(float radius, float firstStep, uint steps) {
    float n = float(steps);
    if (firstStep * n >= radius) {
        return 1.0;
    }
    float g = pow(radius / (firstStep * n), 1.0 / n);
    for (uint i = 0; i < ssgiGrowthIterations; ++i) {
        g = pow(1.0 + radius * (g - 1.0) / firstStep, 1.0 / n);
    }
    return g;
}

/// How far the march has gone after `x` steps (fractional: the lattice is jittered); `growthPower` is
/// `growth^x`.
static float ssgi_march_distance(float growthPower, float x, float firstStep, float growth) {
    return growth > 1.0 + 1e-5 ? firstStep * (growthPower - 1.0) / (growth - 1.0) : firstStep * x;
}

/// Projects the march point `position` into the depth buffer: `overshoot` is how far it lies behind the
/// visible surface along the camera ray (negative in front), `sceneDistance` that surface's distance from
/// the camera.
static int ssgi_march_sample(float3 position, constant SSGIUniforms& U, depth2d<float> sceneDepth,
                             thread float2& sampleUV, thread float& overshoot, thread float& sceneDistance) {
    constexpr sampler pointSampler(coord::normalized, address::clamp_to_edge, filter::nearest);
    overshoot = -1.0;
    sceneDistance = 0.0;
    float4 clip = U.viewProj * float4(position, 1.0);
    if (clip.w <= 0.0) {
        return ssgiMarchOffscreen;
    }
    float3 ndc = clip.xyz / clip.w;
    sampleUV = float2(ndc.x * 0.5 + 0.5, 1.0 - (ndc.y * 0.5 + 0.5));
    if (sampleUV.x < 0.0 || sampleUV.x > 1.0 || sampleUV.y < 0.0 || sampleUV.y > 1.0) {
        return ssgiMarchOffscreen;
    }
    float sceneSampleDepth = sceneDepth.sample(pointSampler, sampleUV);
    if (sceneSampleDepth >= 1.0) {
        return ssgiMarchSky;
    }
    float3 sceneWorld = ssgi_world_position(sampleUV, sceneSampleDepth, U.invViewProj);
    sceneDistance = length(sceneWorld - U.cameraPos.xyz);
    overshoot = length(position - U.cameraPos.xyz) - sceneDistance;
    return ssgiMarchSurface;
}

// Inverse of `velocity_octahedral_encode` (Velocity.metal).
static float3 ssgi_octahedral_decode(float2 e) {
    float3 n = float3(e, 1.0 - abs(e.x) - abs(e.y));
    if (n.z < 0.0) {
        float2 signs = float2(n.x >= 0.0 ? 1.0 : -1.0, n.y >= 0.0 ? 1.0 : -1.0);
        n.xy = (1.0 - abs(n.yx)) * signs;
    }
    return normalize(n);
}

fragment SSGITargets f_ssgi_gather(SSGIVertexOut in [[stage_in]],
                              texture2d<float> sceneColor [[texture(0)]],
                              depth2d<float> sceneDepth [[texture(1)]],
                              texture2d<float> sceneNormals [[texture(2)]],
                              constant SSGIUniforms& U [[buffer(0)]]) {
    constexpr sampler pointSampler(coord::normalized, address::clamp_to_edge, filter::nearest);
    constexpr sampler linearSampler(coord::normalized, address::clamp_to_edge, filter::linear);

    // Depth-lattice snap — the same correction `raster_gtao_factor` carries, for the same reason.
    // This pass runs at half resolution, so its fragment centers land exactly ON full-resolution depth
    // texel boundaries: a nearest fetch returns a texel whose center is half a texel away from the
    // coordinate the reconstruction assumes, and the reconstructed point therefore sits off the true
    // surface by the depth gradient across that half texel. At grazing view that error alternates
    // sign along the surface, so every ray origin (and the normal built from its neighbours) zigzags
    // with it — a coherent herringbone in the gathered bounce instead of noise the temporal pass can
    // average away. Snapping to the fetched texel's center puts the origin exactly on the sampled
    // surface, whichever side of the boundary the fetch resolved to.
    float2 depthDims = float2(sceneDepth.get_width(), sceneDepth.get_height());
    float2 uv = (floor(in.uv * depthDims) + 0.5) / depthDims;

    float depth = sceneDepth.sample(pointSampler, uv);
    if (depth >= 1.0 || depth <= 0.0) {
        return { float4(0.0), float4(0.5, 0.5, 0.5, 1.0) }; // sky / no geometry: nothing to bounce onto
    }

    float3 P = ssgi_world_position(uv, depth, U.invViewProj);
    float3 N;
    if (U.params1.w > 0.5) {
        // The velocity pass already turned the normal toward the side of the triangle the camera
        // sees. A smooth normal near a silhouette may lean slightly away from the camera; that is
        // its true orientation, so it is not flipped.
        N = ssgi_octahedral_decode(sceneNormals.sample(pointSampler, uv).xy);
    } else {
        N = ssgi_reconstruct_normal(uv, depth, P, sceneDepth, U.invViewProj);
        // Flip toward the camera if the reconstruction faced away (grazing silhouettes).
        float3 toCamera = normalize(U.cameraPos.xyz - P);
        if (dot(N, toCamera) < 0.0) {
            N = -N;
        }
    }

    float radius = max(U.params0.x, 0.01);
    uint rayCount = uint(clamp(U.params0.y, 1.0, 16.0));
    uint stepCount = uint(clamp(U.params0.z, 2.0, 64.0));
    float thickness = max(U.params0.w, 0.01);

    // Deterministic per-pixel, per-frame sampling. Both hemisphere dimensions come from an R2
    // (Roberts) low-discrepancy sequence indexed by ray *and* frame, Cranley-Patterson rotated by two
    // decorrelated per-pixel IGN realizations: stratified within a frame, walking across frames for
    // the temporal pass, and neighbouring pixels draw genuinely different ray sets.
    float2 pixel = floor(uv * depthDims);
    float2 pixelNoise = float2(ssgi_interleaved_gradient_noise(pixel),
                               ssgi_interleaved_gradient_noise_alt(pixel));
    float frameIndex = U.params1.x;
    float viewDistance = length(P - U.cameraPos.xyz);
    float texelWorld = ssgi_texel_world_size(viewDistance, U.depthParams.w, depthDims.y);

    // Tangent basis around N for hemisphere sampling.
    float3 reference = abs(N.y) < 0.9 ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0);
    float3 T = normalize(cross(reference, N));
    float3 B = cross(N, T);

    float3 radianceSum = float3(0.0);
    float hitCount = 0.0;
    // The tangential part of the irradiance vector, and the luminance it is relative to.
    float3 tangentialSum = float3(0.0);
    float luminanceSum = 0.0;

    // Ray origin and self-hit guard scale with the pixel footprint: a fixed 2 cm offset is far too
    // small close to the camera (where one texel is centimetres across), so a grazing ray spent its
    // first steps inside its own surface and reported the surface as its own bounce source.
    float originBias = max(0.02, texelWorld * 2.0);
    float selfHitGuard = max(0.05, texelWorld * 4.0);

    // Geometric march: the first step is ~two texels of screen-space stride and each step grows by
    // `growth`, chosen so the steps add up to `radius` (`ssgi_march_growth`). A constant world-space
    // step (radius/steps — 25 cm at the defaults) both skipped near geometry entirely and, on a large
    // flat surface a ray grazes along, crossed the thickness tolerance at positions that varied
    // smoothly with view distance: coherent bands rather than noise. A growth that only made the
    // *last* step radius/steps long stopped the march at a third of the radius, so a room's far
    // walls and ceiling never returned their light (Cornell box SSGI 17%
    // of the path tracer's bounce, the ceiling 1-4%).
    // The lattice starts where the self-hit guard ends: samples inside it are never judged, so spending
    // steps there only thinned the rest of the march.
    float marchLength = max(radius - selfHitGuard, radius * 0.5);
    float firstStep = clamp(texelWorld * 2.0, radius * 0.002, marchLength / float(stepCount));
    float latticeOffset = ssgi_pixel_hash(uint2(pixel));
    float growth = ssgi_march_growth(marchLength, firstStep, stepCount);

    for (uint r = 0; r < rayCount; ++r) {
        // Cosine-weighted hemisphere direction (pdf = cosθ/π) from the decorrelated 2D sample.
        float sampleIndex = float(r) + frameIndex * float(rayCount);
        float2 xi = fract(float2(0.7548776662, 0.5698402910) * sampleIndex + pixelNoise);
        float phi = xi.x * 2.0 * M_PI_F;
        float sinTheta = sqrt(xi.y);        // sinθ = √u → cosine-weighted
        float cosTheta = sqrt(1.0 - xi.y);
        float3 dir = normalize(T * (cos(phi) * sinTheta) + B * (sin(phi) * sinTheta) + N * cosTheta);

        // Per-ray offset of the whole lattice, so the residual discretization error lands in different
        // places on neighbouring pixels and averages out temporally. It shifts the samples along the
        // lattice; it does not shorten the march. Hashed from the pixel, not built from the direction
        // pair's gradient noise: along that noise's iso-lines neighbouring pixels shared the offset, and
        // the long steps of a far bounce drew it as diagonal streaks.
        float jitter = fract(latticeOffset + sampleIndex * 0.38196601);
        float3 origin = P + N * originBias;
        float previousTravelled = radius - marchLength;
        // Whether the last sample lay in front of the depth surface: only then did the ray cross it within
        // this step.
        bool previousInFront = true;

        // growth^(s + jitter), kept by one multiplication a step.
        float growthPower = pow(growth, jitter);
        for (uint s = 0; s < stepCount; ++s, growthPower *= growth) {
            float travelled = radius - marchLength + ssgi_march_distance(growthPower, jitter + float(s),
                                                                         firstStep, growth);
            float3 marchPos = origin + dir * travelled;
            float overshoot;
            float sceneDistance;
            float2 sampleUV;
            int state = ssgi_march_sample(marchPos, U, sceneDepth, sampleUV, overshoot, sceneDistance);
            if (state == ssgiMarchOffscreen) {
                break; // offscreen: no data — counts as a miss (ambient/IBL fallback)
            }
            // A ray still inside its own surface's footprint reports nothing: at grazing angles the
            // first samples sit within a texel of the origin surface, and accepting them made a flat
            // surface light itself.
            if (state == ssgiMarchSky || travelled < selfHitGuard || overshoot <= 0.0) {
                previousTravelled = travelled;
                previousInFront = overshoot <= 0.0;
                continue;
            }

            // Thickness scales with distance: one depth texel covers more world the further it is, so
            // a fixed tolerance is simultaneously too tight far away and too loose up close.
            float hitThickness = max(thickness, sceneDistance * 0.02);
            float hitDistance = travelled;

            // Deeper behind the surface than its thickness: either the ray passes behind an object, or a
            // long late step carried it far past the surface it crossed. Only the second has a crossing in
            // this step, when the last sample lay in front: halve the step toward it, and take the crossing
            // if it lies within the thickness. From a point already behind a nearer surface halving would
            // land behind that object, so the sample stands as judged.
            if (overshoot >= hitThickness && previousInFront) {
                float lo = previousTravelled;
                float hi = travelled;
                float refinedOvershoot = overshoot;
                float refinedDistance = sceneDistance;
                float2 refinedUV = sampleUV;
                for (uint refine = 0; refine < ssgiCrossingRefinements; ++refine) {
                    float mid = 0.5 * (lo + hi);
                    float midOvershoot;
                    float midDistance;
                    float2 midUV;
                    int midState = ssgi_march_sample(origin + dir * mid, U, sceneDepth, midUV, midOvershoot,
                                                     midDistance);
                    if (midState == ssgiMarchSurface && midOvershoot > 0.0) {
                        hi = mid;
                        refinedOvershoot = midOvershoot;
                        refinedDistance = midDistance;
                        refinedUV = midUV;
                    } else {
                        lo = mid;
                    }
                }
                float refinedThickness = max(thickness, refinedDistance * 0.02);
                if (refinedOvershoot < refinedThickness) {
                    overshoot = refinedOvershoot;
                    hitThickness = refinedThickness;
                    sampleUV = refinedUV;
                    hitDistance = hi;
                }
            }
            if (overshoot < hitThickness) {
                // Bounce radiance: the lit HDR scene color at the hit (Lambertian assumption —
                // radiance toward the camera stands in for radiance toward P). A fade over the last
                // fifth of the radius avoids popping when a hit crosses the march boundary.
                float fade = 1.0 - saturate((hitDistance / radius - ssgiFadeStart) / (1.0 - ssgiFadeStart));
                float3 radiance = max(sceneColor.sample(linearSampler, sampleUV).rgb, float3(0.0)) * fade;
                radianceSum += radiance;
                hitCount += fade;
                float luminance = ssgi_luminance(radiance);
                luminanceSum += luminance;
                tangentialSum += (dir - N * cosTheta) * (luminance / max(cosTheta, ssgiMinDirectionCosine));
                break;
            }
            // Behind a surface by more than its thickness: the ray passes behind it, as behind a pillar.
            previousTravelled = travelled;
            previousInFront = false;
        }
    }

    float3 meanRadiance = hitCount > 0.0 ? radianceSum / hitCount : float3(0.0);
    float confidence = hitCount / float(rayCount);
    float3 direction = normalize(N + tangentialSum / max(luminanceSum, 1e-5));
    return { float4(meanRadiance, confidence), float4(direction * 0.5 + 0.5, 1.0) };
}

fragment SSGITargets f_ssgi_temporal(SSGIVertexOut in [[stage_in]],
                                     texture2d<float> currentGather [[texture(0)]],
                                     texture2d<float> history [[texture(1)]],
                                     texture2d<float> motionTexture [[texture(2)]],
                                     texture2d<float> currentDirection [[texture(3)]],
                                     texture2d<float> directionHistory [[texture(4)]],
                                     constant SSGIUniforms& U [[buffer(0)]]) {
    constexpr sampler pointSampler(coord::normalized, address::clamp_to_edge, filter::nearest);
    constexpr sampler linearSampler(coord::normalized, address::clamp_to_edge, filter::linear);

    float4 current = currentGather.sample(pointSampler, in.uv);
    float4 direction = currentDirection.sample(pointSampler, in.uv);
    if (U.params1.z < 0.5) {
        return { current, direction }; // history invalid: restart accumulation from this frame's gather
    }

    // 3x3 min-max rectification box over the current gather (rgb + confidence).
    float2 texel = 1.0 / float2(currentGather.get_width(), currentGather.get_height());
    float4 minBox = current;
    float4 maxBox = current;
    float4 minDirection = direction;
    float4 maxDirection = direction;
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            if (dx == 0 && dy == 0) { continue; }
            float4 neighbor = currentGather.sample(pointSampler, in.uv + float2(dx, dy) * texel);
            minBox = min(minBox, neighbor);
            maxBox = max(maxBox, neighbor);
            float4 neighborDirection = currentDirection.sample(pointSampler, in.uv + float2(dx, dy) * texel);
            minDirection = min(minDirection, neighborDirection);
            maxDirection = max(maxDirection, neighborDirection);
        }
    }

    // Reproject through the velocity target (full-resolution pixel deltas current→previous; the
    // uv shift divides by the *motion texture's* dimensions).
    float2 motion = motionTexture.sample(pointSampler, in.uv).xy;
    float2 historyUV = in.uv + motion / float2(motionTexture.get_width(), motionTexture.get_height());
    if (any(historyUV < float2(0.0)) || any(historyUV > float2(1.0))) {
        return { current, direction };
    }

    float4 reprojected = history.sample(linearSampler, historyUV);
    float4 clamped = clamp(reprojected, minBox, maxBox);

    // Karis luminance-weighted feedback blend (HDR firefly control, matching the TAA resolve).
    float feedback = clamp(U.params1.y, 0.0, 0.98);
    float currentWeight = (1.0 - feedback) / (1.0 + ssgi_luminance(current.rgb));
    float historyWeight = feedback / (1.0 + ssgi_luminance(clamped.rgb));
    float3 rgb = (current.rgb * currentWeight + clamped.rgb * historyWeight)
        / max(currentWeight + historyWeight, 1e-5);
    float confidence = mix(current.a, clamped.a, feedback);
    float4 reprojectedDirection = clamp(directionHistory.sample(linearSampler, historyUV), minDirection, maxDirection);
    return { float4(rgb, confidence), mix(direction, reprojectedDirection, feedback) };
}

// Depth-aware bilateral upsample of the accumulated half-resolution SSGI into the full-resolution
// injection texture (the reduced-AO upsample pattern): the four nearest half-res texels are
// weighted by how well the full-resolution depth at their centers matches this pixel's depth (in
// view metres via the projection depth terms), so bounce light does not bleed across silhouettes.
fragment float4 f_ssgi_upsample(SSGIVertexOut in [[stage_in]],
                                texture2d<float> accumulated [[texture(0)]],
                                depth2d<float> sceneDepth [[texture(1)]],
                                constant SSGIUniforms& U [[buffer(0)]]) {
    constexpr sampler pointSampler(coord::normalized, address::clamp_to_edge, filter::nearest);

    float2 dims = float2(accumulated.get_width(), accumulated.get_height());
    float2 texel = 1.0 / dims;
    float depthA = U.depthParams.x;
    float depthB = U.depthParams.y;
    bool linearDepth = depthB != 0.0;
    float centerDepth = sceneDepth.sample(pointSampler, in.uv);
    if (centerDepth >= 1.0 || centerDepth <= 0.0) {
        return float4(0.0);
    }
    float centerMetric = linearDepth ? depthB / (centerDepth + depthA) : centerDepth;

    float2 baseTexel = floor(in.uv * dims - 0.5);
    float4 accum = float4(0.0);
    float weightSum = 0.0;
    for (int oy = 0; oy <= 1; ++oy) {
        for (int ox = 0; ox <= 1; ++ox) {
            float2 tapUV = (baseTexel + float2(float(ox), float(oy)) + 0.5) * texel;
            float tapDepth = sceneDepth.sample(pointSampler, tapUV);
            float tapMetric = linearDepth ? depthB / (tapDepth + depthA) : tapDepth;
            float weight = exp(-abs(tapMetric - centerMetric) / max(U.depthParams.z, 1e-4));
            accum += accumulated.sample(pointSampler, tapUV) * weight;
            weightSum += weight;
        }
    }
    return weightSum > 1e-5 ? accum / weightSum : accumulated.sample(pointSampler, in.uv);
}

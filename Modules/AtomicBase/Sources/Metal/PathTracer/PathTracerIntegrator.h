// atomic-feature: path_tracing.integrator

#pragma once
#include "PathTracerIntersect.h"
#include "PathTracerShading.h"

// P0 path-state foundation: trace one full light path for a pixel sample. A bounded loop with
// throughput tracking and Russian roulette replaces the former fixed 1-bounce gather, so diffuse
// interreflection becomes real multi-bounce transport instead of an artistic constant. Per vertex it
// adds NEE-free direct lighting (the explicit point/spot/directional light loop with shadow rays)
// plus surface emission, then continues along ONE importance-selected lobe (diffuse / specular /
// transmission). Emissive geometry and the environment are gathered by the continuation rays, so
// they are not double counted with the analytic lights. Proper BSDF importance sampling + PDFs (P1)
// and next-event estimation / MIS (P2) refine the per-lobe weights and direct-light sampling later;
// here the lobe weights are approximate. `maxBounces` comes from uniforms.accumulation.z (0 -> a
// small default). Reports the primary hit's shading normal + distance for the resolve/denoise pass.

// --- Sky portals --------------------------------------------------------------------------------
// Openings the sky shines through (`RendererSkyPortal`), packed after the analytic lights as type-5
// rects; their count rides in `uniforms.restirReuse.w`. With portals the environment estimator is a
// one-sample mixture: half its samples aim through a portal, half are cosine-distributed as before, and
// every weight uses the mixture's density, so the result is unchanged where the sky is open and far less
// noisy where it shows only through windows.

/// Share of environment samples aimed through a portal when there are portals.
constant float ptPortalSampleShare = 0.5;

static inline uint pt_portal_count(constant PathTracerUniforms& uniforms) {
    return uint(max(uniforms.restirReuse.w, 0.0) + 0.5);
}

static inline uint pt_first_portal(constant PathTracerUniforms& uniforms) {
    return uint(max(uniforms.principalPointAndCounts.w, 0.0) + 0.5);
}

/// Solid-angle density of choosing `direction` from `origin` by aiming at a uniformly chosen portal:
/// the area-to-solid-angle factor of every portal the ray crosses, over the portal count.
static inline float pt_portal_pdf(float3 origin, float3 direction, constant PathTracerLight* lights,
                                  constant PathTracerUniforms& uniforms) {
    uint count = pt_portal_count(uniforms);
    uint first = pt_first_portal(uniforms);
    float pdf = 0.0;
    for (uint i = first; i < first + count; ++i) {
        PathTracerLight portal = lights[i];
        float3 normal = normalize(portal.directionAndRange.xyz);
        float facing = dot(normal, direction);
        if (abs(facing) < 1.0e-5) {
            continue;
        }
        float distance = dot(portal.positionAndType.xyz - origin, normal) / facing;
        if (distance <= 0.0) {
            continue;
        }
        float3 offset = origin + direction * distance - portal.positionAndType.xyz;
        float3 widthAxis = portal.areaTangentAndHalfWidth.xyz;
        float3 heightAxis = cross(normal, widthAxis);
        float halfWidth = portal.areaTangentAndHalfWidth.w;
        float halfHeight = portal.areaData.x;
        if (abs(dot(offset, widthAxis)) > halfWidth || abs(dot(offset, heightAxis)) > halfHeight) {
            continue;
        }
        float area = 4.0 * halfWidth * halfHeight;
        pdf += distance * distance / (area * abs(facing));
    }
    return count > 0u ? pdf / float(count) : 0.0;
}

/// A direction from `origin` to a uniform point on a uniformly chosen portal.
static inline float3 pt_sample_portal_direction(float3 origin, constant PathTracerLight* lights,
                                                constant PathTracerUniforms& uniforms, float3 xi) {
    uint count = pt_portal_count(uniforms);
    uint index = pt_first_portal(uniforms) + min(uint(xi.x * float(count)), count - 1u);
    PathTracerLight portal = lights[index];
    float3 normal = normalize(portal.directionAndRange.xyz);
    float3 widthAxis = portal.areaTangentAndHalfWidth.xyz;
    float3 heightAxis = cross(normal, widthAxis);
    float3 target = portal.positionAndType.xyz
        + widthAxis * ((xi.y * 2.0 - 1.0) * portal.areaTangentAndHalfWidth.w)
        + heightAxis * ((xi.z * 2.0 - 1.0) * portal.areaData.x);
    float3 toTarget = target - origin;
    float length2 = dot(toTarget, toTarget);
    return length2 > 1.0e-10 ? toTarget * rsqrt(length2) : normalize(normal);
}

/// The environment estimator's solid-angle density for `direction` at a surface with `normal`: the
/// cosine density alone without portals, the portal mixture with them.
static inline float pt_environment_pdf(float3 origin, float3 normal, float3 direction,
                                       constant PathTracerLight* lights, constant PathTracerUniforms& uniforms) {
    float cosine = max(dot(normal, direction), 0.0) * (1.0 / 3.14159265);
    if (pt_portal_count(uniforms) == 0u) {
        return cosine;
    }
    return (1.0 - ptPortalSampleShare) * cosine
        + ptPortalSampleShare * pt_portal_pdf(origin, direction, lights, uniforms);
}

// --- BSDF lobes ---------------------------------------------------------------------------------
// The layered surface the integrator samples: a clearcoat reflects `ccReflect` of the light and passes
// `baseAtten` on; of that, `transmission` goes to the dielectric (glass) lobe and the rest to the opaque
// base, whose Fresnel `fresnel` feeds the specular lobe and whose remainder is diffuse, split between
// reflection and a thin sheet's diffuse transmission.
//
// One vertex picks ONE lobe with probability w_lobe / wTotal and weights it by its physical share over that
// probability, so every lobe's share must appear in its weight: the probabilities only decide variance.
// Next-event estimation samples the diffuse reflection directly, so it uses the same `diffuseReflectance`
// as the diffuse continuation; balance MIS combines the two only when they estimate the same integrand.
struct PathTracerLobes {
    float3 fresnel;            // the opaque base's view Fresnel (approximate: at N·V, not per microfacet)
    float ccReflect;           // share the clearcoat reflects
    float baseAtten;           // share the clearcoat passes to the base
    float3 diffuseReflectance; // diffuse-reflection albedo after every layer above it (BRDF = this / π)
    float3 diffuseTransmittance; // a thin sheet's diffuse transmission, likewise
    float pDiffuse;
    float pSpecular;
    float pClearcoat;
    float pDiffuseTransmit;
    float pTransmit;
};

static inline PathTracerLobes pt_surface_lobes(PreviewMaterialSample material, float3 normal, float3 viewDir,
                                               float transmission, float diffuseTransmission) {
    PathTracerLobes lobes;
    float NdotV = max(dot(normal, viewDir), 1e-4);
    float3 F0 = mix(float3(0.08 * material.specularStrength), material.baseColor, material.metallic);
    lobes.fresnel = fresnel_schlick(NdotV, F0);
    lobes.ccReflect = material.clearcoat > 0.0 ? fresnel_schlick(NdotV, float3(0.04)).x * material.clearcoat : 0.0;
    lobes.baseAtten = 1.0 - lobes.ccReflect;

    float3 diffuseAlbedo = material.baseColor * (1.0 - material.metallic);
    float3 diffuseBase = diffuseAlbedo * (float3(1.0) - lobes.fresnel) * lobes.baseAtten * (1.0 - transmission);
    lobes.diffuseReflectance = diffuseBase * (1.0 - diffuseTransmission);
    lobes.diffuseTransmittance = diffuseBase * diffuseTransmission;

    // Selection weights: roughly each lobe's energy, cheap to compute. Any positive weight is unbiased.
    float wDiffuse = preview_luminance(diffuseAlbedo) * (1.0 - transmission) * (1.0 - diffuseTransmission);
    float wDiffuseTransmit = preview_luminance(diffuseAlbedo) * (1.0 - transmission) * diffuseTransmission;
    // Transmissive surfaces reflect through the dielectric lobe, so the opaque GGX specular lobe holds only
    // the non-transmissive share (avoids reflecting twice).
    float wSpecular = preview_luminance(lobes.fresnel) * (1.0 - transmission);
    float wTotal = wDiffuse + wDiffuseTransmit + wSpecular + transmission + lobes.ccReflect;
    float inverseTotal = wTotal > 1e-4 ? 1.0 / wTotal : 0.0;
    lobes.pDiffuse = wDiffuse * inverseTotal;
    lobes.pSpecular = wSpecular * inverseTotal;
    lobes.pClearcoat = lobes.ccReflect * inverseTotal;
    lobes.pDiffuseTransmit = wDiffuseTransmit * inverseTotal;
    lobes.pTransmit = transmission * inverseTotal;
    return lobes;
}

// --- Emitters -------------------------------------------------------------------------------------
// Emissive triangles are sampled by next-event estimation from the list in `emissiveLights`, and each has
// its packed triangle at the same index in `emissiveTriangles`, so a sampled point reads its radiance
// exactly as a ray that hits it does: through the triangle's UVs, map layout and emission texture.

struct PathTracerEmitters {
    constant PathTracerEmissiveLight* lights;
    constant PathTracerTriangle* triangles;
    uint count;
};

/// Radiance the emitter `index` sends from barycentric (`su`, `b1`) toward `shadingPoint` — what a ray
/// from there would gather on hitting it (`pt_trace_path`'s emissive and self-emission terms).
/// Where a shadow ray toward a point on an emitter starts, and how far it may go.
///
/// A front-facing hit leaves from the smooth surface its vertex normals describe (`shadingPosition`), which
/// on a coarse mesh lies up to a quarter of a triangle off the facet. The ray's direction and length are
/// measured from that start, not from the facet: measured from the facet, the ray ran on past the sampled
/// point by the lift, met the emitter's own surface and counted the emitter as shadowing itself — dark
/// dots in every triangle of a smooth sphere lit by an emissive mesh.
struct PathTracerEmitterShadowRay {
    float3 origin;
    float3 direction;
    float maxDistance;
};

static inline PathTracerEmitterShadowRay pt_emitter_shadow_ray(PreviewHit hit, float3 lightPoint) {
    /// Distance the ray stops short of the emitter, so it never meets the sampled surface itself.
    constexpr float emitterClearance = 0.002;
    PathTracerEmitterShadowRay ray;
    ray.origin = hit.frontFacing ? hit.shadingPosition : hit.position;
    float3 toLight = lightPoint - ray.origin;
    float distance = max(length(toLight), 1e-6);
    ray.direction = toLight / distance;
    ray.maxDistance = distance - emitterClearance;
    return ray;
}

/// The point the barycentric pair `su`/`b1` names on an emissive triangle (uniform area sampling).
static inline float3 pt_emitter_point(PathTracerEmissiveLight light, float su, float b1) {
    return light.v0.xyz * (1.0 - su) + light.v1.xyz * b1 + light.v2.xyz * (su - b1);
}

static inline float3 pt_emitter_radiance(PathTracerEmitters emitters, uint index, float su, float b1,
                                         float3 shadingPoint,
                                         PathTracerTextureAtlas materialTextureAtlas,
                                         constant PathTracerTextureRegion* materialTextureRegions,
                                         uint materialTextureRegionCount,
                                         sampler materialSampler,
                                         int bakedLightingMode) {
    PathTracerTriangle triangle = emitters.triangles[index];
    float3 point = triangle.v0.xyz * (1.0 - su) + triangle.v1.xyz * b1 + triangle.v2.xyz * (su - b1);
    float3 toPoint = point - shadingPoint;
    float distance = length(toPoint);
    float3 direction = distance > 1e-6 ? toPoint / distance : float3(0.0, 1.0, 0.0);
    PreviewHit hit;
    preview_accept_triangle_hit(hit, shadingPoint, direction, distance, float2(b1, su - b1), triangle);
    bool unlit = triangle.material.z > 0.5 || triangle.normalAndLighting.w <= 0.5;
    return unlit
        ? preview_unlit_surface_radiance(hit, direction, materialTextureAtlas, materialTextureRegions,
                                         materialTextureRegionCount, materialSampler, bakedLightingMode)
        : preview_emission(hit, materialTextureAtlas, materialTextureRegions, materialTextureRegionCount,
                           materialSampler);
}

template<typename Scene>
static inline float3 pt_trace_path(float3 origin,
                            float3 direction,
                            thread const Scene& scene,
                            constant PathTracerLight* lights,
                            PathTracerEmitters emitters,
                            PathTracerEnvironment environment,
                            constant PathTracerUniforms& uniforms,
                            PathTracerTextureAtlas materialTextureAtlas,
                            constant PathTracerTextureRegion* materialTextureRegions,
                            uint materialTextureRegionCount,
                            sampler materialSampler,
                            uint sampleIndex,
                            uint pixelSeed,
                            thread float3& outPrimaryNormal,
                            thread float& outPrimaryDistance,
                            thread float3& outPrimaryPrevPosition,
                            thread float3& outPrimaryDiffuseAlbedo,
                            thread float3& outPrimarySpecularAlbedo,
                            thread float& outPrimaryRoughness,
                            const device PathTracerReservoir* prevReservoir,
                            device PathTracerReservoir* currentReservoir,
                            uint2 pixelCoord,
                            uint frameWidth,
                            uint frameHeight) {
    constant PathTracerEmissiveLight* emissiveLights = emitters.lights;
    float3 throughput = float3(1.0);
    float3 radiance = float3(0.0);
    bool prevBounceWasDiffuse = false; // lobe-split MIS: was the previous continuation the diffuse lobe?
    // Balance-heuristic MIS: the solid-angle pdf (at the previous shading point, INCLUDING the diffuse
    // lobe-selection probability pDiffuse) of having sampled the continuation direction that reached the
    // current hit. Cosine-weighted diffuse gives p_bsdf(wi) = pDiffuse * cos(theta_out) / pi. Only the
    // diffuse lobe is next-event-sampled, so only its pdf enters the MIS weight; other lobes carry 0.
    float prevDiffuseBsdfPdf = 0.0;
    // The raw cosine pdf cos(theta_out)/pi of the diffuse continuation (WITHOUT the lobe-selection factor).
    // This equals the environment-sampling pdf for the same direction, so a diffuse continuation that
    // misses into the background is MIS-combined with the environment NEE using this as p_env.
    float prevDiffuseCosinePdf = 0.0;
    float3 rayOrigin = origin;
    float3 rayDir = normalize(direction);
    outPrimaryNormal = float3(0.0);
    outPrimaryDistance = -1.0;
    outPrimaryPrevPosition = float3(0.0);
    // Demodulation albedo for the MetalFX denoiser. Neutral (diffuse 1, specular 0) for background / no
    // hit so the sky colour passes through unchanged.
    outPrimaryDiffuseAlbedo = float3(1.0);
    outPrimarySpecularAlbedo = float3(0.0);
    outPrimaryRoughness = 1.0;

    uint maxBounces = uniforms.accumulation.z;
    if (maxBounces == 0u) {
        maxBounces = 4u;
    }
    // Russian-roulette start bounce, configured via RendererPathTracerSettings and packed into
    // viewOptions.w by the host (0 falls back to the historical default of 2).
    uint russianRouletteStart = (uint)round(uniforms.viewOptions.w);
    if (russianRouletteStart == 0u) {
        russianRouletteStart = 2u;
    }

    // The `.bsdfOnly` diagnostic turns every light-sampling strategy off, the environment's included: a
    // continuation that escapes then has no partner and keeps its whole weight.
    bool bsdfOnlySampling = uniforms.acceleration.w == 0xFFFFFFFFu;
    bool envImportanceSampling = uniforms.samplingParams.z > 0.5 && !bsdfOnlySampling;
    for (uint bounce = 0u; bounce < maxBounces; ++bounce) {
        // The last vertex's continuation is never traced, so its light samples have no partner to share
        // their weight with: they take all of it, and the vertex picks no continuation.
        bool lastVertex = bounce + 1u >= maxBounces;
        // The camera ray sees what the raster camera draws; every later ray meets all geometry.
        PreviewHit hit = scene.closestHit(rayOrigin, rayDir, INFINITY, 0.0001, bounce == 0u);
        if (!hit.didHit) {
            // Background (analytic environment). A diffuse continuation that misses is the BSDF-sampling
            // partner of the environment NEE below; balance-MIS combine them. The camera ray (bounce 0) and
            // specular continuations have no env-NEE partner and keep full weight.
            float envMisWeight = 1.0;
            if (envImportanceSampling && prevBounceWasDiffuse && prevDiffuseCosinePdf > 0.0) {
                if (uniforms.samplingParams.x > 0.5) {
                    // Balance heuristic: w_bsdf = p_bsdf / (p_bsdf + p_env), both solid-angle. With
                    // portals p_env is the mixture's density for this escape from the last vertex.
                    float pEnv = pt_portal_count(uniforms) == 0u
                        ? prevDiffuseCosinePdf
                        : (1.0 - ptPortalSampleShare) * prevDiffuseCosinePdf
                            + ptPortalSampleShare * pt_portal_pdf(rayOrigin, rayDir, lights, uniforms);
                    float denom = prevDiffuseBsdfPdf + pEnv;
                    envMisWeight = denom > 1e-8 ? (prevDiffuseBsdfPdf / denom) : 1.0;
                } else {
                    // Binary lobe-split: environment NEE owns the diffuse env term; suppress the BSDF miss.
                    envMisWeight = 0.0;
                }
            }
            // The camera ray shows the backdrop; anything after it gathers the environment *light*.
            float3 escaped = bounce == 0u ? preview_background(rayDir, uniforms, environment)
                                          : preview_environment_radiance(rayDir, uniforms, environment);
            radiance += throughput * envMisWeight * escaped;
            break;
        }

        bool isEmissive = hit.triangle.material.z > 0.5;
        bool lightingEnabled = hit.triangle.normalAndLighting.w > 0.5;
        PreviewMaterialSample material = preview_material_sample(
            hit, materialTextureAtlas, materialTextureRegions, materialTextureRegionCount, materialSampler,
            int(uniforms.cameraLens.w));

        if (bounce == 0u) {
            outPrimaryDistance = hit.distance;
            // Per-object motion: map the primary hit's current world position back to where that same
            // surface point sat last frame (identity delta → equals the hit position → camera-only motion).
            outPrimaryPrevPosition = pt_previous_world_position(hit.triangle, hit.position);
            if (isEmissive || !lightingEnabled) {
                outPrimaryNormal = normalize(hit.normal);
                // Emissive/unlit surfaces carry their colour directly — neutral albedo so the denoiser's
                // demodulation passes it through unchanged.
                outPrimaryDiffuseAlbedo = float3(1.0);
                outPrimarySpecularAlbedo = float3(0.0);
                outPrimaryRoughness = 1.0;
            } else {
                outPrimaryNormal = normalize(material.normal);
                // Noise-free base-lobe reflectance guides: use the transport's authored F0 and include
                // view Fresnel, as required by MetalFX specular demodulation. These primary-surface
                // guides still cannot describe radiance/motion behind transmission or in reflections.
                outPrimaryDiffuseAlbedo = material.baseColor * (1.0 - material.metallic);
                float3 guideF0 = mix(float3(0.08 * material.specularStrength),
                                    material.baseColor, material.metallic);
                float guideNdotV = max(dot(outPrimaryNormal, -rayDir), 1e-4);
                outPrimarySpecularAlbedo = fresnel_schlick(guideNdotV, guideF0);
                outPrimaryRoughness = material.roughness;
            }
        }

        // Emissive or unlit surfaces act as light sources / backdrops; terminate the path here. Emissive
        // surfaces are also sampled by NEE (P2), so a hit reached via a diffuse continuation is suppressed
        // to avoid double counting (matches the additive-emission path below). Non-emissive unlit backdrops
        // are not in the NEE list, so they are never suppressed; the camera ray (bounce 0) always counts.
        if (isEmissive || !lightingEnabled) {
            // A diffuse continuation that hits an emitter is the BSDF-sampling partner of the explicit
            // next-event estimate on that emitter; the two must be combined by MIS to avoid double counting.
            // The camera ray (bounce 0), specular continuations, non-emissive unlit backdrops, the
            // no-NEE-emitter-list case, and the `.bsdfOnly` diagnostic (NEE disabled) always keep full
            // emission (no NEE partner exists for them).
            uint emissiveCountForMis = uniforms.accumulation.w;
            uint risCandidatesForMis = uniforms.acceleration.w;
            // MIS applies only to the single-sample-NEE path (risCandidates == 0). ReSTIR (RIS, > 0) keeps
            // the binary lobe-split: its reservoir derivation assumes NEE takes the whole diffuse direct
            // term, so it fully suppresses this partner (see the RIS block below). BSDF-only (0xFFFFFFFF)
            // has no NEE and keeps full emission.
            bool singleSampleNee = emissiveCountForMis > 0u && risCandidatesForMis == 0u;
            bool restirNee = emissiveCountForMis > 0u && risCandidatesForMis > 0u &&
                             risCandidatesForMis != 0xFFFFFFFFu;

            float emissiveMisWeight = 1.0;
            if (isEmissive && prevBounceWasDiffuse) {
                if (restirNee) {
                    // Binary lobe-split for ReSTIR: NEE owns the diffuse direct-emissive term.
                    emissiveMisWeight = 0.0;
                } else if (singleSampleNee) {
                    bool balanceMis = uniforms.samplingParams.x > 0.5;
                    if (!balanceMis) {
                        // Binary lobe-split (legacy / probe A/B baseline): suppress the BSDF partner.
                        emissiveMisWeight = 0.0;
                    } else {
                        // Balance-heuristic MIS: the diffuse continuation is the light path's BSDF-sampling
                        // partner of the explicit NEE on this emitter — combine them (see the helper).
                        emissiveMisWeight = pt_emitter_bsdf_mis_weight(
                            preview_explicit_emission(hit.triangle),
                            hit.triangle.v0.xyz, hit.triangle.v1.xyz, hit.triangle.v2.xyz,
                            hit.position, rayOrigin, prevDiffuseBsdfPdf, uniforms.samplingParams.y);
                    }
                }
            }
            radiance += throughput * emissiveMisWeight * preview_unlit_surface_radiance(
                hit, rayDir, materialTextureAtlas, materialTextureRegions, materialTextureRegionCount,
                materialSampler, int(uniforms.cameraLens.w));
            break;
        }

        float3 normal = normalize(material.normal);
        float3 viewDir = -rayDir;
        float transmission = saturate(hit.triangle.transmission.x);
        // A thin translucent sheet's share sent through to its far side (`pt_diffuse_transmission`); its diffuse
        // reflection keeps the rest.
        float diffuseTransmission = pt_diffuse_transmission(hit.triangle) * (1.0 - material.metallic);
        // Seed must vary per sample, otherwise the lobe choice and Russian roulette below are frozen
        // per pixel across samples and that Monte Carlo dimension never converges.
        uint vertexSeed = pixelSeed * 9781u + sampleIndex * 26699u + bounce * 6151u + 17u;

        // NEE mode for this vertex (also reused by the explicit light sampling below). A reflective
        // surface that carries emission is *also* in the NEE emitter list (packEmissiveLights includes any
        // radiant surface, not just those flagged `isEmissive`), so its self-emission reached via a diffuse
        // continuation is the BSDF-sampling partner of that NEE sample and must be MIS-combined too.
        uint neeEmissiveCount = uniforms.accumulation.w;
        uint neeRisCandidates = uniforms.acceleration.w;
        bool singleSampleNeeVertex = neeEmissiveCount > 0u && neeRisCandidates == 0u;
        bool restirNeeVertex = neeEmissiveCount > 0u && neeRisCandidates > 0u &&
                               neeRisCandidates != 0xFFFFFFFFu;

        // Surface self-emission, then analytic direct lighting (with shadow rays). The transmissive
        // fraction passes through instead of reflecting, so scale reflected direct light by
        // (1 - transmission); the transmitted radiance arrives via the continuation ray below.
        // Emission reached via a diffuse continuation is combined with its NEE partner (balance heuristic)
        // or suppressed (binary lobe-split / ReSTIR). The camera ray (bounce 0) and specular continuations
        // keep full emission (no NEE partner exists for them).
        float selfEmissionMisWeight = 1.0;
        if (prevBounceWasDiffuse) {
            if (restirNeeVertex) {
                selfEmissionMisWeight = 0.0; // binary lobe-split (ReSTIR owns the diffuse direct term)
            } else if (singleSampleNeeVertex) {
                selfEmissionMisWeight = (uniforms.samplingParams.x > 0.5)
                    ? pt_emitter_bsdf_mis_weight(
                        preview_explicit_emission(hit.triangle),
                        hit.triangle.v0.xyz, hit.triangle.v1.xyz, hit.triangle.v2.xyz,
                        hit.position, rayOrigin, prevDiffuseBsdfPdf, uniforms.samplingParams.y)
                    : 0.0; // binary lobe-split
            }
        }
        radiance += throughput * material.emission * selfEmissionMisWeight;
        radiance += throughput * (1.0 - transmission) * preview_direct_lighting(
            hit,
            material.baseColor, material.roughness, material.metallic, material.specularStrength,
            material.clearcoat, material.clearcoatRoughness,
            material.sheen, material.sheenTint, material.sheenRoughness,
            material.anisotropy, material.anisotropyRotation,
            material.normal, viewDir, true,
            scene, lights, uniforms,
            materialTextureAtlas, materialTextureRegions, materialTextureRegionCount, materialSampler,
            sampleIndex, vertexSeed, uniforms.frameSlice.w == 1u);

        // Ambient light: a uniform fill (aggregated ambient-light nodes + environment ambient, packed
        // into uniforms.ambient by the host). Raster and the CPU path tracer both apply it as a flat
        // diffuse term; the GPU path tracer previously dropped it, so ambient lights had no effect in RT.
        // Diffuse albedo only — metals reflect ambient specularly, not diffusely — and only the
        // non-transmitted fraction, exactly like the direct term above: the fill is the diffuse lobe's
        // stand-in for unseen indirect light, and a transmissive surface has (1 − transmission) of that
        // lobe. Unscaled, a clear glass sphere collected the full white-albedo fill at every interface
        // a path crossed and rendered as a milky opaque ball.
        radiance += throughput * material.baseColor * (1.0 - material.metallic) * (1.0 - transmission)
            * uniforms.ambient.rgb * material.ambientOcclusion;

        // Next-event estimation (P2): explicitly sample the emissive geometry for the diffuse lobe, so
        // diffuse surfaces lit by small emitters converge without waiting for a continuation ray to hit
        // them. Specular emissive reflections stay with the continuation ray; the diffuse continuation's
        // emission is suppressed above to avoid double counting (lobe-split MIS).
        uint emissiveCount = neeEmissiveCount;
        uint risCandidates = neeRisCandidates; // 0 -> single-sample NEE; 0xFFFFFFFF -> BSDF-only (no NEE)
        bool bsdfOnly = risCandidates == 0xFFFFFFFFu;
        // The surface's lobes, shared by the light samples below and the continuation: NEE estimates the
        // diffuse reflection the continuation would otherwise carry, with the same BRDF and, for balance MIS,
        // the continuation's density p_bsdf = pDiffuse * cos / pi.
        PathTracerLobes lobes = pt_surface_lobes(material, normal, viewDir, transmission, diffuseTransmission);
        float3 diffuseBRDF = lobes.diffuseReflectance * (1.0 / 3.14159265);
        bool balanceMisEnabled = uniforms.samplingParams.x > 0.5;
        float pDiffuseSelect = lobes.pDiffuse;
        if (emissiveCount > 0u && risCandidates > 0u && !bsdfOnly) {
            // ReSTIR DI (RIS): stream `risCandidates` emissive samples and resample one with probability
            // proportional to its unshadowed contribution (weighted reservoir sampling), then shade the
            // winner with a single shadow ray. Unbiased — only the variance drops. The diffuse
            // BSDF->emissive-hit partner is fully suppressed under RIS (NEE takes the whole diffuse term).
            float wSum = 0.0;
            float selectedTarget = 0.0;             // p̂(X) = luminance(f(X))
            float3 selectedWi = float3(0.0);
            float selectedDist = 0.0;
            uint selectedLight = 0u;                // selected emitter + barycentric params (for the reservoir)
            float selectedSu = 0.0, selectedB1 = 0.0;
            for (uint c = 0u; c < risCandidates; ++c) {
                uint cseed = vertexSeed * 9176u + c * 2654435761u + 13u;
                // O(1) power-proportional selection via the Walker alias table (variance-identical to the
                // O(n) CDF scan; scales to many-emitter scenes).
                float2 aliasXi = preview_hash2(cseed * 2246822539u + 31u);
                uint li = pt_sample_emitter_alias(emissiveLights, emissiveCount, aliasXi.x, aliasXi.y);
                PathTracerEmissiveLight light = emissiveLights[li];
                float selectionPdf = max(light.v1.w, 1e-8);
                float2 bu = preview_hash2(cseed * 2654435789u + 37u);
                float su = sqrt(bu.x);
                float b1 = bu.y * su;
                float3 lightPoint = pt_emitter_point(light, su, b1);
                float3 toLight = lightPoint - hit.position;
                float dist2 = max(dot(toLight, toLight), 1e-8);
                float dist = sqrt(dist2);
                float3 wi = toLight / dist;
                float cosSurface = dot(normal, wi);
                if (cosSurface <= 1e-4) { continue; }
                float3 lightNormal = normalize(cross(light.v1.xyz - light.v0.xyz, light.v2.xyz - light.v0.xyz));
                float cosLight = abs(dot(lightNormal, wi));
                if (cosLight <= 1e-4) { continue; }
                float area = max(light.emissionAndArea.w, 1e-8);
                float sourcePdf = selectionPdf * dist2 / (cosLight * area); // q(x), solid angle
                // p̂(x): the unshadowed contribution with the emitter's constant radiance.
                float target = preview_luminance(diffuseBRDF * cosSurface * light.emissionAndArea.rgb);
                if (target <= 0.0) { continue; }
                float w = target / max(sourcePdf, 1e-8);
                wSum += w;
                if (preview_hash_unit(cseed * 2654435761u + 7u) * wSum < w) { // replace with prob w/wSum
                    selectedTarget = target;
                    selectedWi = wi;
                    selectedDist = dist;
                    selectedLight = li;
                    selectedSu = su;
                    selectedB1 = b1;
                }
            }
            // The current RIS reservoir's resampling-weight contribution to a combine is exactly its wSum;
            // M = candidate count. Temporal reuse folds in the previous frame's reservoir below.
            float reservoirM = float(risCandidates);
            float reservoirState = uniforms.ambient.w; // 0 inactive, 1 write-only (first frame), 2 read+write

            // Temporal reuse — primary hit only (the reservoir is screen-space, indexed by pixel). Reproject
            // this hit into the previous frame, read that reservoir, re-evaluate its sample's target pdf at
            // THIS shading point (so reuse stays correct), and WRS-combine. M is capped to bound history.
            // `centerPixel` (the reprojected previous-frame pixel of this hit) also anchors spatial reuse.
            int centerPixel = -1;
            if (bounce == 0u && reservoirState > 1.5 && selectedTarget > 0.0) {
                float4 prevClip = uniforms.previousViewProjection * float4(hit.position, 1.0);
                if (prevClip.w > 1e-6) {
                    float2 pndc = prevClip.xy / prevClip.w;
                    // Map the reprojected position to a pixel with floor(), NOT round(): the camera ray is
                    // jittered (sample = tid + 0.5 + jitter), so the back-projected position is
                    // (prevPixel + 0.5 + jitter) and floor() recovers prevPixel for jitter in [-0.5, 0.5);
                    // round() would land on prevPixel+1 whenever jitter >= 0, reading a neighbour's reservoir
                    // (~half the frames) and biasing the temporal estimate.
                    int px = int(floor((pndc.x * 0.5 + 0.5) * float(frameWidth)));
                    int py = int(floor((0.5 - pndc.y * 0.5) * float(frameHeight)));
                    if (px >= 0 && px < int(frameWidth) && py >= 0 && py < int(frameHeight)) {
                        centerPixel = py * int(frameWidth) + px;
                        PathTracerReservoir prev = prevReservoir[uint(centerPixel)];
                        float prevM = min(prev.sample.w, 20.0); // M cap bounds temporal history length
                        PathTracerReuseSample ev = pt_evaluate_reuse_sample(
                            prev, emissiveLights, emissiveCount, hit.position, normal, diffuseBRDF);
                        if (ev.valid && prevM > 0.0) {
                            float prevContribution = ev.target * prev.weight.x * prevM;
                            wSum += prevContribution;
                            reservoirM += prevM;
                            if (preview_hash_unit(vertexSeed * 40543u + 101u) * wSum < prevContribution) {
                                selectedTarget = ev.target;
                                selectedWi = ev.wi; selectedDist = ev.dist;
                                selectedLight = ev.light; selectedSu = ev.su; selectedB1 = ev.b1;
                            }
                        }
                    }
                }
            }

            // Spatial reuse (Increment 3) — primary hit only. Merge a small deterministic neighbour set from
            // the PREVIOUS frame's reservoir buffer (fully written last frame → no in-kernel race, and it
            // keeps the single-megakernel invariant: no separate wavefront pass). Each neighbour is gated by a
            // depth/normal validity check against its store-time geometry (rejecting taps across geometry
            // edges), then re-evaluated + WRS-combined at THIS shading point. Combination is the
            // biased-but-clamped variant (M-normalised, no per-sample MIS `Z`): a small, bounded residual bias
            // in exchange for a stable, cheap combine on the existing reservoir layout — see the GI doc's
            // Increment-3 note for the tradeoff. Anchored at `centerPixel` (this hit's previous-frame pixel).
            bool spatialReuse = uniforms.restirReuse.x > 0.5;
            if (bounce == 0u && reservoirState > 1.5 && spatialReuse && centerPixel >= 0 && selectedTarget > 0.0) {
                uint tapCount = uint(max(uniforms.restirReuse.y, 0.0));
                float radius = max(uniforms.restirReuse.z, 1.0);
                int cx = centerPixel % int(frameWidth);
                int cy = centerPixel / int(frameWidth);
                float centerDepth = hit.distance; // primary-hit distance (view-depth proxy)
                for (uint t = 0u; t < tapCount; ++t) {
                    // Deterministic per-pixel disk offset (fixed seed → identical image). Concentric-ish:
                    // sqrt(u) radius keeps taps from clustering at the centre.
                    uint tseed = vertexSeed * 2246822519u + t * 3266489917u + 71u;
                    float2 xi = preview_hash2(tseed);
                    float r = sqrt(xi.x) * radius;
                    float ang = xi.y * 6.28318530718;
                    int nx = cx + int(round(cos(ang) * r));
                    int ny = cy + int(round(sin(ang) * r));
                    if (nx == cx && ny == cy) { continue; }
                    if (nx < 0 || nx >= int(frameWidth) || ny < 0 || ny >= int(frameHeight)) { continue; }
                    PathTracerReservoir nb = prevReservoir[uint(ny) * frameWidth + uint(nx)];
                    if (nb.weight.z <= 0.5) { continue; }
                    // Geometry validity: reject across a normal or depth discontinuity (standard practice —
                    // avoids combining reservoirs from different surfaces, the main source of spatial bias).
                    float3 nbNormal = nb.geometry.xyz;
                    float nbDepth = nb.geometry.w;
                    if (dot(nbNormal, normal) < 0.906) { continue; }              // ~< 25° normal agreement
                    if (abs(nbDepth - centerDepth) > 0.1 * max(centerDepth, 1e-3)) { continue; } // 10% depth
                    float nbM = min(nb.sample.w, 20.0);
                    PathTracerReuseSample ev = pt_evaluate_reuse_sample(
                        nb, emissiveLights, emissiveCount, hit.position, normal, diffuseBRDF);
                    if (!ev.valid || nbM <= 0.0) { continue; }
                    float contribution = ev.target * nb.weight.x * nbM;
                    wSum += contribution;
                    reservoirM += nbM;
                    if (preview_hash_unit(tseed * 2654435761u + 97u) * wSum < contribution) {
                        selectedTarget = ev.target;
                        selectedWi = ev.wi; selectedDist = ev.dist;
                        selectedLight = ev.light; selectedSu = ev.su; selectedB1 = ev.b1;
                    }
                }
            }

            // Unbiased contribution weight W = (wSum / M) / p̂(selected); shade with one shadow ray. The
            // target p̂ uses each emitter's constant radiance (cheap, positive wherever it emits); the winner
            // is shaded with what it really sends from its point, emission texture included, which RIS
            // allows: f(Y) · W stays unbiased for any target that covers f.
            float reservoirW = 0.0;
            if (wSum > 0.0 && selectedTarget > 0.0) {
                reservoirW = (wSum / reservoirM) / selectedTarget;
                PathTracerEmitterShadowRay shadow = pt_emitter_shadow_ray(
                    hit, pt_emitter_point(emissiveLights[selectedLight], selectedSu, selectedB1));
                if (scene.visibility(shadow.origin, normal, shadow.direction, shadow.maxDistance) > 0.5) {
                    float3 emitted = pt_emitter_radiance(emitters, selectedLight, selectedSu, selectedB1,
                        hit.position, materialTextureAtlas, materialTextureRegions, materialTextureRegionCount,
                        materialSampler, int(uniforms.cameraLens.w));
                    float selectedCos = max(dot(normal, selectedWi), 0.0);
                    radiance += throughput * diffuseBRDF * selectedCos * emitted * reservoirW;
                }
            }

            // Persist this pixel's reservoir for next frame (primary hit only).
            if (bounce == 0u && reservoirState > 0.5) {
                PathTracerReservoir outReservoir;
                outReservoir.sample = float4(float(selectedLight), selectedSu, selectedB1, reservoirM);
                outReservoir.weight = float4(reservoirW, selectedTarget, selectedTarget > 0.0 ? 1.0 : 0.0, 0.0);
                // Store-time geometry for next frame's spatial-reuse validity guard (normal + primary depth).
                outReservoir.geometry = float4(normal, hit.distance);
                currentReservoir[pixelCoord.y * frameWidth + pixelCoord.x] = outReservoir;
            }
        } else if (emissiveCount > 0u && risCandidates == 0u) {
            // Emitter selection. Default: O(1) power-weighted Walker alias table (variance-identical to the
            // O(n) CDF scan in v0.w, retained as a documented fallback), so brighter/larger emitters are
            // chosen more often and selection scales to many-emitter scenes. The `samplingParams.w`
            // diagnostic forces UNIFORM selection (test-only A/B baseline for the importance-sampling win).
            bool uniformSelection = uniforms.samplingParams.w > 0.5;
            float2 aliasXi = preview_hash2(vertexSeed * 2246822539u + 31u);
            uint li;
            float selectionPdfChosen;
            if (uniformSelection) {
                li = min((uint)(aliasXi.x * (float)emissiveCount), emissiveCount - 1u);
                selectionPdfChosen = 1.0 / (float)emissiveCount;
            } else {
                li = pt_sample_emitter_alias(emissiveLights, emissiveCount, aliasXi.x, aliasXi.y);
                selectionPdfChosen = max(emissiveLights[li].v1.w, 1e-8);
            }
            PathTracerEmissiveLight light = emissiveLights[li];
            float2 bu = preview_hash2(vertexSeed * 2654435789u + 37u);
            float su = sqrt(bu.x);
            float b1 = bu.y * su;
            float3 lightPoint = pt_emitter_point(light, su, b1);
            float3 toLight = lightPoint - hit.position;
            float dist2 = max(dot(toLight, toLight), 1e-8);
            float dist = sqrt(dist2);
            float3 wi = toLight / dist;
            float cosSurface = dot(normal, wi);
            float3 lightNormal = normalize(cross(light.v1.xyz - light.v0.xyz, light.v2.xyz - light.v0.xyz));
            float cosLight = abs(dot(lightNormal, wi)); // two-sided emission
            float area = max(light.emissionAndArea.w, 1e-8);
            PathTracerEmitterShadowRay shadow = pt_emitter_shadow_ray(hit, lightPoint);
            if (cosSurface > 1e-4 && cosLight > 1e-4 &&
                scene.visibility(shadow.origin, normal, shadow.direction, shadow.maxDistance) > 0.5) {
                // Area sampling -> solid-angle pdf: selectionPdf * dist^2 / (cosLight * area).
                float pdfLight = selectionPdfChosen * dist2 / (cosLight * area);
                // MIS weight for this NEE sample. Balance heuristic: w_nee = p_light / (p_light + p_bsdf),
                // where p_bsdf is the diffuse BSDF-sampling pdf for the same direction (cosine lobe scaled
                // by the diffuse lobe-selection probability), both in the solid-angle measure. Binary
                // lobe-split (legacy): NEE takes the whole term (w_nee = 1) and the BSDF partner is
                // suppressed at the emissive hit — provably unbiased, matches RIS.
                float neeMisWeight = 1.0;
                if (balanceMisEnabled && !lastVertex) {
                    float pBsdf = pDiffuseSelect * cosSurface * (1.0 / 3.14159265);
                    float denom = pdfLight + pBsdf;
                    neeMisWeight = denom > 1e-8 ? (pdfLight / denom) : 1.0;
                }
                float3 emitted = pt_emitter_radiance(emitters, li, su, b1, hit.position,
                    materialTextureAtlas, materialTextureRegions, materialTextureRegionCount, materialSampler,
                    int(uniforms.cameraLens.w));
                radiance += throughput * neeMisWeight * diffuseBRDF * cosSurface * emitted / max(pdfLight, 1e-6);
            }
        }

        // Environment next-event estimation: explicitly sample the analytic background for the diffuse lobe
        // (cosine-importance-sampled — the right strategy for the smooth gradient environment; see
        // pt_sample_environment_direction). MIS-combined with the background-miss BSDF partner above so the
        // two are not double counted. Skipped for the BSDF-only diagnostic (no NEE).
        if (envImportanceSampling && !bsdfOnly) {
            float3 envOrigin = hit.frontFacing ? hit.shadingPosition : hit.position;
            float pdfEnv = 0.0;
            float3 wiEnv = pt_sample_environment_direction(normal, sampleIndex, vertexSeed * 6151u + 71u, pdfEnv);
            if (pt_portal_count(uniforms) > 0u) {
                // One-sample mixture: aim through a portal or keep the cosine direction, then weigh by
                // the mixture's density either way.
                if (preview_hash_unit(vertexSeed * 7919u + 13u) < ptPortalSampleShare) {
                    float3 xi = float3(preview_hash_unit(vertexSeed * 104729u + 7u),
                                       preview_hash_unit(vertexSeed * 1299709u + 11u),
                                       preview_hash_unit(vertexSeed * 15485863u + 17u));
                    wiEnv = pt_sample_portal_direction(envOrigin, lights, uniforms, xi);
                }
                pdfEnv = pt_environment_pdf(envOrigin, normal, wiEnv, lights, uniforms);
            }
            float cosEnv = dot(normal, wiEnv);
            if (cosEnv > 1e-4 && pdfEnv > 1e-6 &&
                scene.visibility(envOrigin, normal, wiEnv, 1e16) > 0.5) {
                float3 envRadiance = preview_environment_radiance(wiEnv, uniforms, environment);
                // Balance MIS: w_env = p_env / (p_env + p_bsdf), p_bsdf = pDiffuseSelect * p_env for the
                // sampled direction (both solid-angle). Binary lobe-split takes the full env term (w = 1)
                // and the background-miss partner is suppressed (envImportanceSampling gates that path too).
                float envNeeMisWeight = 1.0;
                if (balanceMisEnabled && !lastVertex) {
                    float pBsdfEnv = pDiffuseSelect * cosEnv * (1.0 / 3.14159265);
                    float denom = pdfEnv + pBsdfEnv;
                    envNeeMisWeight = denom > 1e-8 ? (pdfEnv / denom) : 1.0;
                }
                radiance += throughput * envNeeMisWeight * diffuseBRDF * cosEnv * envRadiance / pdfEnv;
            }
        }

        if (lastVertex) {
            break;
        }

        // Russian roulette: unbiased termination of low-throughput paths.
        if (bounce >= russianRouletteStart) {
            float survive = clamp(max(throughput.x, max(throughput.y, throughput.z)), 0.05, 0.95);
            if (preview_hash_unit(vertexSeed * 2654435761u + 1u) > survive) {
                break;
            }
            throughput /= survive;
        }

        // Pick ONE continuation lobe by the selection weights `pt_surface_lobes` gives (they only decide
        // variance) and weight it by its physical share over that probability. Specular is GGX VNDF
        // importance-sampled (P1); diffuse is cosine-sampled.
        if (lobes.pDiffuse + lobes.pSpecular + lobes.pClearcoat + lobes.pDiffuseTransmit + lobes.pTransmit <= 0.0) {
            break; // fully absorbed
        }
        float NdotV = max(dot(normal, viewDir), 1e-4);
        float3 F0 = mix(float3(0.08 * material.specularStrength), material.baseColor, material.metallic);
        float baseAtten = lobes.baseAtten;
        float pDiffuse = lobes.pDiffuse;
        float pSpecular = lobes.pSpecular;
        float pClearcoat = lobes.pClearcoat;
        float pDiffuseTransmit = lobes.pDiffuseTransmit;

        float lobeXi = preview_hash_unit(vertexSeed * 40503u + 7u);
        float3 nextDir;
        float3 nextOrigin;
        float surfaceBias = 0.001;
        // Continuations leave the *geometric* surface: offsets go along the face normal, not the
        // shading normal, which can lean far enough from the face at grazing angles to push the next
        // origin through the triangle it just hit.
        float3 geometricNormal = hit.geometricNormal;
        // Rays that leave toward the outside of a front-facing hit start on the smooth surface the
        // vertex normals describe (`shadingPosition`), not on the facet: on a coarse smooth-shaded
        // mesh a direction the shading normal admits can lie below the facet's plane, and from the
        // facet it would be swallowed by the neighbouring facet — the shadow terminator, which drew
        // hard dark wedges on the benchmark's 4×8 sphere while the raster viewport shaded it smoothly.
        // Back-face hits and rays entering a medium keep the true position: the smooth surface bulges
        // outward, and an interior ray must not be teleported across the wall.
        float3 exteriorOrigin = hit.frontFacing ? hit.shadingPosition : hit.position;
        prevBounceWasDiffuse = (lobeXi < pDiffuse); // lobe-split MIS bookkeeping for the next vertex's emission

        // Balance-heuristic MIS bookkeeping: only the diffuse lobe is next-event-sampled (emitters + env),
        // so only a diffuse continuation has a light-sampling partner. Reset the carried pdfs; the diffuse
        // branch sets them to the chosen direction's solid-angle pdf.
        prevDiffuseBsdfPdf = 0.0;
        prevDiffuseCosinePdf = 0.0;

        if (lobeXi < pDiffuse) {
            // Cosine-weighted diffuse: BRDF*cos/pdf cancels to the albedo. Energy split — light reflected
            // by the specular Fresnel and by the clearcoat doesn't reach the diffuse substrate.
            nextDir = preview_cosine_weighted_hemisphere_direction(normal, sampleIndex, vertexSeed);
            // Directions between the facet's horizon and the shading normal's are kept: they leave from
            // the smooth surface, and whatever they hit — including this mesh's own neighbouring facet
            // — is what the smooth surface would see. Only a back-face origin still rejects them.
            if (dot(nextDir, hit.frontFacing ? normal : geometricNormal) <= 1e-4) {
                break; // below the surface: absorbed, not re-hit
            }
            nextOrigin = exteriorOrigin + geometricNormal * surfaceBias;
            throughput *= lobes.diffuseReflectance / max(pDiffuse, 1e-4);
            // p_bsdf(nextDir) = pDiffuse * cos(theta_next) / pi; p_env(nextDir) = cos(theta_next) / pi (the
            // env NEE cosine-samples the same distribution). Both in the solid-angle measure — the partner
            // pdfs the next vertex's emissive hit / background miss use for their balance weights.
            float cosNext = max(dot(normal, nextDir), 0.0);
            prevDiffuseCosinePdf = cosNext * (1.0 / 3.14159265);
            prevDiffuseBsdfPdf = pDiffuse * prevDiffuseCosinePdf;
        } else if (lobeXi < pDiffuse + pSpecular) {
            // GGX microfacet reflection via VNDF importance sampling: sample a visible half-vector,
            // reflect the ray about it; the BRDF*cos/pdf weight reduces to F * G2(V,L) / G1(V).
            float alpha = pt_reflection_alpha(material.roughness);
            float3 specTangent = preview_perpendicular(normal);
            float3 specBitangent = normalize(cross(normal, specTangent));
            float3 Vt = float3(dot(viewDir, specTangent), dot(viewDir, specBitangent), dot(viewDir, normal));
            float2 microXi = preview_hash2(vertexSeed * 2246822519u + 13u);
            float3 Ht = pt_sample_ggx_vndf(Vt, alpha, microXi.x, microXi.y);
            float3 H = normalize(Ht.x * specTangent + Ht.y * specBitangent + Ht.z * normal);
            nextDir = reflect(rayDir, H);
            float NdotL = dot(normal, nextDir);
            if (NdotL <= 1e-4 || (!hit.frontFacing && dot(nextDir, geometricNormal) <= 1e-4)) {
                break; // reflected below the surface: this path sample contributes nothing further
            }
            float3 microFresnel = fresnel_schlick(max(dot(H, viewDir), 1e-4), F0);
            float specWeight = pt_ggx_g2(NdotV, NdotL, alpha) / max(pt_ggx_g1(NdotV, alpha), 1e-4);
            nextOrigin = exteriorOrigin + geometricNormal * surfaceBias;
            // The opaque base holds (1 - transmission) of what the clearcoat passes on.
            throughput *= microFresnel * specWeight * baseAtten * (1.0 - transmission) / max(pSpecular, 1e-4);
        } else if (lobeXi < pDiffuse + pSpecular + pClearcoat) {
            // Clearcoat GGX lobe: the same VNDF reflection as specular, but a clear-dielectric F0=0.04 and
            // the clearcoat roughness. It sits on top of the base, so it is not attenuated by baseAtten.
            float ccAlpha = pt_reflection_alpha(material.clearcoatRoughness);
            float3 ccTangent = preview_perpendicular(normal);
            float3 ccBitangent = normalize(cross(normal, ccTangent));
            float3 ccVt = float3(dot(viewDir, ccTangent), dot(viewDir, ccBitangent), dot(viewDir, normal));
            float2 ccXi = preview_hash2(vertexSeed * 3266489917u + 23u);
            float3 ccHt = pt_sample_ggx_vndf(ccVt, ccAlpha, ccXi.x, ccXi.y);
            float3 ccH = normalize(ccHt.x * ccTangent + ccHt.y * ccBitangent + ccHt.z * normal);
            nextDir = reflect(rayDir, ccH);
            float ccNdotL = dot(normal, nextDir);
            if (ccNdotL <= 1e-4) {
                break; // reflected below the surface
            }
            float ccFresnelMicro = fresnel_schlick(max(dot(ccH, viewDir), 1e-4), float3(0.04)).x * material.clearcoat;
            float ccWeight = pt_ggx_g2(NdotV, ccNdotL, ccAlpha) / max(pt_ggx_g1(NdotV, ccAlpha), 1e-4);
            nextOrigin = exteriorOrigin + geometricNormal * surfaceBias;
            throughput *= ccFresnelMicro * ccWeight / max(pClearcoat, 1e-4);
        } else if (lobeXi < pDiffuse + pSpecular + pClearcoat + pDiffuseTransmit) {
            // Diffuse transmission through a thin sheet: out of its far side, cosine-weighted round the
            // reversed normal, tinted by its colour (BTDF·cos/pdf cancels to it, as the diffuse lobe's does).
            // Light sampling covers only the near side, so this continuation has no partner and the next
            // vertex keeps its emission whole (`prevBounceWasDiffuse` stays false).
            nextDir = preview_cosine_weighted_hemisphere_direction(-normal, sampleIndex, vertexSeed);
            if (dot(nextDir, -geometricNormal) <= 1e-4) {
                break;
            }
            nextOrigin = hit.position - geometricNormal * surfaceBias;
            throughput *= lobes.diffuseTransmittance / max(pDiffuseTransmit, 1e-4);
        } else {
            // Rough dielectric (glass): a GGX microfacet normal sampled from the visible distribution
            // stands in for the surface normal, exact Fresnel at that microfacet picks reflection vs
            // refraction, and the microfacet weight G2/G1 is what remains after BSDF×cos/pdf cancels.
            // At roughness 0 the microfacet is the surface normal and this is the smooth dielectric:
            // the interaction is lossless, so only the lobe-selection probability and the tint remain.
            //
            // Entering vs leaving comes from the hit's winding, not from the normal: both hit normals
            // already face the ray, so `dot(rayDir, normal) < 0` was true at every interface and a path
            // leaving a solid refracted as if entering it again — exits bent the wrong way and total
            // internal reflection never happened.
            float ior = max(hit.triangle.transmission.y, 1.0001);
            bool entering = hit.frontFacing;
            float etaI = entering ? 1.0 : ior;
            float etaT = entering ? ior : 1.0;
            if (!entering) {
                // Leaving the volume: the segment just travelled inside it was `hit.distance` long (the
                // previous vertex was the entry or an internal reflection). Beer–Lambert with the
                // authored attenuation colour reached at `attenuationDistance` (the glTF volume
                // convention); an infinite/zero distance means a clear medium.
                float attenuationDistance = hit.triangle.transmission.w;
                if (attenuationDistance > 0.0 && isfinite(attenuationDistance)) {
                    float3 attenuationColor = clamp(hit.triangle.attenuationAndSubsurface.rgb, float3(0.0), float3(1.0));
                    throughput *= pow(attenuationColor, float3(hit.distance / attenuationDistance));
                }
            }
            // `normal`/`geometricNormal` face the incident side, which is the orientation refract()
            // expects, so no flip is needed for the exit case.
            float3 n = normal;
            float3 ng = geometricNormal;

            // The engine's roughness is the GGX alpha directly (the raster BRDF uses the same mapping),
            // and `SurfaceProperties.minimumRoughness` floors every material at 0.04 so specular
            // highlights never alias. That floor is a reflection measure: a 0.04-wide lobe is invisible
            // in a highlight and a very visible frosting in a refraction of anything a few metres behind
            // the glass (one stripe of blur at 4 m). So the transmission lobe re-bases roughness on the
            // floor — authored-at-the-floor glass is perfectly smooth, and roughness above it frosts
            // continuously (0.22 → 0.19). Read from the triangle, not the clamped material sample (a
            // roughness texture on glass does not reach the transmission lobe).
            float authoredRoughness = hit.triangle.baseColorAndRoughness.w;
            float alphaT = max((authoredRoughness - 0.04) / 0.96, 0.002);
            float3 tTangent = preview_perpendicular(n);
            float3 tBitangent = normalize(cross(n, tTangent));
            float3 Vt = float3(dot(viewDir, tTangent), dot(viewDir, tBitangent), dot(viewDir, n));
            float2 dieXi2 = preview_hash2(vertexSeed * 3266489917u + 23u);
            float3 Ht = pt_sample_ggx_vndf(Vt, alphaT, dieXi2.x, dieXi2.y);
            float3 H = normalize(Ht.x * tTangent + Ht.y * tBitangent + Ht.z * n);
            float cosIH = clamp(dot(viewDir, H), 0.0, 1.0);
            float reflectance = pt_dielectric_fresnel(cosIH, etaI, etaT);
            float3 refracted = refract(rayDir, H, etaI / etaT);
            bool tir = dot(refracted, refracted) < 1e-6;
            float dieXi = preview_hash_unit(vertexSeed * 2654435789u + 19u);
            bool reflectPath = tir || dieXi < reflectance;
            nextDir = reflectPath ? reflect(rayDir, H) : normalize(refracted);
            float NdotL = dot(n, nextDir);
            // A microfacet reflection below the surface, or a refraction that stays on the incident side,
            // is a sample the microfacet model cannot use: absorbed, not re-hit.
            if (reflectPath ? (NdotL <= 1e-4 || dot(nextDir, ng) <= 1e-4)
                            : (NdotL >= -1e-4 || dot(nextDir, ng) >= -1e-4)) {
                break;
            }
            float NdotV = max(dot(n, viewDir), 1e-4);
            float microfacetWeight = pt_ggx_g2(NdotV, abs(NdotL), alphaT) / max(pt_ggx_g1(NdotV, alphaT), 1e-4);
            throughput *= microfacetWeight;
            if (reflectPath) {
                nextOrigin = exteriorOrigin + ng * surfaceBias;
            } else {
                nextOrigin = hit.position - ng * surfaceBias;
                if (entering) {
                    throughput *= max(material.baseColor, float3(0.02)); // approximate single-pass glass tint
                }
            }
            // The dielectric holds `transmission` of what the clearcoat passes on.
            throughput *= baseAtten * transmission / max(lobes.pTransmit, 1e-4);
        }

        if (dot(nextDir, nextDir) < 1e-6 ||
            max(throughput.x, max(throughput.y, throughput.z)) < 1e-4) {
            break;
        }
        rayOrigin = nextOrigin;
        rayDir = normalize(nextDir);
    }

    return radiance;
}

// Primary camera ray with optional thin-lens depth of field. `viewX`/`viewY` are the pixel's view-plane
// coordinates (already principal-point/aspect corrected); `sampleSeed` advances the lens sample across
// progressive samples (reusing the jitter seed so bokeh converges and stays deterministic under a fixed
// seed) and `pixelSeed` decorrelates the lens sample per pixel (Cranley-Patterson rotation).
//
// When `uniforms.cameraLens.x` (lens radius, world units) is 0 the result is EXACTLY the pinhole ray —
// origin = camera position, direction = the normalized view direction — with no depth-of-field arithmetic
// executed, so the default path is byte-identical. When it is > 0 the origin is jittered over the lens
// disk in the camera right/up basis and re-aimed through the point where the pinhole ray crosses the
// focus plane at `cameraLens.y` (focus distance) along the forward axis. Standard thin-lens: geometry on
// the focus plane stays sharp; nearer/farther geometry blurs, converging with samples.
static inline void pt_generate_primary_ray(constant PathTracerUniforms& uniforms,
                                    float viewX, float viewY,
                                    uint sampleSeed, uint pixelSeed,
                                    thread float3& outOrigin, thread float3& outDirection) {
    outOrigin = uniforms.cameraPosition.xyz;
    outDirection = pt_pinhole_ray_direction(uniforms, viewX, viewY);

    float lensRadius = uniforms.cameraLens.x;
    if (lensRadius > 0.0) {
        float focusDistance = uniforms.cameraLens.y;
        float2 rotation = preview_hash2(pixelSeed * 9781u + 6151u);
        float2 lensSample = float2(
            preview_fract(preview_halton(sampleSeed, 11u) + rotation.x),
            preview_fract(preview_halton(sampleSeed, 13u) + rotation.y)
        );
        float2 lensDisk = pt_concentric_sample_disk(lensSample) * lensRadius;
        float3 lensOffset = uniforms.cameraRight.xyz * lensDisk.x + uniforms.cameraUp.xyz * lensDisk.y;
        // Divide by the forward-axis cosine so a flat focal PLANE (not a focal sphere) stays sharp.
        float forwardCosine = dot(outDirection, uniforms.cameraForward.xyz);
        float focusT = focusDistance / max(forwardCosine, 1e-4);
        float3 focusPoint = outOrigin + outDirection * focusT;
        outOrigin += lensOffset;
        outDirection = normalize(focusPoint - outOrigin);
    }
}

// One progressive sample pass, shared by both backends: trace one path per pixel sample via
// `pt_trace_path` and blend it into the running accumulation. The only per-backend difference is the
// `Scene` query the kernel hands in.
template<typename Scene>
static inline void preview_accumulate_pixel(thread const Scene& scene,
                                     constant PathTracerLight* lights,
                                     PathTracerEmitters emitters,
                                     PathTracerEnvironment environment,
                                     constant PathTracerUniforms& uniforms,
                                     PathTracerTextureAtlas materialTextureAtlas,
                                     constant PathTracerTextureRegion* materialTextureRegions,
                                     sampler materialSampler,
                                     texture2d<float, access::read> previousAccumulation,
                                     texture2d<float, access::write> nextAccumulation,
                                     texture2d<float, access::write> attributes,
                                     texture2d<float, access::write> motion,
                                     texture2d<float, access::write> depth,
                                     texture2d<float, access::write> diffuseAlbedo,
                                     texture2d<float, access::write> specularAlbedo,
                                     texture2d<float, access::write> roughness,
                                     const device PathTracerReservoir* prevReservoir,
                                     device PathTracerReservoir* currentReservoir,
                                     uint2 tid,
                                     uint width,
                                     uint height) {
    // A sliced sample traces one share of the image's tiles per frame; the host has copied the rest of the
    // accumulation forward, so pixels outside this frame's slice keep what they had. Whole tiles leave
    // together (a threadgroup never spans two tiles), so the skipped work costs nothing.
    uint sliceCount = uniforms.frameSlice.y;
    if (sliceCount > 1u) {
        uint tileSide = max(uniforms.frameSlice.z, 1u);
        uint2 tile = tid / tileSide;
        // Tiles are scattered over the slices by a hash, so each frame refreshes tiles all over the image.
        if (((tile.x * 73856093u) ^ (tile.y * 19349663u)) % sliceCount != uniforms.frameSlice.x) {
            return;
        }
    }

    uint sampleIndex = uniforms.accumulation.x;       // accumulation blend weight (resets on camera move)
    uint frameIndex = uniforms.acceleration.z;          // free-running jitter + RNG seed (varies every frame)
    float2 pixel = float2(tid) + 0.5 + preview_pixel_jitter(frameIndex);
    float2 ndc = float2(pixel.x / uniforms.viewport.x, pixel.y / uniforms.viewport.y) * 2.0 - 1.0;
    ndc.y = -ndc.y;
    float viewX = (ndc.x + uniforms.principalPointAndCounts.x) * uniforms.viewport.z * uniforms.viewport.w;
    float viewY = (ndc.y + uniforms.principalPointAndCounts.y) * uniforms.viewport.z;
    // Pinhole ray when `cameraLens.x == 0` (byte-identical to the classic primary ray); thin-lens depth of
    // field otherwise. The lens sample reuses the jitter seed (`frameIndex`) so it converges deterministically
    // and is decorrelated per pixel by `pixelSeed`.
    float3 origin;
    float3 direction;
    pt_generate_primary_ray(uniforms, viewX, viewY, frameIndex, tid.x + tid.y * width, origin, direction);
    uint triangleCount = (uint)round(uniforms.principalPointAndCounts.z);
    uint materialTextureRegionCount = uniforms.accumulation.y;

    float3 hitNormal = float3(0.0);
    float hitDistance = -1.0;
    float3 hitPrevPosition = float3(0.0);
    float3 primaryDiffuseAlbedo = float3(1.0);
    float3 primarySpecularAlbedo = float3(0.0);
    float primaryRoughness = 1.0;
    float3 color;
    if (triangleCount == 0) {
        color = preview_background(direction, uniforms, environment);
    } else {
        color = pt_trace_path(
            origin, direction, scene, lights, emitters, environment, uniforms,
            materialTextureAtlas, materialTextureRegions, materialTextureRegionCount, materialSampler,
            frameIndex, tid.x + tid.y * width,
            hitNormal, hitDistance, hitPrevPosition, primaryDiffuseAlbedo, primarySpecularAlbedo, primaryRoughness,
            prevReservoir, currentReservoir, tid, width, height);
    }

    color = preview_apply_volumetric_medium(color, origin, direction, hitDistance, scene, lights, uniforms,
                                            frameIndex, tid.x + tid.y * width);
    color = preview_firefly_clamp(color, uniforms.viewOptions.x);

    float3 accumulatedColor = color;
    if (sampleIndex > 0u) {
        float previousWeight = float(sampleIndex);
        float3 previousColor = max(previousAccumulation.read(tid).rgb, float3(0.0));
        accumulatedColor = (previousColor * previousWeight + color) / (previousWeight + 1.0);
    }

    nextAccumulation.write(float4(accumulatedColor, 1.0), tid);
    attributes.write(float4(hitNormal, hitDistance), tid);

    // Motion-vector + depth AOVs for temporal reprojection / the MetalFX temporal denoised upscaler.
    // A surface hit reprojects its current world position through the current view-projection and its
    // PREVIOUS world position (per-object motion delta) through the previous view-projection, so the AOV
    // captures both camera AND object motion. The background reprojects the ray direction (sky
    // moves under camera rotation only), with no object motion.
    float2 motionVector;
    float deviceDepth;
    if (hitDistance >= 0.0) {
        float3 curPoint = origin + direction * hitDistance;
        preview_motion_and_depth(curPoint, hitPrevPosition, 1.0, uniforms, motionVector, deviceDepth);
    } else {
        preview_motion_and_depth(direction, direction, 0.0, uniforms, motionVector, deviceDepth);
    }
    motion.write(float4(motionVector, 0.0, 0.0), tid);
    depth.write(float4(deviceDepth, 0.0, 0.0, 0.0), tid);

    // Albedo AOVs for the MetalFX denoiser's demodulation (diffuse reflectance + view-dependent specular reflectance).
    diffuseAlbedo.write(float4(primaryDiffuseAlbedo, 1.0), tid);
    specularAlbedo.write(float4(primarySpecularAlbedo, 1.0), tid);
    roughness.write(float4(primaryRoughness, 0.0, 0.0, 0.0), tid);
}

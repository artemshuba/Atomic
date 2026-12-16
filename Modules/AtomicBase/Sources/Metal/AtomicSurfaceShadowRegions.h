#ifndef ATOMIC_SURFACE_SHADOW_REGIONS_H
#define ATOMIC_SURFACE_SHADOW_REGIONS_H

#include <metal_stdlib>
using namespace metal;

// Where cached surface shadows may be wrong after shadow casters moved (`SurfaceShadowRegions`). The forward pass
// shades by this measure and `surface_shadow_select` picks the texels to trace again by it, so the two agree.

// How much `[lower, upper]` must grow on every side for the ray from `origin` along unit `direction`,
// `reach` long, to touch it: zero or less when it already does. Per axis the ray lies within the grown
// slab for t in [(near - grow)/|d|, (far + grow)/|d|]; each pair of those intervals and [0, reach] must
// overlap.
static float surface_shadow_box_gap(float3 origin, float3 direction, float reach, float3 lower, float3 upper) {
    float3 magnitude = abs(direction);
    bool3 forward = direction >= 0.0;
    float3 nearSide = select(origin - upper, lower - origin, forward);
    float3 farSide = select(origin - lower, upper - origin, forward);
    float3 toEnd = nearSide - reach * magnitude;
    float gap = max(max(max(toEnd.x, toEnd.y), toEnd.z), max(max(-farSide.x, -farSide.y), -farSide.z));
    for (uint a = 0; a < 3; ++a) {
        for (uint b = 0; b < 3; ++b) {
            float sum = magnitude[a] + magnitude[b];
            if (a != b && sum > 1.0e-6) {
                gap = max(gap, (nearSide[a] * magnitude[b] - farSide[b] * magnitude[a]) / sum);
            }
        }
    }
    return gap;
}

// The share of the shadow maps over the cached surface shadows that one box `[lower, upper]` (a `SurfaceShadowRegions`
// box) asks for at `worldPos`, for a light `reach` away toward unit `toLight`: whole where a ray to it, widened by the
// light's penumbra (`cone`, the tangent of its half-angle), passes within `margin` of the box, falling to none over the
// margin beyond.
static float surface_shadow_box_share(float3 worldPos, float3 toLight, float reach, float cone, float margin,
                                      float3 lower, float3 upper) {
    float gap = surface_shadow_box_gap(worldPos, toLight, reach, lower, upper);
    float along = clamp(dot((lower + upper) * 0.5 - worldPos, toLight) + length(upper - lower) * 0.5, 0.0, reach);
    float allowed = margin + cone * along;
    return 1.0 - smoothstep(allowed, allowed + margin, gap);
}

#endif

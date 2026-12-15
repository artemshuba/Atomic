#pragma once
#include "../AtomicPanelSurface.h"

// Only the two tracing kernels specialize. Other clients of traversal (lightmaps,
// visibility queries) must remain ordinary functions with no specialization required.
#ifdef ATOMIC_PT_PANEL_VARIANTS
constant bool ptPanels [[function_constant(12)]];
#else
static constant bool ptPanels = false;
#endif

// Traced samples integrate the texture over jittered hits. Use the same linear atlas
// pages as the other path-traced maps, with neutral values while a tile is pending.
struct PTPanelMaps {
    PathTracerTextureAtlas atlas;
    constant PathTracerTextureRegion* regions;
    uint count;
    sampler smp;
    float2 slots;

    float3 fold(float2 uv, float) const {
        return preview_sample_texture(atlas,regions,count,smp,slots.x,uv,float3(.5,.5,.7));
    }
    float3 yarn(float2 uv, float2, float2) const {
        return preview_sample_texture(atlas,regions,count,smp,slots.y,uv,float3(.5));
    }
};

static inline PreviewMaterialSample pt_panel_material(PreviewHit hit, float3 view, float pixel,
                                                       PTPanelMaps maps) {
    // v0.w is negative only for shared panels. The three colour attributes use lanes
    // left free by the absence of light layers and PBR maps (setPanelCoordinates).
    const auto tri = hit.triangle;
    float3 a = tri.lightmapSlots.xyz, b = tri.lightLayerWeights.xyz, c = tri.textureFactors.xyz;
    float2 uv = hit.barycentric;
    float3 panel = a*(1.-uv.x-uv.y) + b*uv.x + c*uv.y;
    AtomicPanelPoint point = {float3(hit.uv,hit.lightmapUV.y-8.),panel,fract(hit.lightmapUV.x)};
    float3 ex = tri.v1.xyz-tri.v0.xyz, ey = tri.v2.xyz-tri.v0.xyz;
    float3 px = float3(tri.uv0uv1.zw-tri.uv0uv1.xy,tri.lightmapUV01.w-tri.lightmapUV01.y);
    float3 py = float3(tri.uv2AndTexture.xy-tri.uv0uv1.xy,tri.lightmapUV2AndCount.y-tri.lightmapUV01.y);
    // Difference along each edge over a small world-space footprint. A screen-space
    // derivative at a ray hit would cross silhouettes and unrelated surfaces.
    float sx = pixel/max(length(ex),1.e-7), sy = pixel/max(length(ey),1.e-7);
    float3 dx = ex*sx, dy = ey*sy, partX = px*sx, partY = py*sy;
    float3 panelX = (b-a)*sx, panelY = (c-a)*sy;
    float3 n = hit.normal;
    AtomicPanelFinish f;
    if (tri.v0.w == -1.) {
        AtomicPanelFrame frame = {n,view,pixel,dx,dy,partX,partY,panelX.xy,panelY.xy};
        f = atomic_woven_panel(point,frame,tri.baseColorAndRoughness,maps);
    } else {
        auto relief = atomic_hide_relief(point,pixel);
        AtomicPanelPoint x = {point.part+partX,point.panel+panelX,point.seed};
        AtomicPanelPoint y = {point.part+partY,point.panel+panelY,point.seed};
        float dhx = atomic_hide_relief(x,pixel).height-relief.height;
        float dhy = atomic_hide_relief(y,pixel).height-relief.height;
        float3 tx = cross(dy,n), ty = cross(n,dx);
        float det = dot(dx,tx);
        float3 slope = (dhx*tx+dhy*ty)*sign(det)/max(abs(det),1.e-14);
        f = atomic_tufted_panel(point,tri.baseColorAndRoughness.rgb,n,relief.crease,slope);
    }

    PreviewMaterialSample result = {};
    result.baseColor = f.baseColor;
    result.roughness = clamp(f.roughness,.04,1.);
    result.specularStrength = f.specular;
    result.clearcoat = f.clearcoat;
    result.clearcoatRoughness = clamp(f.clearcoatRoughness,.04,1.);
    result.ambientOcclusion = f.ambientOcclusion;
    result.normal = dot(f.normal,view) > 0. && dot(f.normal,hit.geometricNormal) > 0. ? f.normal : n;
    return result;
}

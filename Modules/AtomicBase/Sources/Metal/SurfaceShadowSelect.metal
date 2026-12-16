#include "ShaderCommon.h"
#include "AtomicSurfaceShadowRegions.h"

// Picks the surface-atlas texels a local update traces again (`SurfaceShadowTexelSelection`): those whose view of a
// light may have changed where casters moved, and for the sky also those of the rooms that see it through other
// openings.

// Mirrors `GPUSurfaceShadowSelection`.
struct SurfaceShadowSelection {
    float4 light;      // xyz = world position or unit direction toward the light, w = type (RTShadowLight)
    float4 params;     // x = box count, y = margin (m), z = a directional light's penumbra tangent, the radius of any
                       // other, or the sky's reach around a box (m), w = how far a directional light's rays go (m)
    float4 boxes[8];   // the lower and the upper corner of each box
    float4 grid;       // xy = world (x, z) of the room grid's origin, z = columns (0: no sky change), w = rows
    float4 gridParams; // x = cell size (m), y = world Y of the storey's floor, z = of its ceiling, w = lookup
                       // offset (m)
};

// Whether a moved caster may have changed what reaches `position` from the light.
static bool surface_shadow_near_moved(float3 position, constant SurfaceShadowSelection& selection) {
    uint count = min(uint(selection.params.x), 4u);
    float margin = selection.params.y;
    bool isSky = selection.light.w > 3.5;
    bool isDirectional = selection.light.w > 0.5 && selection.light.w < 1.5;
    float3 toLight = selection.light.xyz - (isDirectional ? float3(0.0) : position);
    float distance = max(length(toLight), 1.0e-3);
    float reach = isDirectional ? selection.params.w : distance;
    float cone = isDirectional ? selection.params.z : selection.params.z / distance;
    for (uint i = 0; i < count; ++i) {
        float3 lower = selection.boxes[2 * i].xyz;
        float3 upper = selection.boxes[2 * i + 1].xyz;
        if (isSky) {
            // Its rays go every way: whole within its reach of a box, none beyond.
            if (length(max(max(lower - position, position - upper), 0.0)) <= selection.params.z) return true;
        } else if (surface_shadow_box_share(position, toLight / distance, reach, cone, margin, lower, upper) > 0.0) {
            return true;
        }
    }
    return false;
}

// Whether the surface at `position` looks its room up in a cell that sees other openings than before: the lookup of
// `rt_sky_visibility`.
static bool surface_shadow_sees_other_openings(float3 position, float3 normal,
                                               constant SurfaceShadowSelection& selection,
                                               device const uchar* changedCells) {
    if (selection.grid.z < 0.5) return false;
    float3 lookup = position + normal * selection.gridParams.w;
    if (lookup.y < selection.gridParams.y || lookup.y > selection.gridParams.z) return false;
    float2 cell = floor((lookup.xz - selection.grid.xy) / max(selection.gridParams.x, 1.0e-3));
    if (any(cell < 0.0) || any(cell >= selection.grid.zw)) return false;
    return changedCells[uint(cell.y) * uint(selection.grid.z) + uint(cell.x)] != 0;
}

// Appends the picked texels' indices to `indices`, a SIMD group's together, and counts them in `count`.
kernel void surface_shadow_select(device const float4* texels [[buffer(0)]], // position, normal per texel
                                  constant SurfaceShadowSelection& selection [[buffer(1)]],
                                  device const uchar* changedCells [[buffer(2)]],
                                  device uint* indices [[buffer(3)]],
                                  device atomic_uint& count [[buffer(4)]],
                                  uint gid [[thread_position_in_grid]]) {
    float3 position = texels[2 * gid].xyz;
    uint isPicked = surface_shadow_near_moved(position, selection)
        || surface_shadow_sees_other_openings(position, texels[2 * gid + 1].xyz, selection, changedCells) ? 1u : 0u;
    uint picked = simd_sum(isPicked);
    if (picked == 0u) return;
    uint before = simd_prefix_exclusive_sum(isPicked);
    uint first = simd_is_first() ? atomic_fetch_add_explicit(&count, picked, memory_order_relaxed) : 0u;
    first = simd_broadcast_first(first);
    if (isPicked != 0u) indices[first + before] = gid;
}

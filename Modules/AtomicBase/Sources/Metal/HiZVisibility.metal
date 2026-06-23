#include <metal_stdlib>
using namespace metal;

// GPU Hi-Z visibility classification.
//
// One thread per candidate classifies it against the Hi-Z max-depth pyramid as visible / occluded /
// unknown. DIAGNOSTICS ONLY — nothing here skips a draw. Conservative by construction: it reads a
// 2x2 superset of the candidate's screen rect at a mip coarse enough that the rect spans <=2 texels
// per axis, and an object is `occluded` only if the farthest occluder depth over that superset is
// strictly nearer than the object's nearest depth (so it can never hide something actually visible).

// Layout must match the Swift structs in MetalHiZVisibilityPass.swift (all fields 4 bytes).
struct GPUVisibilityCandidate {
    uint renderItemIndex;
    uint objectIDLow;
    uint objectIDHigh;
    float minX;
    float minY;
    float maxX;
    float maxY;
    float nearestDepth;
    float depthBias;
    uint flags;            // bit 0: keep/unknown (do not classify)
};

struct GPUVisibilityResult {
    uint renderItemIndex;
    uint state;            // 0 unknown, 1 visible, 2 occludedCandidate
    uint mipLevel;
    float maxDepth;
    float margin;          // nearestDepth - maxDepth
};

struct GPUVisibilityUniforms {
    uint mip0Width;
    uint mip0Height;
    uint mipCount;
    uint candidateCount;
};

constant uint kVisibilityFlagKeep = 1u;
constant uint kVisibilityStateUnknown = 0u;
constant uint kVisibilityStateVisible = 1u;
constant uint kVisibilityStateOccluded = 2u;

kernel void hiz_visibility(texture2d<float, access::read> pyramid [[texture(0)]],
                           device const GPUVisibilityCandidate *candidates [[buffer(0)]],
                           device GPUVisibilityResult *results [[buffer(1)]],
                           device atomic_uint *counters [[buffer(2)]],   // [visible, occluded, unknown]
                           constant GPUVisibilityUniforms &uniforms [[buffer(3)]],
                           uint gid [[thread_position_in_grid]]) {
    if (gid >= uniforms.candidateCount) { return; }
    GPUVisibilityCandidate candidate = candidates[gid];

    GPUVisibilityResult result;
    result.renderItemIndex = candidate.renderItemIndex;

    // Candidates the CPU could not conservatively classify (near-plane / off-screen / not a trusted
    // depth writer) are kept as unknown.
    if ((candidate.flags & kVisibilityFlagKeep) != 0u) {
        result.state = kVisibilityStateUnknown;
        result.mipLevel = 0u;
        result.maxDepth = 1.0;
        result.margin = 0.0;
        results[gid] = result;
        atomic_fetch_add_explicit(&counters[2], 1u, memory_order_relaxed);
        return;
    }

    // Mip selection: coarsest level where the rect spans <=2 texels per axis (texel = 2^level pixels).
    float rectWidth = max(1.0, candidate.maxX - candidate.minX);
    float rectHeight = max(1.0, candidate.maxY - candidate.minY);
    float maxExtent = max(rectWidth, rectHeight);
    uint level = (uint)clamp(ceil(log2(maxExtent)), 0.0, (float)(uniforms.mipCount - 1));

    int levelWidth = max(1, (int)(uniforms.mip0Width >> level));
    int levelHeight = max(1, (int)(uniforms.mip0Height >> level));
    float invTexel = 1.0 / (float)(1u << level);
    int tx0 = clamp((int)floor(candidate.minX * invTexel), 0, levelWidth - 1);
    int ty0 = clamp((int)floor(candidate.minY * invTexel), 0, levelHeight - 1);
    int tx1 = min(tx0 + 1, levelWidth - 1);
    int ty1 = min(ty0 + 1, levelHeight - 1);

    // Over-coverage: max over the 2x2 superset. A superset can only raise maxDepth, never miss a far
    // texel, so it never over-culls.
    float maxDepth = 0.0;
    for (int y = ty0; y <= ty1; ++y) {
        for (int x = tx0; x <= tx1; ++x) {
            maxDepth = max(maxDepth, pyramid.read(uint2((uint)x, (uint)y), level).x);
        }
    }

    bool occluded = maxDepth < (candidate.nearestDepth - candidate.depthBias);
    result.state = occluded ? kVisibilityStateOccluded : kVisibilityStateVisible;
    result.mipLevel = level;
    result.maxDepth = maxDepth;
    result.margin = candidate.nearestDepth - maxDepth;
    results[gid] = result;
    atomic_fetch_add_explicit(&counters[occluded ? 1u : 0u], 1u, memory_order_relaxed);
}

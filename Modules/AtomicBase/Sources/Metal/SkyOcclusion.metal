// Sky occlusion's ranges (`MetalSkyOcclusionPass`): once per height map, for each tile of
// `skyOcclusionTileTexels` texels, the lowest caster top within the near reach, the highest within the rays'
// reach, and the highest along each of the eight slanted rays, all of it and past its first probe. The forward shader
// reads its tile once and knows a
// surface deep in a room (every tap of `sky_occlusion_visibility` and `sky_occlusion_covered` meets a roof) or out
// in the open (none meets anything) without the taps, and elsewhere skips every ray that meets nothing.
// `sky_occlusion_tile_ranges` takes each tile's own range, a texel beyond it included, since the taps filter
// between texels; `sky_occlusion_ray_ranges` sweeps the tile along each ray; `sky_occlusion_spread_ranges` spreads
// the own ranges over the tiles around, across in one pass and down in the next.
//
// The ranges texture holds five blocks of tiles side by side: the near and rays' ranges (x, y); the rays' highest
// tops, rays 0-3 and rays 4-7; the same past each ray's first probe.

#include "ShaderCommon.h"

struct SkyOcclusionRangeUniforms {
    float4 map;       // x = world height of the map's top plane (depth 0), y = metres the depth range spans,
                      // z = tiles the rays reach, w = tiles out to each ray's second probe
    uint4 spread;     // x = near reach, y = rays' reach (tiles), z = 0 spreads across, 1 down
};

/// Each tile's lowest (x) and highest (y) caster top, from its texels and the ring of texels round it. A texel
/// beyond the map counts as no height in the lowest, as the forward shader's lookups count it.
kernel void sky_occlusion_tile_ranges(constant SkyOcclusionRangeUniforms& U [[buffer(0)]],
                                      depth2d<float, access::read> heights [[texture(0)]],
                                      texture2d<float, access::write> tiles [[texture(1)]],
                                      uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= tiles.get_width() || gid.y >= tiles.get_height()) {
        return;
    }
    int2 size = int2(heights.get_width(), heights.get_height());
    int2 first = int2(gid * skyOcclusionTileTexels) - 1;
    float lowest = INFINITY;
    float highest = skyOcclusionNoHeight;
    for (int y = 0; y < int(skyOcclusionTileTexels) + 2; ++y) {
        for (int x = 0; x < int(skyOcclusionTileTexels) + 2; ++x) {
            int2 texel = first + int2(x, y);
            if (any(texel < int2(0)) || any(texel >= size)) {
                lowest = skyOcclusionNoHeight;
                continue;
            }
            float height = U.map.x - heights.read(uint2(texel)) * U.map.y;
            lowest = min(lowest, height);
            highest = max(highest, height);
        }
    }
    tiles.write(float4(lowest, highest, 0.0, 0.0), gid);
}

/// The highest own top of the tiles a tile covers when swept `from` ... `to` tiles along `across`: in half-tile steps,
/// with the tiles round each step, which hold the swept tile wherever it is between two steps.
static float sky_occlusion_swept_top(texture2d<float, access::read> own, uint2 tile, float2 across, float from,
                                     float to) {
    int2 size = int2(own.get_width(), own.get_height());
    int steps = int(ceil((to - from) * 2.0));
    float highest = skyOcclusionNoHeight;
    for (int step = 0; step <= steps; ++step) {
        float2 centre = float2(tile) + 0.5 + across * min(from + float(step) * 0.5, to);
        int2 base = int2(floor(centre));
        for (int y = -1; y <= 1; ++y) {
            for (int x = -1; x <= 1; ++x) {
                int2 neighbour = base + int2(x, y);
                if (all(neighbour >= int2(0)) && all(neighbour < size)) {
                    highest = max(highest, own.read(uint2(neighbour)).y);
                }
            }
        }
    }
    return highest;
}

/// The highest caster top each slanted ray of `sky_occlusion_visibility` may meet from anywhere in the tile, from
/// the tiles' own ranges: the tile swept along the ray to its reach in half-tile steps, with the tiles round each
/// step, so nothing the ray's taps filter is missed. Once from the tile, once from the ray's second probe on: a
/// surface by a wall finds the wall in its own tile, but its rays leaving the wall meet nothing past their first
/// probe.
kernel void sky_occlusion_ray_ranges(constant SkyOcclusionRangeUniforms& U [[buffer(0)]],
                                     texture2d<float, access::read> own [[texture(0)]],
                                     texture2d<float, access::write> ranges [[texture(1)]],
                                     uint2 gid [[thread_position_in_grid]]) {
    int2 size = int2(own.get_width(), own.get_height());
    if (int(gid.x) >= size.x || int(gid.y) >= size.y) {
        return;
    }
    float tops[8];
    float farTops[8];
    for (uint ray = 0; ray < 8; ++ray) {
        // The same directions as the shader's rays: x across the map, z down it.
        float angle = float(ray) * (pi / 4.0);
        float2 across = float2(cos(angle), sin(angle));
        farTops[ray] = sky_occlusion_swept_top(own, gid, across, U.map.w, U.map.z);
        tops[ray] = max(farTops[ray], sky_occlusion_swept_top(own, gid, across, 0.0, U.map.w));
    }
    uint width = uint(size.x);
    ranges.write(float4(tops[0], tops[1], tops[2], tops[3]), uint2(gid.x + width, gid.y));
    ranges.write(float4(tops[4], tops[5], tops[6], tops[7]), uint2(gid.x + width * 2, gid.y));
    ranges.write(float4(farTops[0], farTops[1], farTops[2], farTops[3]), uint2(gid.x + width * 3, gid.y));
    ranges.write(float4(farTops[4], farTops[5], farTops[6], farTops[7]), uint2(gid.x + width * 4, gid.y));
}

/// The lowest of the tiles within the near reach and the highest within the rays' reach, along one axis. A tile
/// beyond the grid lies beyond the map: no height.
kernel void sky_occlusion_spread_ranges(constant SkyOcclusionRangeUniforms& U [[buffer(0)]],
                                        texture2d<float, access::read> source [[texture(0)]],
                                        texture2d<float, access::write> destination [[texture(1)]],
                                        uint2 gid [[thread_position_in_grid]]) {
    int2 size = int2(source.get_width(), source.get_height());
    if (int(gid.x) >= size.x || int(gid.y) >= size.y) {
        return;
    }
    int2 step = U.spread.z == 0u ? int2(1, 0) : int2(0, 1);
    int nearReach = int(U.spread.x);
    int raysReach = int(U.spread.y);
    float2 range = source.read(gid).xy;
    for (int distance = 1; distance <= max(nearReach, raysReach); ++distance) {
        for (int side = -1; side <= 1; side += 2) {
            int2 tile = int2(gid) + step * distance * side;
            bool inside = all(tile >= int2(0)) && all(tile < size);
            float2 other = inside ? source.read(uint2(tile)).xy : float2(skyOcclusionNoHeight);
            if (distance <= nearReach) {
                range.x = min(range.x, other.x);
            }
            if (distance <= raysReach) {
                range.y = max(range.y, other.y);
            }
        }
    }
    destination.write(float4(range, 0.0, 0.0), gid);
}

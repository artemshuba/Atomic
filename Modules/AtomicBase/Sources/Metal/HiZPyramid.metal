#include <metal_stdlib>
using namespace metal;

// GPU Hi-Z depth pyramid.
//
// Atomic depth is 0 near / 1 far, and the pyramid stores the MAXIMUM (farthest) depth so the
// occlusion predicate `maxDepthInRect < candidateNearestDepth - bias` can only ever prove that an
// object is fully behind solid geometry. Every reduction therefore takes a max, and the edge handling
// is biased so a child texel never *under*-covers its parent footprint (which would drop a far texel
// and risk false-positive occlusion later).

// mip 0 from a single-sample depth texture.
kernel void hiz_init_depth(depth2d<float, access::read> src [[texture(0)]],
                           texture2d<float, access::write> dst [[texture(1)]],
                           uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= dst.get_width() || gid.y >= dst.get_height()) { return; }
    dst.write(float4(src.read(gid), 0.0, 0.0, 0.0), gid);
}

// mip 0 from a multisampled depth texture: the conservative resolve is the MAX over all samples, not
// `sample0` / Metal's default depth resolve (a nearer-than-real resolve would underestimate the
// pyramid depth and could later produce false-positive occlusion).
kernel void hiz_init_depth_ms(depth2d_ms<float, access::read> src [[texture(0)]],
                              texture2d<float, access::write> dst [[texture(1)]],
                              uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= dst.get_width() || gid.y >= dst.get_height()) { return; }
    uint sampleCount = src.get_num_samples();
    float farthest = 0.0;
    for (uint s = 0; s < sampleCount; ++s) {
        farthest = max(farthest, src.read(gid, s));
    }
    dst.write(float4(farthest, 0.0, 0.0, 0.0), gid);
}

// mip 0 from a single-channel color texture (e.g. an already-r32Float depth copy; also used by tests
// that need a CPU-writable source).
kernel void hiz_init_color(texture2d<float, access::read> src [[texture(0)]],
                           texture2d<float, access::write> dst [[texture(1)]],
                           uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= dst.get_width() || gid.y >= dst.get_height()) { return; }
    dst.write(float4(src.read(gid).x, 0.0, 0.0, 0.0), gid);
}

// Max-reduction of `parent` into the half-size `child`. Metal mip dimensions are floor(size/2), so an
// odd parent dimension leaves a dangling final row/column; the last child texel absorbs it (its
// footprint extends to the parent edge) so no far texel is ever dropped. Max over a superset only
// increases the stored value, which stays conservative.
kernel void hiz_reduce(texture2d<float, access::read> parent [[texture(0)]],
                       texture2d<float, access::write> child [[texture(1)]],
                       uint2 gid [[thread_position_in_grid]]) {
    uint cw = child.get_width(), ch = child.get_height();
    if (gid.x >= cw || gid.y >= ch) { return; }
    uint pw = parent.get_width(), ph = parent.get_height();
    uint2 base = gid * 2;
    uint xEnd = (gid.x + 1 == cw) ? (pw - 1) : min(base.x + 1, pw - 1);
    uint yEnd = (gid.y + 1 == ch) ? (ph - 1) : min(base.y + 1, ph - 1);
    float farthest = 0.0;
    for (uint y = base.y; y <= yEnd; ++y) {
        for (uint x = base.x; x <= xEnd; ++x) {
            farthest = max(farthest, parent.read(uint2(x, y)).x);
        }
    }
    child.write(float4(farthest, 0.0, 0.0, 0.0), gid);
}

#pragma once
#include <metal_stdlib>
using namespace metal;

// AO is optional. Reuse opaque scene alpha rather than adding an MRT and another full-frame
// read. The narrowest scene attachment is UNorm8. Reserve 40 codes for nearly achromatic
// shares and a 6x6x6 grid for tinted mixtures. Both endpoints are exact in each channel.
// Sample the code at the pixel centre, never filter codes across neighbouring surfaces.
static inline float encode_indirect_share(float3 share) {
    float lo = min(share.x, min(share.y, share.z));
    float hi = max(share.x, max(share.y, share.z));
    if (hi - lo < 1.0 / 39.0) {
        return round((hi + lo) * 19.5) / 255.0;
    }
    return (40.0 + dot(round(share * 5.0), float3(36, 6, 1))) / 255.0;
}

static inline float3 decode_indirect_share(float alpha) {
    uint code = uint(saturate(alpha) * 255.0 + 0.5);
    if (code < 40u) {
        return float3(float(code) / 39.0);
    }
    code -= 40u;
    return float3(code / 36u, (code / 6u) % 6u, code % 6u) * 0.2;
}

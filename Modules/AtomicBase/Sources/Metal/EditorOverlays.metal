#include "ShaderCommon.h"

// Editor/host viewport overlays, extracted from Shaders.metal: the ground grid, projected
// camera/light icons, the selection mask + fullscreen outline composite + downsample, and
// the feature-edge selection wire. These need only FrameUniforms (from ShaderCommon.h);
// their vertex/uniform structs are overlay-local.

struct ViewportGridVertex {
    float3 position;
    float4 color;
};

struct ViewportGridOut {
    float4 position [[position]];
    float4 color;
};

vertex ViewportGridOut v_viewport_grid(uint vertexID [[vertex_id]],
                                       const device ViewportGridVertex* vertices [[buffer(0)]],
                                       constant FrameUniforms& F [[buffer(1)]]) {
    ViewportGridVertex gridVertex = vertices[vertexID];
    ViewportGridOut out;
    out.position = F.viewProj * float4(gridVertex.position, 1.0);
    out.color = gridVertex.color;
    return out;
}

fragment float4 f_viewport_grid(ViewportGridOut in [[stage_in]]) {
    return in.color;
}

struct ViewportGridPlaneVertex {
    float3 position;
};

struct ViewportGridPlaneUniforms {
    float4 minorColorAlpha;
    float4 majorColorAlpha;
    float4 xAxisColorAlpha;
    float4 zAxisColorAlpha;
    float4 spacingAndLineWidths; // x=spacing, y=majorEvery, z=minor px, w=major px
    float4 axisAndFade; // x=axis px, y=fade start, z=fade end, w=reserved
};

struct ViewportGridPlaneOut {
    float4 position [[position]];
    float3 worldPosition;
};

vertex ViewportGridPlaneOut v_viewport_grid_plane(uint vertexID [[vertex_id]],
                                                  const device ViewportGridPlaneVertex* vertices [[buffer(0)]],
                                                  constant FrameUniforms& F [[buffer(1)]]) {
    ViewportGridPlaneVertex gridVertex = vertices[vertexID];
    ViewportGridPlaneOut out;
    out.position = F.viewProj * float4(gridVertex.position, 1.0);
    out.worldPosition = gridVertex.position;
    return out;
}

// Transparent helper grid for editor-style viewports. It does not write a physical ground depth
// contract; hosts that need the grid to disappear under floors/objects should use GridMaterial on
// an actual mesh instead.
fragment float4 f_viewport_grid_plane(ViewportGridPlaneOut in [[stage_in]],
                                      constant FrameUniforms& F [[buffer(0)]],
                                      constant ViewportGridPlaneUniforms& G [[buffer(1)]]) {
    float spacing = max(G.spacingAndLineWidths.x, 1e-4);
    float majorEvery = max(G.spacingAndLineWidths.y, 1.0);
    float2 world = in.worldPosition.xz;

    float minor = grid_line_alpha(world / spacing, G.spacingAndLineWidths.z) * G.minorColorAlpha.a;
    float major = grid_line_alpha(world / (spacing * majorEvery), G.spacingAndLineWidths.w) * G.majorColorAlpha.a;
    float xAxis = grid_axis_alpha(world.y, G.axisAndFade.x) * G.xAxisColorAlpha.a;
    float zAxis = grid_axis_alpha(world.x, G.axisAndFade.x) * G.zAxisColorAlpha.a;

    float4 gridSample = grid_layered_color_alpha(minor,
                                                 major,
                                                 xAxis,
                                                 zAxis,
                                                 G.minorColorAlpha,
                                                 G.majorColorAlpha,
                                                 G.xAxisColorAlpha,
                                                 G.zAxisColorAlpha);

    if (G.axisAndFade.z > G.axisAndFade.y) {
        float cameraDistance = length(in.worldPosition - F.cameraPositionAndTime.xyz);
        gridSample.a *= 1.0 - smoothstep(G.axisAndFade.y, G.axisAndFade.z, cameraDistance);
    }

    if (gridSample.a <= 0.001) {
        discard_fragment();
    }
    return gridSample;
}

struct ViewportIconVertex {
    float2 position;
    float4 color;
};

struct ViewportIconOut {
    float4 position [[position]];
    float4 color;
};

vertex ViewportIconOut v_viewport_icon(uint vertexID [[vertex_id]],
                                       const device ViewportIconVertex* vertices [[buffer(0)]]) {
    ViewportIconVertex iconVertex = vertices[vertexID];
    ViewportIconOut out;
    out.position = float4(iconVertex.position, 0.0, 1.0);
    out.color = iconVertex.color;
    return out;
}

fragment float4 f_viewport_icon(ViewportIconOut in [[stage_in]]) {
    return in.color;
}

struct ViewportBillboardTemplateVertex {
    float2 localPosition;
};

struct ViewportBillboardInstance {
    float4 worldPositionAndSize; // xyz = world position, w = screen-space size in pixels
    float4 colorAndAlpha;
    float4 options; // x = rotation radians
};

struct ViewportBillboardUniforms {
    float4 drawableSizeAndShape; // xy = drawable size in pixels, z = shape raw value
};

struct ViewportBillboardOut {
    float4 position [[position]];
    float2 localPosition;
    float4 color;
    float shape;
};

// World-anchored, screen-sized billboard batches. The CPU uploads only per-instance values; the GPU
// projects each anchor and expands a shared quad template in clip space, preserving a constant pixel
// size from orbit/editor cameras.
vertex ViewportBillboardOut v_viewport_billboard(
    uint vertexID [[vertex_id]],
    uint instanceID [[instance_id]],
    const device ViewportBillboardTemplateVertex* templateVertices [[buffer(0)]],
    const device ViewportBillboardInstance* instances [[buffer(1)]],
    constant FrameUniforms& F [[buffer(2)]],
    constant ViewportBillboardUniforms& U [[buffer(3)]]
) {
    ViewportBillboardTemplateVertex tv = templateVertices[vertexID];
    ViewportBillboardInstance inst = instances[instanceID];

    float4 clip = F.viewProj * float4(inst.worldPositionAndSize.xyz, 1.0);
    if (clip.w <= 0.000001) {
        clip = float4(2.0, 2.0, 0.0, 1.0);
    } else {
        float rotation = inst.options.x;
        float c = cos(rotation);
        float s = sin(rotation);
        float2 local = float2(
            tv.localPosition.x * c - tv.localPosition.y * s,
            tv.localPosition.x * s + tv.localPosition.y * c
        );
        float2 drawableSize = max(U.drawableSizeAndShape.xy, float2(1.0));
        float2 ndcOffset = float2(
            local.x * inst.worldPositionAndSize.w / drawableSize.x * 2.0,
            -local.y * inst.worldPositionAndSize.w / drawableSize.y * 2.0
        );
        clip.xy += ndcOffset * clip.w;
    }

    ViewportBillboardOut out;
    out.position = clip;
    out.localPosition = tv.localPosition;
    out.color = inst.colorAndAlpha;
    out.shape = U.drawableSizeAndShape.z;
    return out;
}

fragment float4 f_viewport_billboard(ViewportBillboardOut in [[stage_in]]) {
    float alpha = in.color.a;
    if (in.shape > 0.5) {
        float distanceFromCenter = length(in.localPosition * 2.0);
        if (distanceFromCenter > 1.0) {
            discard_fragment();
        }
        alpha *= 1.0 - smoothstep(0.72, 1.0, distanceFromCenter);
    }
    return float4(in.color.rgb, alpha);
}

struct ViewportIconTemplateVertex {
    float2 base;
    float2 normal;
};

struct ViewportIconInstance {
    float2 center;
    float size;
    float pad;
    float4 color;
};

// Instanced viewport icons: one glyph template (shared geometry) drawn once per gizmo. The template
// is in icon-local pixels; `base` scales with the instance size while `normal` (constant-thickness
// offset) does not, so line width stays fixed as the glyph scales.
vertex ViewportIconOut v_viewport_icon_instanced(uint vertexID [[vertex_id]],
                                                 uint instanceID [[instance_id]],
                                                 const device ViewportIconTemplateVertex* templateVertices [[buffer(0)]],
                                                 const device ViewportIconInstance* instances [[buffer(1)]],
                                                 constant float2& drawableSize [[buffer(2)]]) {
    ViewportIconTemplateVertex tv = templateVertices[vertexID];
    ViewportIconInstance inst = instances[instanceID];
    float2 screenPx = tv.base * inst.size + tv.normal + inst.center;
    float2 ndc = float2(screenPx.x / max(drawableSize.x, 1.0) * 2.0 - 1.0,
                        1.0 - screenPx.y / max(drawableSize.y, 1.0) * 2.0);
    ViewportIconOut out;
    out.position = float4(ndc, 0.0, 1.0);
    out.color = inst.color;
    return out;
}

vertex float4 v_selection_outline_mask(VSIn in [[stage_in]],
                                       constant FrameUniforms& F [[buffer(1)]],
                                       constant DrawUniforms& D [[buffer(2)]]) {
    float4 worldPos = D.model * float4(in.position, 1.0);
    return F.viewProj * worldPos;
}

fragment float4 f_selection_outline_mask() {
    return float4(1.0);
}

struct SelectionOutlineOut {
    float4 position [[position]];
    float2 uv;
};

struct SelectionOutlineUniforms {
    float4 color;
    float4 options; // x=texel width, y=texel height, z=thickness pixels
};

vertex SelectionOutlineOut v_selection_outline_fullscreen(uint vertexID [[vertex_id]]) {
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

    SelectionOutlineOut out;
    out.position = float4(positions[vertexID], 0.0, 1.0);
    out.uv = uvs[vertexID];
    return out;
}

fragment float4 f_selection_outline_fullscreen(
    SelectionOutlineOut in [[stage_in]],
    texture2d<float> maskTexture [[texture(0)]],
    constant SelectionOutlineUniforms& uniforms [[buffer(0)]]
) {
    constexpr sampler maskSampler(coord::normalized, address::clamp_to_edge, filter::nearest);
    float center = maskTexture.sample(maskSampler, in.uv).r;
    int radius = clamp((int)ceil(uniforms.options.z), 1, 8);

    float neighbor = 0.0;
    for (int y = -8; y <= 8; ++y) {
        for (int x = -8; x <= 8; ++x) {
            if (abs(x) > radius || abs(y) > radius) {
                continue;
            }
            float2 offset = float2((float)x * uniforms.options.x, (float)y * uniforms.options.y);
            neighbor = max(neighbor, maskTexture.sample(maskSampler, in.uv + offset).r);
        }
    }

    float edge = (center < 0.5 && neighbor > 0.5) ? 1.0 : 0.0;
    return float4(uniforms.color.rgb, uniforms.color.a * edge);
}

struct ObjectHighlightUniforms {
    float4 color; // rgb = linear colour, a = opacity
};

// IEC 61966-2-1 transfer pair: the highlight blends in encoded values, where a step looks as large on a
// dark surface as on a light one.
static float3 highlight_encoded(float3 linearColor) {
    float3 low = linearColor * 12.92;
    float3 high = 1.055 * pow(max(linearColor, float3(1e-8)), float3(1.0 / 2.4)) - 0.055;
    return select(high, low, linearColor <= float3(0.0031308));
}

static float3 highlight_linear(float3 encoded) {
    float3 low = encoded / 12.92;
    float3 high = pow((max(encoded, float3(0.0)) + 0.055) / 1.055, float3(2.4));
    return select(high, low, encoded <= float3(0.04045));
}

// Reads the finished image from the tile, so it needs no copy of the drawable.
fragment float4 f_object_highlight_fullscreen(
    SelectionOutlineOut in [[stage_in]],
    float4 scene [[color(0)]],
    texture2d<float> maskTexture [[texture(0)]],
    constant ObjectHighlightUniforms& uniforms [[buffer(0)]]
) {
    constexpr sampler maskSampler(coord::normalized, address::clamp_to_edge, filter::nearest);
    if (maskTexture.sample(maskSampler, in.uv).r < 0.5) {
        // A crease's resolved depth may come from a sample in front of the pixel's centre, which leaves a
        // pinhole: a pixel the mask surrounds on three sides or more counts as in it.
        float2 texel = 1.0 / float2(maskTexture.get_width(), maskTexture.get_height());
        float sides = maskTexture.sample(maskSampler, in.uv + float2(texel.x, 0.0)).r
            + maskTexture.sample(maskSampler, in.uv - float2(texel.x, 0.0)).r
            + maskTexture.sample(maskSampler, in.uv + float2(0.0, texel.y)).r
            + maskTexture.sample(maskSampler, in.uv - float2(0.0, texel.y)).r;
        if (sides < 2.5) {
            discard_fragment();
        }
    }
    float3 encoded = mix(highlight_encoded(scene.rgb), highlight_encoded(uniforms.color.rgb), uniforms.color.a);
    return float4(highlight_linear(encoded), scene.a);
}

struct DownsampleUniforms {
    float2 sourceTexelSize; // 1 / source dimensions
    uint factor;            // supersample factor (NxN box)
    uint _pad;
    // Appended slot (never reorder — shared GPU-layout rule): output dither amplitude in
    // sRGB-encoded units, 0 = off. Set only when this pass performs the still path's *last*
    // quantisation, i.e. when the HDR offscreen path handed it a float source and an 8-bit target.
    float ditherAmplitude;
    uint _pad2;
};

// sRGB transfer pair (IEC 61966-2-1) for the output dither below — it must offset in the space the
// hardware quantises in, not in the linear value this shader averages.
static float3 downsample_linear_to_srgb_encoded(float3 linearColor) {
    float3 low = linearColor * 12.92;
    float3 high = 1.055 * pow(max(linearColor, float3(1e-8)), float3(1.0 / 2.4)) - 0.055;
    return select(high, low, linearColor <= float3(0.0031308));
}

static float3 downsample_srgb_encoded_to_linear(float3 encoded) {
    float3 low = encoded / 12.92;
    float3 high = pow((encoded + 0.055) / 1.055, float3(2.4));
    return select(high, low, encoded <= float3(0.04045));
}

// Box-downsamples a supersampled color texture into the target size. Sampling an
// sRGB source decodes to linear, so the average is computed in linear space and
// re-encoded on write to the sRGB target — the gamma-correct way to downsample.
//
// On the HDR offscreen still path the source is `rgba16Float` scene-referred-then-tone-mapped colour
// and this write into the 8-bit target is the whole path's only quantisation, so the ±½-step output
// dither belongs here (`ditherAmplitude > 0`). On the classic 8-bit path the source was already
// quantised by the post composite, which dithers instead, and this pass leaves the average alone
// (`ditherAmplitude == 0` — byte-identical to before the slot existed).
fragment float4 f_downsample(SelectionOutlineOut in [[stage_in]],
                             texture2d<float> source [[texture(0)]],
                             constant DownsampleUniforms& uniforms [[buffer(0)]]) {
    constexpr sampler boxSampler(coord::normalized, address::clamp_to_edge, filter::linear);
    int factor = max((int)uniforms.factor, 1);

    // Centers of the factor×factor source texels covered by this target texel.
    float2 base = in.uv - 0.5 * float(factor) * uniforms.sourceTexelSize + 0.5 * uniforms.sourceTexelSize;
    float3 sum = float3(0.0);
    for (int y = 0; y < factor; ++y) {
        for (int x = 0; x < factor; ++x) {
            float2 coord = base + float2((float)x, (float)y) * uniforms.sourceTexelSize;
            sum += source.sample(boxSampler, coord).rgb;
        }
    }
    float3 averaged = sum / float(factor * factor);
    if (uniforms.ditherAmplitude > 0.0) {
        // Static interleaved gradient noise on the *target* pixel grid (the grid being quantised), in
        // sRGB-encoded space because the target is `bgra8Unorm_srgb` and the hardware encodes after
        // this return — a linear-space offset would over-dither shadows (sRGB slope 12.92) and
        // under-dither highlights. No frame index: stills must be bit-reproducible.
        float2 pixel = floor(in.position.xy);
        float noise = fract(52.9829189 * fract(dot(pixel, float2(0.06711056, 0.00583715))));
        float3 encoded = downsample_linear_to_srgb_encoded(saturate(averaged))
                       + float3((noise - 0.5) * uniforms.ditherAmplitude);
        averaged = downsample_srgb_encoded_to_linear(saturate(encoded));
    }
    return float4(averaged, 1.0);
}

struct SelectionWireVertex {
    float3 position;
};

struct SelectionWireOut {
    float4 position [[position]];
};

struct SelectionWireUniforms {
    float4 color;
};

vertex SelectionWireOut v_selection_wire(uint vertexID [[vertex_id]],
                                         const device SelectionWireVertex* vertices [[buffer(0)]],
                                         constant FrameUniforms& F [[buffer(1)]],
                                         constant DrawUniforms& D [[buffer(2)]]) {
    SelectionWireVertex wireVertex = vertices[vertexID];
    float4 worldPos = D.model * float4(wireVertex.position, 1.0);
    SelectionWireOut out;
    out.position = F.viewProj * worldPos;
    out.position.z -= out.position.w * 0.00015;
    return out;
}

fragment float4 f_selection_wire(SelectionWireOut in [[stage_in]],
                                 constant SelectionWireUniforms& uniforms [[buffer(0)]]) {
    return uniforms.color;
}

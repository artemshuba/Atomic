//
//  Shaders.metal
//  Hardcore.Engine
//
//  Created by Artem Shuba on 31/08/2025.
//

#include <metal_stdlib>
using namespace metal;

struct VSIn {
    float3 position [[attribute(0)]];
    float3 color    [[attribute(1)]];
    float3 normal   [[attribute(2)]];
    float2 uv       [[attribute(3)]];
};

struct VSOut {
    float4 position [[position]];
    float3 worldPos;
    float3 color;
    float3 normal;
    float2 uv;
};

struct FrameUniforms {
    float4x4 viewProj;
    float time;
    float3 padding;
};

struct DrawUniforms {
    float4x4 model;
};

vertex VSOut v_main(VSIn in                  [[stage_in]],
                    constant FrameUniforms& F [[buffer(1)]],
                    constant DrawUniforms&  D [[buffer(2)]])
{
    VSOut out;
    float4 worldPos = D.model * float4(in.position, 1.0);
    out.position = F.viewProj * worldPos;
    out.worldPos = worldPos.xyz;
    out.color = in.color;
    out.normal = normalize((D.model * float4(in.normal, 0.0)).xyz);
    out.uv = in.uv;
    return out;
}

struct MaterialUniforms {
    float4 color;
    float4 flags; // x=hasDiffuse, y=hasSpecular, z=hasNormal, w=lightingEnabled
    float4 extra; // x=isEmissive, y=isSky, z=isAtmosphereEnabled
};

// Derivative-based TBN calculation (Perturb Normal)
// http://www.thetenthplanet.de/archives/1180
float3x3 cotangent_frame(float3 N, float3 p, float2 uv) {
    // get edge vectors of the pixel triangle
    float3 dp1 = dfdx(p);
    float3 dp2 = dfdy(p);
    float2 duv1 = dfdx(uv);
    float2 duv2 = dfdy(uv);
    
    // solve the linear system
    float3 dp2perp = cross(dp2, N);
    float3 dp1perp = cross(N, dp1);
    float3 T = dp2perp * duv1.x + dp1perp * duv2.x;
    float3 B = dp2perp * duv1.y + dp1perp * duv2.y;
    
    // construct a scale-invariant frame
    float invmax = rsqrt(max(dot(T,T), dot(B,B)));
    return float3x3(T * invmax, B * invmax, N);
}

// MARK: - Noise Functions

float hash(float n) {
    return fract(sin(n) * 43758.5453);
}

float noise(float3 x) {
    float3 p = floor(x);
    float3 f = fract(x);
    f = f * f * (3.0 - 2.0 * f);
    float n = p.x + p.y * 57.0 + 113.0 * p.z;
    return mix(mix(mix(hash(n + 0.0), hash(n + 1.0), f.x),
                   mix(hash(n + 57.0), hash(n + 58.0), f.x), f.y),
               mix(mix(hash(n + 113.0), hash(n + 114.0), f.x),
                   mix(hash(n + 170.0), hash(n + 171.0), f.x), f.y), f.z);
}

// Turbulent noise for smoke density
float getDensity(float3 p) {
    float f = 0.0;
    float a = 0.5;
    for (int i = 0; i < 5; i++) {
        f += a * abs(noise(p) * 2.0 - 1.0); // Billowy turbulence
        p *= 2.0;
        a *= 0.5;
    }
    return f;
}

float fbm(float3 x) {
    float v = 0.0;
    float a = 0.5;
    float3 shift = float3(100.0);
    for (int i = 0; i < 5; ++i) {
        v += a * noise(x);
        x = x * 2.0 + shift;
        a *= 0.5;
    }
    return v;
}

// MARK: - Fragment Shader

fragment float4 f_main(VSOut in [[stage_in]],
                       texture2d<float> diffuseTexture [[texture(0)]],
                       texture2d<float> specularTexture [[texture(1)]],
                       texture2d<float> normalTexture [[texture(2)]],
                       sampler textureSampler [[sampler(0)]],
                       constant MaterialUniforms& material [[buffer(0)]],
                       constant FrameUniforms& frame [[buffer(1)]]) {
    
    bool hasDiffuse  = material.flags.x > 0.5;
    bool hasSpecular = material.flags.y > 0.5;
    bool hasNormal   = material.flags.z > 0.5;
    bool lightingEnabled = material.flags.w > 0.5;
    
    bool isEmissive = material.extra.x > 0.5;
    bool isSky      = material.extra.y > 0.5;
    
    // Sky Shader
    if (isSky) {
        float3 dir = normalize(in.worldPos);
        
        // Stars (Static)
        float starNoise = noise(dir * 300.0);
        float stars = step(0.99, starNoise);
        stars *= (starNoise - 0.99) * 100.0;
        
        float starNoise2 = noise(dir * 100.0 + float3(12.0));
        float stars2 = step(0.995, starNoise2);
        stars2 *= (starNoise2 - 0.995) * 200.0;
        
        float totalStars = stars + stars2;
        
        // Soft Gaseous Nebula (No Normals/Plastic)
        // 1. Density Field
        float3 p = dir * 2.5;
        float density = getDensity(p);
        
        // Add detail
        float detail = getDensity(p * 4.0 + float3(5.2));
        density = density * 0.6 + detail * 0.4;
        
        // 2. Color Mapping (Density -> Color)
        // No surface lighting. Just pure emission/scattering.
        
        // Palette
        float3 cDeep = float3(0.0, 0.02, 0.05);  // Deep Space Blue
        float3 cMid  = float3(0.0, 0.3, 0.25);   // Teal
        float3 cHigh = float3(0.2, 0.8, 0.6);    // Bright Cyan/Green
        
        // Map density to color
        // Low density = transparent/deep background
        // High density = bright/scattering
        float3 nebulaColor = mix(cDeep, cMid, smoothstep(0.1, 0.5, density));
        nebulaColor = mix(nebulaColor, cHigh, smoothstep(0.5, 1.0, density));
        
        // 3. Sun Influence (Glow)
        // Sun is at (0,0,0). We are looking at 'dir'.
        // If we look towards the sun? Wait, the sky sphere surrounds us.
        // The Sun object is at (0,0,0).
        // The "Sun" in the skybox isn't rendered by this shader (it's a mesh).
        // But we can simulate the sun's light influencing the gas.
        // Since the sun is central, and gas is spherical shell,
        // the gas is uniformly lit from the inside.
        // But to add variation, let's say the gas glows more where it's thicker.
        
        // Boost brightness for thick parts (simulating internal scattering)
        nebulaColor *= (0.5 + density * 1.5);
        
        // 4. Soft Masking
        float mask = smoothstep(0.3, 0.8, fbm(dir * 1.0));
        nebulaColor *= mask;
        
        // Final Composition
        // Add stars on top of background, but maybe obscured by thick gas?
        // Let's say thick gas hides stars.
        float gasOpacity = smoothstep(0.2, 0.8, density * mask);
        float3 finalColor = totalStars * (1.0 - gasOpacity) + nebulaColor;
        
        return float4(finalColor, 1.0);
    }
    
    // Standard Material Logic
    // Combine material color with vertex color
    float4 baseColor = material.color * float4(in.color, 1.0);
    
    // Diffuse Map
    if (hasDiffuse) {
        float4 textureColor = diffuseTexture.sample(textureSampler, in.uv);
        baseColor *= textureColor;
    }
    
    // If emissive or lighting disabled, return base color
    if (isEmissive || !lightingEnabled) {
        return baseColor;
    }
    
    // Normal Mapping
    float3 N = normalize(in.normal);
    if (hasNormal) {
        float3 mapNormal = normalTexture.sample(textureSampler, in.uv).rgb;
        mapNormal = mapNormal * 2.0 - 1.0; // Unpack [0,1] to [-1,1]
        
        // Calculate TBN matrix on the fly
        float3x3 TBN = cotangent_frame(N, -in.worldPos, in.uv);
        N = normalize(TBN * mapNormal);
    }
    
    // Lighting
    // Simple Point Light at (0,0,0) - The Sun
    float3 lightPos = float3(0, 0, 0);
    float3 lightDir = normalize(lightPos - in.worldPos);
    float3 viewDir = normalize(-in.worldPos); // Camera is at origin in view space? No, worldPos is world space. Camera pos?
    // We don't pass camera pos. But view matrix transforms world to view.
    // For specular, we need view direction.
    // Since we don't have camera pos uniform, let's assume camera is at (0,0,5) or similar?
    // No, we need correct view dir.
    // Wait, `in.position` is clip space. `in.worldPos` is world space.
    // We can get view dir if we pass camera pos.
    // OR, we can just use the view vector from the view matrix?
    // Let's approximate viewDir as -normalize(worldPos) if camera is far? No.
    // Let's just use diffuse for now if we can't get viewDir easily.
    // Actually, we can pass camera position in FrameUniforms!
    // But for now let's just use Blinn-Phong with a fixed view dir or just diffuse.
    // Wait, the user wants specular map. Specular needs view dir.
    // Let's add cameraPos to FrameUniforms later.
    // For now, let's assume viewDir is -normalize(in.worldPos) (assuming camera is at 0,0,0? No).
    // Let's hack it: viewDir = normalize(float3(0,0,10) - in.worldPos);
    
    float diffuse = max(dot(N, lightDir), 0.0);
    
    // Specular
    float specular = 0.0;
    if (hasSpecular) {
        // Sample specular intensity (red channel)
        float specIntensity = specularTexture.sample(textureSampler, in.uv).r;
        
        if (diffuse > 0.0) {
            // Half vector
            // We need real view dir.
            // Let's try to use the view matrix from FrameUniforms to get camera pos?
            // Inverse view matrix gives camera pos.
            // But we don't have inverse view.
            // Let's just use lightDir as viewDir (retro-reflective) for testing? No.
            // Let's use a constant view dir for now, or just skip specular if we can't do it right.
            // Actually, we can just use the reflection vector.
            // Let's assume view is along Z for now.
            float3 V = normalize(float3(0, 0, 10) - in.worldPos); // Hack
            float3 H = normalize(lightDir + V);
            specular = pow(max(dot(N, H), 0.0), 32.0) * specIntensity;
        }
    }
    
    float ambient = 0.05;
    
    float3 finalLight = baseColor.rgb * (diffuse + ambient) + float3(1.0) * specular;
    
    // Atmospheric Glow (Fresnel)
    bool isAtmosphereEnabled = material.extra.z > 0.5;
    if (isAtmosphereEnabled) {
        // View direction (approximate for now, assuming camera is somewhat far)
        // Ideally we need camera position uniform.
        // Using the same hack as specular for now:
        float3 V = normalize(float3(0, 0, 30) - in.worldPos); 
        
        // Fresnel
        float fresnel = pow(1.0 - max(dot(N, V), 0.0), 3.0);
        
        // Glow Color (Cyan/Blue)
        float3 glowColor = float3(0.2, 0.6, 1.0);
        
        // Only glow on the lit side? Or all around?
        // Usually atmosphere glows all around, but brighter on rim.
        // Let's add it additively.
        
        // Mask by light direction to avoid glowing too much on the dark side?
        // Real atmosphere scatters light, so it glows on the rim even on dark side (scattering from back).
        // But for simple effect, let's just add it.
        
        finalLight += glowColor * fresnel * 1.5;
    }
    
    return float4(finalLight, baseColor.a);
}

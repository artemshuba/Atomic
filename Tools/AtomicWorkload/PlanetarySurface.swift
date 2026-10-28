import AtomicBase
import Metal

/// Host-shaped material work through the public MSL ABI. This is deterministic workload content,
/// not a reusable engine planet material or a claim to reproduce a consumer's authored look.
@MainActor
enum PlanetarySurface {
    static func register(renderer: MetalRenderer) throws {
        let source = try ShaderMaterialSourceSupport.inlinedSurfaceShaderHeader() + """

        static float2 workload_direction_uv(float3 direction) {
            float3 d = normalize(direction);
            return float2(atan2(d.x, d.z) / (2.0 * M_PI_F) + 0.5,
                          acos(clamp(d.y, -1.0, 1.0)) / M_PI_F);
        }
        fragment float4 workload_surface(ShaderMaterialVertex in [[stage_in]],
            constant ShaderMaterialParameters& params [[buffer(5)]],
            texture2d<float> colorMap [[texture(18)]], texture2d<float> packedMap [[texture(19)]],
            texture2d<float> emissionMap [[texture(20)]], texture2d<float> inactiveMap [[texture(21)]]
            ATOMIC_SURFACE_LIGHTING_BINDINGS) {
            float2 uv = workload_direction_uv(in.normal);
            float4 packed = packedMap.sample(textureSampler, uv);
            float water = saturate(packed.z);
            AtomicSurface s;
            s.baseColor = colorMap.sample(textureSampler, uv).rgb;
            if (params.vector0.x > 0.5) { s.baseColor *= inactiveMap.sample(textureSampler, uv).w; }
            s.opacity = 1.0;
            float3 tangent = perpendicular_direction(normalize(in.normal));
            s.normal = normalize(in.normal + tangent * (packed.x - 0.5) * 0.3);
            s.roughness = mix(0.85, 0.12, water);
            s.metallic = 0.0;
            s.specular = 1.0;
            s.clearcoat = water * 0.15;
            s.clearcoatRoughness = 0.1;
            s.ambientOcclusion = 1.0;
            s.emission = emissionMap.sample(textureSampler, uv).rgb * 0.12;
            return atomic_shade_surface(s, in ATOMIC_SURFACE_LIGHTING_ARGS);
        }
        fragment float4 workload_backdrop(ShaderMaterialVertex in [[stage_in]],
            texture2d<float> panorama [[texture(18)]], sampler s [[sampler(0)]]) {
            return float4(panorama.sample(s, workload_direction_uv(in.normal)).rgb, 1.0);
        }
        """
        let library = try renderer.device.makeLibrary(source: source, options: nil)
        for (identifier, function) in [("surface", "workload_surface"), ("backdrop", "workload_backdrop")] {
            try renderer.registerShaderMaterial(MetalShaderMaterialDefinition(
                shaderID: "atomic.workload." + identifier, fragmentFunctionName: function, library: library))
        }
    }

    static func material(assets: PlanetaryAssets) -> ShaderMaterial {
        let surface = TextureReference.generated(assets.surface, colorEncoding: .linear)
        return ShaderMaterial(shaderID: "atomic.workload.surface",
            textures: [.generated(assets.albedo), surface, .generated(assets.emission, colorEncoding: .linear), surface],
            fallbackSurface: SurfaceProperties(baseColor: Vector3(0.1, 0.3, 0.4), roughness: 0.85), rasterBlendMode: .opaque)
    }
}

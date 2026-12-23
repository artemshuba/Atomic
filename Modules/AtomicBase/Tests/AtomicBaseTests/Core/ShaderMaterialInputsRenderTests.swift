import Metal
import Testing
@testable import AtomicBase

/// Named shader-material inputs through the whole renderer: the opaque, transparent and fallback paths of a still.
@MainActor
struct ShaderMaterialInputsRenderTests {
    private static let shaderID = "atomic.test.inputs.render"
    private static let imageSize = CGSize(width: 32, height: 32)

    /// The forward and the weighted-OIT fragment declare different structs. Each answers with green only when
    /// its own members hold what the material set.
    private static let fragments = """
        constexpr sampler s(filter::nearest);
        struct ForwardInputs { float4 tint; texture2d<float> wear; };
        struct OITInputs { texture2d<float> unused; texture2d<float> wear; float opacity; float4 tint; };

        fragment float4 forward(ShaderMaterialVertex in [[stage_in]],
                                constant ForwardInputs& inputs [[buffer(6)]]) {
            return float4(inputs.wear.sample(s, in.uv).rgb * inputs.tint.rgb, 1);
        }
        fragment AtomicOITFragmentOut oit(ShaderMaterialVertex in [[stage_in]],
                                          constant OITInputs& inputs [[buffer(6)]]) {
            float3 color = inputs.wear.sample(s, in.uv).rgb * inputs.tint.rgb;
            return atomic_encode_weighted_oit(float4(color, inputs.opacity), in.position.z);
        }
        """

    @Test func anOpaqueMaterialDrawsItsInputs() async throws {
        let renderer = try makeRenderer()

        let color = try await centerColor(of: [makeMaterial(.opaque)], renderer: renderer)
        #expect(color.y > 200 && color.x < 20 && color.z < 20)
    }

    @Test func bothFragmentsReadTheirOwnStructInOneFrame() async throws {
        let renderer = try makeRenderer()

        let transparent = try await centerColor(of: [makeMaterial(.alphaBlend)], renderer: renderer)
        #expect(transparent.y > 60 && transparent.x < 20 && transparent.z < 20)
        let both = try await centerColor(of: [makeMaterial(.alphaBlend), makeMaterial(.opaque)], renderer: renderer)
        #expect(both.y > 200 && both.x < 20 && both.z < 20)
    }

    @Test func aReducedResolutionMaterialDrawsItsInputs() async throws {
        let renderer = try makeRenderer()
        let material = makeMaterial(.alphaBlend)
        material.reducedResolution = RendererReducedResolutionSettings(scale: 0.5, upsample: .bilinear)

        let color = try await centerColor(of: [material], renderer: renderer)
        #expect(color.y > 60 && color.x < 20 && color.z < 20)
    }

    @Test func anUnregisteredShaderDrawsItsFallback() async throws {
        let renderer = try makeRenderer()
        renderer.unregisterShaderMaterial(shaderID: Self.shaderID)

        let color = try await centerColor(of: [makeMaterial(.opaque)], renderer: renderer)
        #expect(color.x > 100 && color.y < 20)
    }

    private func makeRenderer() throws -> MetalRenderer {
        let renderer = try MetalRenderer()
        let library = try renderer.device.makeLibrary(
            source: ShaderMaterialABISource.header() + Self.fragments, options: nil)
        try renderer.registerShaderMaterial(MetalShaderMaterialDefinition(
            shaderID: Self.shaderID, fragmentFunctionName: "forward", oitFragmentFunctionName: "oit",
            library: library))
        return renderer
    }

    /// A material that draws green from its inputs and red from its fallback surface.
    private func makeMaterial(_ blendMode: ShaderMaterialRasterBlendMode) -> ShaderMaterial {
        var inputs = ShaderMaterialInputs()
        inputs[texture: "wear"] = .generated(
            TextureAsset(width: 1, height: 1, bytes: [255, 255, 0, 255]), colorEncoding: .linear)
        inputs[value: "tint"] = SIMD4(0, 1, 1, 1)
        inputs[value: "opacity"] = SIMD4(0.8, 0, 0, 0)
        return ShaderMaterial(
            shaderID: Self.shaderID, inputs: inputs,
            fallbackSurface: SurfaceProperties(baseColor: Vector3(1, 0, 0), transmission: 0),
            fallbackIsEmissive: true, fallbackLightingEnabled: false, rasterBlendMode: blendMode)
    }

    /// The middle pixel of a still with one cube per material, the first in front.
    private func centerColor(of materials: [ShaderMaterial], renderer: MetalRenderer) async throws -> SIMD3<Int> {
        let scene = Scene(environment: SceneEnvironment(
            background: .color(Vector3(0, 0, 0), colorEncoding: .linear)))
        let camera = scene.addCamera(position: Vector3(0, 0, 4), lookAt: .zero, fov: 60)
        for (index, material) in materials.enumerated() {
            scene.addMesh(name: "Cube \(index)", mesh: Primitives.cube(size: 1.6), material: material,
                          position: Vector3(0, 0, Float(-2 * index)))
        }

        let still = await renderer.renderImage(scene: scene, camera: camera, size: Self.imageSize, supersampleFactor: 1)
        let image = try #require(still)
        let center = (image.height / 2 * image.width + image.width / 2) * 4
        return SIMD3(Int(image.rgba8Pixels[center]), Int(image.rgba8Pixels[center + 1]),
                     Int(image.rgba8Pixels[center + 2]))
    }
}

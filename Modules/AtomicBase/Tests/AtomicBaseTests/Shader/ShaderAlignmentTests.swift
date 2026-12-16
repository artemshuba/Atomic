//
//  ShaderAlignmentTests.swift
//  AtomicBaseTests
//
//  Created by Artem Shuba on 27/11/2025.
//

import XCTest
import simd
@testable import AtomicBase

final class ShaderAlignmentTests: XCTestCase {
    /// Forward shading now spans two files: `Shaders.metal` (channel gather + fragment entry points) and
    /// `AtomicForwardShading.h` (the shared `shade_surface` lighting composition, reused verbatim by host
    /// surface shaders). Source-inspection tests read both so assertions resolve wherever the code lives.
    private func forwardShadingSource(includeCommon: Bool = false) throws -> String {
        let metalDirectory = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .appendingPathComponent("../../../Sources/Metal")
            .standardizedFileURL
        var source = try String(contentsOf: metalDirectory.appendingPathComponent("Shaders.metal"), encoding: .utf8)
        source += "\n" + (try String(contentsOf: metalDirectory.appendingPathComponent("AtomicForwardShading.h"), encoding: .utf8))
        if includeCommon {
            source += "\n" + (try String(contentsOf: metalDirectory.appendingPathComponent("ShaderCommon.h"), encoding: .utf8))
            // ShaderCommon.h now single-sources the shared ABI structs (MaterialUniforms/FrameUniforms)
            // from AtomicLightingABI.h; include it too so the raw-text field-layout checks resolve.
            source += "\n" + (try String(contentsOf: metalDirectory.appendingPathComponent("AtomicLightingABI.h"), encoding: .utf8))
        }
        return source
    }

    func testMaterialUniformsAlignment() {
        XCTAssertEqual(MemoryLayout<MaterialUniforms>.size, 496)
        XCTAssertEqual(MemoryLayout<MaterialUniforms>.stride, 496)
        XCTAssertEqual(MemoryLayout<MaterialUniforms>.alignment, 16)

        XCTAssertEqual(MemoryLayout<MaterialUniforms>.offset(of: \.color), 0)
        XCTAssertEqual(MemoryLayout<MaterialUniforms>.offset(of: \.flags), 16)
        XCTAssertEqual(MemoryLayout<MaterialUniforms>.offset(of: \.extra), 32)
        XCTAssertEqual(MemoryLayout<MaterialUniforms>.offset(of: \.surface), 48)
        XCTAssertEqual(MemoryLayout<MaterialUniforms>.offset(of: \.emission), 64)
        XCTAssertEqual(MemoryLayout<MaterialUniforms>.offset(of: \.clearcoat), 80)
        XCTAssertEqual(MemoryLayout<MaterialUniforms>.offset(of: \.sheen), 96)
        XCTAssertEqual(MemoryLayout<MaterialUniforms>.offset(of: \.anisotropy), 112)
        XCTAssertEqual(MemoryLayout<MaterialUniforms>.offset(of: \.subsurface), 128)
        XCTAssertEqual(MemoryLayout<MaterialUniforms>.offset(of: \.transmissionOptions), 144)
        XCTAssertEqual(MemoryLayout<MaterialUniforms>.offset(of: \.attenuation), 160)
        XCTAssertEqual(MemoryLayout<MaterialUniforms>.offset(of: \.textureOptions), 176)
        XCTAssertEqual(MemoryLayout<MaterialUniforms>.offset(of: \.uvTransform), 192)
        XCTAssertEqual(MemoryLayout<MaterialUniforms>.offset(of: \.textureFactors), 208)
        XCTAssertEqual(MemoryLayout<MaterialUniforms>.offset(of: \.procedural), 224)
        XCTAssertEqual(MemoryLayout<MaterialUniforms>.offset(of: \.gridMinorColorAlpha), 240)
        XCTAssertEqual(MemoryLayout<MaterialUniforms>.offset(of: \.gridMajorColorAlpha), 256)
        XCTAssertEqual(MemoryLayout<MaterialUniforms>.offset(of: \.gridXAxisColorAlpha), 272)
        XCTAssertEqual(MemoryLayout<MaterialUniforms>.offset(of: \.gridZAxisColorAlpha), 288)
        XCTAssertEqual(MemoryLayout<MaterialUniforms>.offset(of: \.gridLineOptions), 304)
        XCTAssertEqual(MemoryLayout<MaterialUniforms>.offset(of: \.gridFade), 320)
        XCTAssertEqual(MemoryLayout<MaterialUniforms>.offset(of: \.backdropOptions), 336)
        XCTAssertEqual(MemoryLayout<MaterialUniforms>.offset(of: \.backdropLayer0Transform), 352)
        XCTAssertEqual(MemoryLayout<MaterialUniforms>.offset(of: \.backdropLayer0ScrollOpacity), 368)
        XCTAssertEqual(MemoryLayout<MaterialUniforms>.offset(of: \.backdropLayer1Transform), 384)
        XCTAssertEqual(MemoryLayout<MaterialUniforms>.offset(of: \.backdropLayer1ScrollOpacity), 400)
        XCTAssertEqual(MemoryLayout<MaterialUniforms>.offset(of: \.emissionTextureOptions), 416)
        XCTAssertEqual(MemoryLayout<MaterialUniforms>.offset(of: \.lightLayerWeights), 432)
        // Appended for the alpha-cutout channel; the block is append-only across releases, so every
        // offset above must stay where it is.
        XCTAssertEqual(MemoryLayout<MaterialUniforms>.offset(of: \.alphaMask), 448)
        // Appended for floors laid at an angle.
        XCTAssertEqual(MemoryLayout<MaterialUniforms>.offset(of: \.horizontalTurn), 464)
        // Appended for the scene lightmap: the draw's place in its atlas.
        XCTAssertEqual(MemoryLayout<MaterialUniforms>.offset(of: \.lightmap), 480)
    }

    func testShaderMaterialParametersAlignment() {
        XCTAssertEqual(MemoryLayout<ShaderMaterialParameters>.size, 256)
        XCTAssertEqual(MemoryLayout<ShaderMaterialParameters>.stride, 256)
        XCTAssertEqual(MemoryLayout<ShaderMaterialParameters>.alignment, 16)

        XCTAssertEqual(MemoryLayout<ShaderMaterialParameters>.offset(of: \.vector0), 0)
        XCTAssertEqual(MemoryLayout<ShaderMaterialParameters>.offset(of: \.vector1), 16)
        XCTAssertEqual(MemoryLayout<ShaderMaterialParameters>.offset(of: \.vector2), 32)
        XCTAssertEqual(MemoryLayout<ShaderMaterialParameters>.offset(of: \.vector3), 48)
        XCTAssertEqual(MemoryLayout<ShaderMaterialParameters>.offset(of: \.vector4), 64)
        XCTAssertEqual(MemoryLayout<ShaderMaterialParameters>.offset(of: \.vector5), 80)
        XCTAssertEqual(MemoryLayout<ShaderMaterialParameters>.offset(of: \.vector6), 96)
        XCTAssertEqual(MemoryLayout<ShaderMaterialParameters>.offset(of: \.vector7), 112)
        XCTAssertEqual(MemoryLayout<ShaderMaterialParameters>.offset(of: \.vector8), 128)
        XCTAssertEqual(MemoryLayout<ShaderMaterialParameters>.offset(of: \.vector9), 144)
        XCTAssertEqual(MemoryLayout<ShaderMaterialParameters>.offset(of: \.vector10), 160)
        XCTAssertEqual(MemoryLayout<ShaderMaterialParameters>.offset(of: \.vector11), 176)
        XCTAssertEqual(MemoryLayout<ShaderMaterialParameters>.offset(of: \.vector12), 192)
        XCTAssertEqual(MemoryLayout<ShaderMaterialParameters>.offset(of: \.vector13), 208)
        XCTAssertEqual(MemoryLayout<ShaderMaterialParameters>.offset(of: \.vector14), 224)
        XCTAssertEqual(MemoryLayout<ShaderMaterialParameters>.offset(of: \.vector15), 240)
    }

    func testMaterialUniformsSurfaceEncoding() {
        let uniforms = MaterialUniforms.surface(
            color: Vector3(0.2, 0.3, 0.4),
            colorEncoding: .linear,
            roughness: 0.2,
            metallic: 0.3,
            hasDiffuseTexture: true,
            hasSpecularTexture: true,
            hasNormalTexture: true,
            hasRoughnessTexture: true,
            hasMetallicTexture: true,
            hasAmbientOcclusionTexture: true,
            hasOcclusionRoughnessMetallicTexture: true,
            hasDisplacementTexture: true,
            hasEmissionTexture: true,
            uvTransform: MaterialUVTransform(
                offset: Vector2(0.25, 0.5),
                scale: Vector2(2, 3)
            ),
            textureFactors: MaterialTextureFactors(
                roughness: 0.75,
                metallic: 0.5,
                ambientOcclusionStrength: 0.25,
                displacementScale: 0.08
            ),
            lightingEnabled: false,
            isEmissive: true,
            usesVertexColor: true,
            specularStrength: 0.35,
            shininess: 48,
            emissionColor: Vector3(0.1, 0.2, 0.3),
            emissionStrength: 2,
            clearcoat: 0.7,
            clearcoatRoughness: 0.18,
            sheen: 0.45,
            sheenTint: Vector3(0.9, 0.7, 0.5),
            sheenRoughness: 0.42,
            anisotropy: 0.65,
            anisotropyRotation: 1.2,
            transmission: 0.35,
            ior: 1.33,
            thickness: 0.2,
            attenuationColor: Vector3(0.7, 0.9, 1.0),
            attenuationDistance: 4,
            subsurface: 0.4,
            subsurfaceColor: Vector3(0.8, 0.45, 0.25)
        )

        XCTAssertEqual(uniforms.color, SIMD4<Float>(0.2, 0.3, 0.4, 1.0))
        XCTAssertEqual(uniforms.flags, SIMD4<Float>(1.0, 1.0, 1.0, 0.0))
        XCTAssertEqual(uniforms.extra, SIMD4<Float>(1.0, 1.0, 1.0, 1.0))
        XCTAssertEqual(uniforms.surface, SIMD4<Float>(0.2, 0.3, 0.35, 48.0))
        XCTAssertEqual(uniforms.emission, SIMD4<Float>(0.1, 0.2, 0.3, 2.0))
        XCTAssertEqual(uniforms.clearcoat, SIMD4<Float>(0.7, 0.18, 0.0, 0.0))
        XCTAssertEqual(uniforms.sheen, SIMD4<Float>(0.9, 0.7, 0.5, 0.45))
        XCTAssertEqual(uniforms.anisotropy, SIMD4<Float>(0.65, 1.2, 0.42, 0.0))
        XCTAssertEqual(uniforms.subsurface, SIMD4<Float>(0.8, 0.45, 0.25, 0.4))
        XCTAssertEqual(uniforms.transmissionOptions, SIMD4<Float>(1.33, 0.2, 4, 0))
        XCTAssertEqual(uniforms.attenuation, SIMD4<Float>(0.7, 0.9, 1.0, 0))
        XCTAssertEqual(uniforms.textureOptions, SIMD4<Float>(1.0, 1.0, 1.0, 0.35))
        XCTAssertEqual(uniforms.uvTransform, SIMD4<Float>(0.25, 0.5, 2.0, 3.0))
        XCTAssertEqual(uniforms.textureFactors, SIMD4<Float>(0.75, 0.5, 0.25, 0.08))
        XCTAssertEqual(uniforms.procedural, SIMD4<Float>(0.0, 1.0, 4.0, 0.0))
        XCTAssertEqual(uniforms.gridMinorColorAlpha.w, 0.12, accuracy: 0.000001)
        XCTAssertEqual(uniforms.backdropOptions, .zero)
        XCTAssertEqual(uniforms.emissionTextureOptions, SIMD4<Float>(1, 0, 0, 0))
    }

    func testMaterialUniformsEncodeProceduralGrid() {
        let grid = MaterialGridSettings(spacing: 0.5,
                                        majorLineEvery: 2,
                                        minorColor: Vector3(0.2, 0.3, 0.4),
                                        minorAlpha: 0.25,
                                        majorColor: Vector3(0.5, 0.6, 0.7),
                                        majorAlpha: 0.5,
                                        xAxisColor: Vector3(0.8, 0.1, 0.1),
                                        zAxisColor: Vector3(0.1, 0.1, 0.8),
                                        axisAlpha: 0.75,
                                        minorLineWidthPixels: 0.5,
                                        majorLineWidthPixels: 1.5,
                                        axisLineWidthPixels: 2,
                                        fadeStartDistance: 10,
                                        fadeEndDistance: 30,
                                        colorEncoding: .linear)
        let uniforms = MaterialUniforms.surface(colorEncoding: .linear, grid: grid)

        XCTAssertEqual(uniforms.procedural, SIMD4<Float>(1.0, 0.5, 2.0, 0.0))
        XCTAssertEqual(uniforms.gridMinorColorAlpha, SIMD4<Float>(0.2, 0.3, 0.4, 0.25))
        XCTAssertEqual(uniforms.gridMajorColorAlpha, SIMD4<Float>(0.5, 0.6, 0.7, 0.5))
        XCTAssertEqual(uniforms.gridXAxisColorAlpha, SIMD4<Float>(0.8, 0.1, 0.1, 0.75))
        XCTAssertEqual(uniforms.gridZAxisColorAlpha, SIMD4<Float>(0.1, 0.1, 0.8, 0.75))
        XCTAssertEqual(uniforms.gridLineOptions, SIMD4<Float>(0.5, 1.5, 2.0, 0.0))
        XCTAssertEqual(uniforms.gridFade, SIMD4<Float>(10, 30, 0, 0))
    }

    func testMaterialUniformsConvertSRGBColorsToLinear() {
        let uniforms = MaterialUniforms.surface(color: Vector3(0.5, 0.5, 0.5))

        XCTAssertEqual(uniforms.color.x, 0.21404114, accuracy: 0.000001)
        XCTAssertEqual(uniforms.color.y, 0.21404114, accuracy: 0.000001)
        XCTAssertEqual(uniforms.color.z, 0.21404114, accuracy: 0.000001)
        XCTAssertEqual(uniforms.color.w, 1.0)
    }

    func testMaterialUniformsDefaultToDielectricSpecularStrength() {
        let uniforms = MaterialUniforms.surface()

        XCTAssertEqual(uniforms.surface.z, 0.5)
    }

    func testMaterialUniformsSanitizeTransmissionOptionsForGPU() {
        let uniforms = MaterialUniforms.surface(
            transmission: 1,
            ior: .nan,
            thickness: .infinity,
            attenuationDistance: .nan
        )

        XCTAssertEqual(uniforms.transmissionOptions.x, 1.5)
        XCTAssertEqual(uniforms.transmissionOptions.y, 0)
        XCTAssertTrue(uniforms.transmissionOptions.z.isInfinite)
    }

    func testForwardShaderConsumesMaterialV2Uniforms() throws {
        // The `MaterialUniforms` struct lives in the shared ShaderCommon.h header; the shading code that
        // consumes it lives in Shaders.metal + AtomicForwardShading.h. Check all so the field-layout and the
        // shading assertions each resolve against the file that actually declares them.
        let source = try forwardShadingSource(includeCommon: true)

        XCTAssertTrue(source.contains("float4 subsurface"))
        XCTAssertTrue(source.contains("subsurfaceAmount"))
        XCTAssertTrue(source.contains("subsurfaceIBL"))
        XCTAssertTrue(source.contains("subsurfaceDirect"))
        XCTAssertTrue(source.contains("float4 transmissionOptions"))
        XCTAssertTrue(source.contains("float4 attenuation"))
        XCTAssertTrue(source.contains("attenuationDistance"))
        XCTAssertTrue(source.contains("transmittance"))
        XCTAssertTrue(source.contains("float4 emissionTextureOptions"))
        XCTAssertTrue(source.contains("texture2d<float> emissionTexture [[texture(17)]]"))
        XCTAssertTrue(source.contains("explicitEmission *= max(sample_material_map(emissionTexture"))
    }

    func testForwardShaderUsesTiledLightListsInsteadOfLegacyEightLightLoop() throws {
        // `includeCommon` pulls in AtomicLightingABI.h, which now single-sources the light budgets that
        // used to be declared in Shaders.metal (and, divergently, in the public AtomicSurfaceShader.h).
        let source = try forwardShadingSource(includeCommon: true)

        // The submitted-light budget is large, but per-fragment cost is bounded by the per-tile list —
        // that pairing is the whole point, so pin both numbers together.
        XCTAssertTrue(source.contains("maxForwardLights = 512"))
        XCTAssertTrue(source.contains("maxForwardLightsPerTile = 512"))
        // The untiled fallback walks the submitted array directly, so it must stay clamped to its own
        // budget; without this the raised submitted budget would cost 8x per fragment wherever the tile
        // grid is absent.
        XCTAssertTrue(source.contains("min(submittedLightCount, maxForwardLightsWithoutTiles)"))
        // Volumetrics evaluates lights per raymarch step and reads no tile list, so it keeps its own bound.
        XCTAssertTrue(source.contains("min((uint)frame.ambientColorAndLightCount.w, maxVolumetricLights)"))
        XCTAssertTrue(source.contains("lightTileHeaders"))
        XCTAssertTrue(source.contains("lightTileIndices"))
        XCTAssertTrue(source.contains("frame.forwardTileOptions"))
        XCTAssertTrue(source.contains("uint4 tileHeader = lightTileHeaders[tileIndex]"))
        XCTAssertTrue(source.contains("tileLightBase = tileHeader.x"))
        XCTAssertTrue(source.contains("tileLightCount = min(tileHeader.y, maxForwardLightsPerTile)"))
        XCTAssertFalse(source.contains("min((uint)frame.ambientColorAndLightCount.w, 8u)"))
        XCTAssertFalse(source.contains("tileIndex * maxForwardLightsPerTile"))
    }

    func testForwardShaderSamplesOpaqueSceneForRasterRefraction() throws {
        let source = try forwardShadingSource()

        XCTAssertTrue(source.contains("texture2d<float> refractiveSceneTexture [[texture(16)]]"))
        XCTAssertTrue(source.contains("sample_refracted_scene_color"))
        XCTAssertTrue(source.contains("refract(-viewDir, normal, 1.0 / ior)"))
        XCTAssertTrue(source.contains("frame.viewProj * float4(transmitted * distance, 0.0)"))
        XCTAssertTrue(source.contains("refractiveSceneTexture.get_width() > 1"))
        XCTAssertTrue(source.contains("outputColor += refractedColor * refractionWeight"))
    }

    func testForwardShaderExposesShaderMaterialABI() throws {
        let shaderURL = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .appendingPathComponent("../../../Sources/Metal/Shaders.metal")
            .standardizedFileURL
        let headerURL = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .appendingPathComponent("../../../Sources/Metal/ShaderCommon.h")
            .standardizedFileURL
        let shaderSource = try String(contentsOf: shaderURL, encoding: .utf8)
        let headerSource = try String(contentsOf: headerURL, encoding: .utf8)

        XCTAssertTrue(headerSource.contains("struct ShaderMaterialParameters"))
        XCTAssertTrue(shaderSource.contains("constant ShaderMaterialParameters& params [[buffer(5)]]"))
        XCTAssertTrue(shaderSource.contains("texture2d<float> texture0 [[texture(18)]]"))
        XCTAssertTrue(shaderSource.contains("f_atomic_test_shader_material"))
    }

    func testRasterRefractionCopiesOpaqueSceneBeforeTransparentPass() throws {
        // The forward/transparent graph passes moved into MetalFrameGraphBuilder.
        let rendererSourceURL = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .appendingPathComponent("../../../Sources/Metal/MetalFrameGraphBuilder.swift")
            .standardizedFileURL
        let rendererSource = try String(contentsOf: rendererSourceURL, encoding: .utf8)
        let opaqueRange = try XCTUnwrap(rendererSource.range(of: "layerMode: usesRefractionSplit ? .opaqueOnly : .all"))
        let copyRange = try XCTUnwrap(rendererSource.range(of: "copySceneColorToRefractionSource"))
        let transparentRange = try XCTUnwrap(rendererSource.range(of: "layerMode: .transparentOnly"))

        XCTAssertLessThan(
            rendererSource.distance(from: rendererSource.startIndex, to: opaqueRange.lowerBound),
            rendererSource.distance(from: rendererSource.startIndex, to: copyRange.lowerBound)
        )
        XCTAssertLessThan(
            rendererSource.distance(from: rendererSource.startIndex, to: copyRange.lowerBound),
            rendererSource.distance(from: rendererSource.startIndex, to: transparentRange.lowerBound)
        )
    }

    func testRasterTransparentPassUsesWeightedOITTargets() throws {
        let shaderSourceURL = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .appendingPathComponent("../../../Sources/Metal/Shaders.metal")
            .standardizedFileURL
        let shaderSource = try String(contentsOf: shaderSourceURL, encoding: .utf8)

        XCTAssertTrue(shaderSource.contains("struct OITFragmentOut"))
        XCTAssertTrue(shaderSource.contains("float4 accumulation [[color(0)]]"))
        XCTAssertTrue(shaderSource.contains("float revealage [[color(1)]]"))
        XCTAssertTrue(shaderSource.contains("fragment OITFragmentOut f_main_oit"))
        XCTAssertTrue(shaderSource.contains("return encode_weighted_oit(shaded, in.position.z)"))

        let postSourceURL = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .appendingPathComponent("../../../Sources/Metal/PostProcess.metal")
            .standardizedFileURL
        let postSource = try String(contentsOf: postSourceURL, encoding: .utf8)

        XCTAssertTrue(postSource.contains("composite_weighted_oit"))
        XCTAssertTrue(postSource.contains("texture2d<float> oitAccumulation [[texture(1)]]"))
        XCTAssertTrue(postSource.contains("texture2d<float> oitRevealage [[texture(2)]]"))
        XCTAssertTrue(postSource.contains("opaqueColor * revealage + transparentColor * (1.0 - revealage)"))

        let factorySourceURL = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .appendingPathComponent("../../../Sources/Metal/MetalPipelineFactory.swift")
            .standardizedFileURL
        let factorySource = try String(contentsOf: factorySourceURL, encoding: .utf8)

        XCTAssertTrue(factorySource.contains("makeForwardWeightedOITPipelineState"))
        XCTAssertTrue(factorySource.contains("descriptor.colorAttachments[0].pixelFormat = .rgba16Float"))
        XCTAssertTrue(factorySource.contains("descriptor.colorAttachments[1].pixelFormat = .r8Unorm"))
        XCTAssertTrue(factorySource.contains("destinationRGBBlendFactor = .oneMinusSourceColor"))

        // The weighted-OIT graph passes moved into MetalFrameGraphBuilder.
        let rendererSourceURL = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .appendingPathComponent("../../../Sources/Metal/MetalFrameGraphBuilder.swift")
            .standardizedFileURL
        let rendererSource = try String(contentsOf: rendererSourceURL, encoding: .utf8)

        // The pool-resolved weighted-OIT targets and the failure/binding state the graph closures
        // share now live on `MetalFrameContext`, so the guard tracks `context.oitTargets`.
        XCTAssertTrue(rendererSource.contains("context.oitTargets = MetalRasterPostProcessPass.WeightedOITTargets("))
        XCTAssertTrue(rendererSource.contains("makeWeightedOITRenderPassDescriptor"))
        // HDR ordering: post composes OIT only when the `oitCompose` node did not already fold
        // the transparent layer into the HDR scene color before the TAA resolve.
        XCTAssertTrue(rendererSource.contains("let postOITTargets = usesWeightedOIT && !context.oitComposedIntoScene"))
        XCTAssertTrue(rendererSource.contains("weightedOITTargets: postOITTargets"))
    }

    func testRasterPostProcessUsesConservativeBloomBeforeEditorOverlays() throws {
        let metalSourceURL = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .appendingPathComponent("../../../Sources/Metal/PostProcess.metal")
            .standardizedFileURL
        let metalSource = try String(contentsOf: metalSourceURL, encoding: .utf8)

        XCTAssertTrue(metalSource.contains("f_raster_bloom_composite"))
        XCTAssertTrue(metalSource.contains("smoothstep(threshold, threshold + softKnee, luminance)"))
        XCTAssertTrue(metalSource.contains("post.bloomParams.z"))
        XCTAssertTrue(metalSource.contains("min(occluded + bloom, float3(1.0))"))

        // The post + editor-chrome graph passes moved into MetalFrameGraphBuilder;
        // the invariant is unchanged — the `post` node is added before the `editorChrome`
        // node, so post-processing runs before the editor overlays composited on top.
        let rendererSourceURL = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .appendingPathComponent("../../../Sources/Metal/MetalFrameGraphBuilder.swift")
            .standardizedFileURL
        let rendererSource = try String(contentsOf: rendererSourceURL, encoding: .utf8)
        let postRange = try XCTUnwrap(rendererSource.range(of: "graph.addPass(\"post\""))
        let selectionRange = try XCTUnwrap(rendererSource.range(of: "graph.addPass(\"editorChrome\""))
        XCTAssertLessThan(
            rendererSource.distance(from: rendererSource.startIndex, to: postRange.lowerBound),
            rendererSource.distance(from: rendererSource.startIndex, to: selectionRange.lowerBound)
        )
    }

    func testForwardShaderAppliesAtmosphericFogBeforeToneMapping() throws {
        let source = try forwardShadingSource()

        XCTAssertTrue(source.contains("float3 apply_fog("))
        XCTAssertTrue(source.contains("frame.fogParams"))
        XCTAssertTrue(source.contains("frame.fogColorAndDensity"))
        // Fog wraps the shaded radiance, and the tone-map transform runs on the fogged result.
        XCTAssertTrue(source.contains("shaded = apply_fog(shaded, worldPos, frame)"))
        XCTAssertTrue(source.contains("apply_view_transform(shaded, frame)"))
    }

    func testForwardShaderAppliesVolumetricsBeforeAtmosphericFog() throws {
        let source = try forwardShadingSource()

        XCTAssertTrue(source.contains("static float3 apply_volumetric_medium("))
        XCTAssertTrue(source.contains("frame.volumetricParams"))
        XCTAssertTrue(source.contains("light.volumetricData.x"))
        XCTAssertTrue(source.contains("shaded = apply_fog(shaded, worldPos, frame)"))
    }

    /// The inline forward path and the deferred reduced-resolution pass must evaluate one shared
    /// integrator (`integrate_volumetric_medium`) with the same per-pixel jittered step offset, so
    /// deferred and inline output agree and `jitterStrength = 0` reproduces centered sampling.
    func testVolumetricIntegratorIsSharedAndJittered() throws {
        let source = try forwardShadingSource()
        XCTAssertTrue(source.contains("static float4 integrate_volumetric_medium("))
        XCTAssertTrue(source.contains("float travel = interval.x + (float(i) + stepOffset01) * stepLength"))
        XCTAssertTrue(source.contains("static inline float interleaved_gradient_noise("))
        XCTAssertTrue(source.contains("mix(0.5, interleaved_gradient_noise(pixel), strength)"))
        // The inline wrapper delegates to the shared integrator (no second march).
        XCTAssertTrue(source.contains("return linearColor * medium.a + medium.rgb"))
        // Both shade_surface applications derive their offset from the fragment coordinate.
        XCTAssertTrue(source.contains("volumetric_step_offset(fragCoord.xy, frame)"))

        let shadersURL = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .appendingPathComponent("../../../Sources/Metal/Shaders.metal")
            .standardizedFileURL
        let shaders = try String(contentsOf: shadersURL, encoding: .utf8)
        // The deferred pass marches the same integral against the resolved opaque depth, writing
        // premultiplied in-scatter + coverage; sky pixels (depth >= 1) unproject at the far plane
        // and march to the medium's maxDistance so shafts/haze read against openings.
        XCTAssertTrue(shaders.contains("fragment VolumetricFragmentOut f_volumetric("))
        XCTAssertTrue(shaders.contains("integrate_volumetric_medium(worldPos,"))
        XCTAssertTrue(shaders.contains("volumetric_step_offset(in.position.xy, frame)"))
        XCTAssertTrue(shaders.contains("if (frame.volumetricParams.x < 0.5)"))
        XCTAssertTrue(shaders.contains("float unprojectedDepth = min(depth, 0.99999)"))
        XCTAssertTrue(shaders.contains("float4(medium.rgb, saturate(1.0 - medium.a))"))
    }

    func testForwardShaderAppliesSpecularAntialiasingToBaseAndClearcoatLobes() throws {
        let source = try forwardShadingSource()

        XCTAssertTrue(source.contains("static float specular_antialias_roughness("))
        XCTAssertTrue(source.contains("frame.specularAAOptions"))
        XCTAssertTrue(source.contains("specularRoughness = specular_antialias_roughness(roughness, N, frame)"))
        XCTAssertTrue(source.contains("clearcoatSpecularRoughness = specular_antialias_roughness(clearcoatRoughness, N, frame)"))
        XCTAssertTrue(source.contains("distribution_ggx(NdotH, specularRoughness)"))
        XCTAssertTrue(source.contains("distribution_ggx(NdotH, clearcoatSpecularRoughness)"))
    }

    func testRasterPostAppliesColorGradeAfterBloomComposite() throws {
        let metalSourceURL = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .appendingPathComponent("../../../Sources/Metal/PostProcess.metal")
            .standardizedFileURL
        let metalSource = try String(contentsOf: metalSourceURL, encoding: .utf8)

        XCTAssertTrue(metalSource.contains("struct RasterPostUniforms"))
        XCTAssertTrue(metalSource.contains("float raster_ssao_factor("))
        XCTAssertTrue(metalSource.contains("depth2d<float> sceneDepth [[texture(3)]]"))
        XCTAssertTrue(metalSource.contains("post.aoParams.x <= 0.5"))
        // World-radius AO mode branches off the appended aoWorldParams flag and routes to the
        // horizon-slice kernel (the paired-sample world heuristic failed view-distance invariance
        // and was removed; pixel mode keeps the legacy estimator for byte identity).
        XCTAssertTrue(metalSource.contains("post.aoWorldParams.x > 0.5"))
        XCTAssertTrue(metalSource.contains("float raster_gtao_factor("))
        XCTAssertTrue(metalSource.contains("float3 apply_color_grade("))
        XCTAssertTrue(metalSource.contains("post.gradeParams.x > 0.5"))
        // AO affects only the opaque indirect contribution, before bloom and the colour grade.
        let occlusion = try XCTUnwrap(metalSource.range(of: "occluded -= max(centerColor - foreground"))
        let bloom = try XCTUnwrap(metalSource.range(of: "min(occluded + bloom, float3(1.0))"))
        let grade = try XCTUnwrap(metalSource.range(of: "composited = apply_color_grade("))
        XCTAssertLessThan(occlusion.lowerBound, bloom.lowerBound)
        XCTAssertLessThan(bloom.lowerBound, grade.lowerBound)
        // Reduced-resolution AO: the composite upsamples the reduced factor when aoUpsampleParams
        // selects it (mode > 0), otherwise it estimates AO inline at full resolution.
        XCTAssertTrue(metalSource.contains("kernel void k_raster_ao_reduced("))
        XCTAssertTrue(metalSource.contains("float raster_ssao_upsample("))
        XCTAssertTrue(metalSource.contains("texture2d<float> aoTexture [[texture(5)]]"))
        XCTAssertTrue(metalSource.contains("post.aoUpsampleParams.x > 0.5"))
    }

    func testMaterialUniformsEncodePortalBackdropLayers() {
        let material = PortalBackdropMaterial(
            layers: [
                PortalBackdropLayer(
                    texture: TextureReference.file(URL(fileURLWithPath: "/tmp/backdrop-base.png")),
                    scrollVelocity: Vector2(0.1, 0.2),
                    opacity: 0.75,
                    uvTransform: MaterialUVTransform(offset: Vector2(0.25, 0.5), scale: Vector2(2, 3))
                ),
                PortalBackdropLayer(
                    texture: TextureReference.file(URL(fileURLWithPath: "/tmp/backdrop-overlay.png")),
                    scrollVelocity: Vector2(-0.05, 0.15),
                    opacity: 0.4,
                    uvTransform: MaterialUVTransform(offset: Vector2(0.75, 0.125), scale: Vector2(4, 5))
                )
            ],
            fallbackColor: Vector3(0.1, 0.2, 0.3),
            colorEncoding: .linear
        )

        let uniforms = MaterialUniforms.portalBackdrop(
            material: material,
            hasLayer0Texture: true,
            hasLayer1Texture: false
        )

        XCTAssertEqual(uniforms.color, SIMD4<Float>(0.1, 0.2, 0.3, 1))
        XCTAssertEqual(uniforms.flags, .zero)
        XCTAssertEqual(uniforms.extra, SIMD4<Float>(1, 0, 0, 0))
        XCTAssertEqual(uniforms.backdropOptions, SIMD4<Float>(1, 0, 0, 2))
        XCTAssertEqual(uniforms.backdropLayer0Transform, SIMD4<Float>(0.25, 0.5, 2, 3))
        XCTAssertEqual(uniforms.backdropLayer0ScrollOpacity, SIMD4<Float>(0.1, 0.2, 0.75, 1))
        XCTAssertEqual(uniforms.backdropLayer1Transform, SIMD4<Float>(0.75, 0.125, 4, 5))
        XCTAssertEqual(uniforms.backdropLayer1ScrollOpacity, SIMD4<Float>(-0.05, 0.15, 0.4, 0))
    }

    func testRasterFrameUniformsAlignment() {
        // 1008 → 1024: `viewTransformOptions` appended (never reordered) for the HDR
        // render-space ordering flag; `.zero` default keeps display-referred callers byte-identical.
        // 1024 → 1040: `ssgiOptions` appended for the screen-space GI injection;
        // `.zero` default keeps SSGI-off frames byte-identical.
        // 1040 → 1056 (area-light PCSS): `spotShadowAreaRadii` appended for the
        // shadow-map fallback; `.zero` keeps ordinary spot shadows byte-identical.
        // Ozone absorption/shell thickness is append-only after every established frame field.
        // 1072 → 1248: scene and sky inputs for shader materials appended after atmosphereOzone.
        // 1248 → 1280: the directional cascades' wrap offsets appended after the sky inputs.
        // 1280 → 1296: the section cut's bound appended after them.
        // 1296 → 1392: the sky-occlusion matrix and two parameter slots appended after it.
        // 1392 → 1456: the probe volume's four grid slots.
        // 1456 → 1520: where each cascade's lookups can meet a caster.
        // 1520 → 1536: reflection injection.
        // 1536 → 1552: the scene lightmap's parameters.
        // 1552 → 1568: the directional lights' scale under cover.
        // 1568 → 1712: where the shadow maps stand in for the cached surface shadows.
        // 1712 → 1760: interior daylight (the sky layer and the room grid).
        // 1760 → 1920: optional volumetric bounds and footprint.
        // 1920 → 1936: gains on the light in a room.
        XCTAssertEqual(MemoryLayout<RasterFrameUniformsLayout>.size, 1936)
        XCTAssertEqual(MemoryLayout<RasterFrameUniformsLayout>.stride, 1936)
        XCTAssertEqual(MemoryLayout<RasterFrameUniformsLayout>.offset(of: \.volumetricFootprint), 1792)
        XCTAssertEqual(MemoryLayout<RasterFrameUniformsLayout>.offset(of: \.volumetricBoundsMin), 1760)
        XCTAssertEqual(MemoryLayout<RasterFrameUniformsLayout>.offset(of: \.volumetricBoundsMax), 1776)
        XCTAssertEqual(MemoryLayout<RasterFrameUniformsLayout>.alignment, 16)

        XCTAssertEqual(MemoryLayout<RasterFrameUniformsLayout>.offset(of: \.viewProj), 0)
        XCTAssertEqual(MemoryLayout<RasterFrameUniformsLayout>.offset(of: \.cameraPositionAndTime), 64)
        XCTAssertEqual(MemoryLayout<RasterFrameUniformsLayout>.offset(of: \.ambientColorAndLightCount), 80)
        XCTAssertEqual(MemoryLayout<RasterFrameUniformsLayout>.offset(of: \.rendererOptions), 96)
        XCTAssertEqual(MemoryLayout<RasterFrameUniformsLayout>.offset(of: \.environmentLighting), 112)
        XCTAssertEqual(MemoryLayout<RasterFrameUniformsLayout>.offset(of: \.environmentSpecularLighting), 128)
        XCTAssertEqual(MemoryLayout<RasterFrameUniformsLayout>.offset(of: \.shadowCascade0), 144)
        XCTAssertEqual(MemoryLayout<RasterFrameUniformsLayout>.offset(of: \.shadowCascade1), 208)
        XCTAssertEqual(MemoryLayout<RasterFrameUniformsLayout>.offset(of: \.shadowCascade2), 272)
        XCTAssertEqual(MemoryLayout<RasterFrameUniformsLayout>.offset(of: \.shadowCascade3), 336)
        XCTAssertEqual(MemoryLayout<RasterFrameUniformsLayout>.offset(of: \.shadowCascadeSplits), 400)
        XCTAssertEqual(MemoryLayout<RasterFrameUniformsLayout>.offset(of: \.shadowCascadeTexelSizes), 416)
        XCTAssertEqual(MemoryLayout<RasterFrameUniformsLayout>.offset(of: \.shadowOptions), 432)
        XCTAssertEqual(MemoryLayout<RasterFrameUniformsLayout>.offset(of: \.shadowParameters), 448)
        XCTAssertEqual(MemoryLayout<RasterFrameUniformsLayout>.offset(of: \.cameraForward), 464)
        XCTAssertEqual(MemoryLayout<RasterFrameUniformsLayout>.offset(of: \.iblParameters), 480)
        XCTAssertEqual(MemoryLayout<RasterFrameUniformsLayout>.offset(of: \.spotShadowViewProj0), 496)
        XCTAssertEqual(MemoryLayout<RasterFrameUniformsLayout>.offset(of: \.spotShadowViewProj1), 560)
        XCTAssertEqual(MemoryLayout<RasterFrameUniformsLayout>.offset(of: \.spotShadowViewProj2), 624)
        XCTAssertEqual(MemoryLayout<RasterFrameUniformsLayout>.offset(of: \.spotShadowViewProj3), 688)
        XCTAssertEqual(MemoryLayout<RasterFrameUniformsLayout>.offset(of: \.spotShadowParams), 752)
        XCTAssertEqual(MemoryLayout<RasterFrameUniformsLayout>.offset(of: \.forwardTileOptions), 768)
        XCTAssertEqual(MemoryLayout<RasterFrameUniformsLayout>.offset(of: \.fogColorAndDensity), 784)
        XCTAssertEqual(MemoryLayout<RasterFrameUniformsLayout>.offset(of: \.fogParams), 800)
        XCTAssertEqual(MemoryLayout<RasterFrameUniformsLayout>.offset(of: \.volumetricParams), 816)
        XCTAssertEqual(MemoryLayout<RasterFrameUniformsLayout>.offset(of: \.volumetricAmbient), 832)
        XCTAssertEqual(MemoryLayout<RasterFrameUniformsLayout>.offset(of: \.volumetricOptions), 848)
        XCTAssertEqual(MemoryLayout<RasterFrameUniformsLayout>.offset(of: \.specularAAOptions), 864)
        XCTAssertEqual(MemoryLayout<RasterFrameUniformsLayout>.offset(of: \.atmosphereEnabledRadii), 880)
        XCTAssertEqual(MemoryLayout<RasterFrameUniformsLayout>.offset(of: \.atmosphereRayleigh), 896)
        XCTAssertEqual(MemoryLayout<RasterFrameUniformsLayout>.offset(of: \.atmosphereMie), 912)
        XCTAssertEqual(MemoryLayout<RasterFrameUniformsLayout>.offset(of: \.atmospherePlanetCenter), 928)
        XCTAssertEqual(MemoryLayout<RasterFrameUniformsLayout>.offset(of: \.volumetricRender), 944)
        // Section-cut appended slots: after volumetricRender, never reordered.
        XCTAssertEqual(MemoryLayout<RasterFrameUniformsLayout>.offset(of: \.clipPlane), 960)
        XCTAssertEqual(MemoryLayout<RasterFrameUniformsLayout>.offset(of: \.clipCapColorAndEnabled), 976)
        XCTAssertEqual(MemoryLayout<RasterFrameUniformsLayout>.offset(of: \.rtShadowOptions), 992)
        // HDR ordering appended slot: after rtShadowOptions, never reordered.
        XCTAssertEqual(MemoryLayout<RasterFrameUniformsLayout>.offset(of: \.viewTransformOptions), 1008)
        // SSGI appended slot: after viewTransformOptions, never reordered.
        XCTAssertEqual(MemoryLayout<RasterFrameUniformsLayout>.offset(of: \.ssgiOptions), 1024)
        // Area-light PCSS appended slot: after ssgiOptions, never reordered.
        XCTAssertEqual(MemoryLayout<RasterFrameUniformsLayout>.offset(of: \.spotShadowAreaRadii), 1040)
        XCTAssertEqual(MemoryLayout<RasterFrameUniformsLayout>.offset(of: \.atmosphereOzone), 1056)
        // Scene and sky inputs, appended.
        XCTAssertEqual(MemoryLayout<RasterFrameUniformsLayout>.offset(of: \.inverseViewProj), 1072)
        XCTAssertEqual(MemoryLayout<RasterFrameUniformsLayout>.offset(of: \.viewportSize), 1136)
        XCTAssertEqual(MemoryLayout<RasterFrameUniformsLayout>.offset(of: \.sceneInputs), 1152)
        XCTAssertEqual(MemoryLayout<RasterFrameUniformsLayout>.offset(of: \.skyZenith), 1168)
        XCTAssertEqual(MemoryLayout<RasterFrameUniformsLayout>.offset(of: \.skySunColor), 1232)
        // Wrapped directional cascades, appended.
        XCTAssertEqual(MemoryLayout<RasterFrameUniformsLayout>.offset(of: \.shadowCascadeWrapU), 1248)
        XCTAssertEqual(MemoryLayout<RasterFrameUniformsLayout>.offset(of: \.shadowCascadeWrapV), 1264)
        // The section cut's bound, appended.
        XCTAssertEqual(MemoryLayout<RasterFrameUniformsLayout>.offset(of: \.clipBound), 1280)
        // Sky occlusion, appended.
        XCTAssertEqual(MemoryLayout<RasterFrameUniformsLayout>.offset(of: \.skyOcclusionViewProj), 1296)
        XCTAssertEqual(MemoryLayout<RasterFrameUniformsLayout>.offset(of: \.skyOcclusionParams), 1360)
        XCTAssertEqual(MemoryLayout<RasterFrameUniformsLayout>.offset(of: \.skyOcclusionDepth), 1376)
        // Probe volume, appended.
        XCTAssertEqual(MemoryLayout<RasterFrameUniformsLayout>.offset(of: \.probeVolumeOrigin), 1392)
        XCTAssertEqual(MemoryLayout<RasterFrameUniformsLayout>.offset(of: \.probeVolumeParams), 1440)
        // Directional casters, appended.
        XCTAssertEqual(MemoryLayout<RasterFrameUniformsLayout>.offset(of: \.shadowCascadeCasterReach0), 1456)
        XCTAssertEqual(MemoryLayout<RasterFrameUniformsLayout>.offset(of: \.shadowCascadeCasterReach3), 1504)
        // Reflection injection, appended.
        XCTAssertEqual(MemoryLayout<RasterFrameUniformsLayout>.offset(of: \.reflectionOptions), 1520)
        // Scene lightmap, appended.
        XCTAssertEqual(MemoryLayout<RasterFrameUniformsLayout>.offset(of: \.lightmapParams), 1536)
        // Sky occlusion's light, appended.
        XCTAssertEqual(MemoryLayout<RasterFrameUniformsLayout>.offset(of: \.skyOcclusionLight), 1552)
        // Surface shadow regions, appended.
        XCTAssertEqual(MemoryLayout<RasterFrameUniformsLayout>.offset(of: \.surfaceShadowRegionParams), 1568)
        XCTAssertEqual(MemoryLayout<RasterFrameUniformsLayout>.offset(of: \.surfaceShadowRegion7), 1696)
        XCTAssertEqual(MemoryLayout<RasterFrameUniformsLayout>.offset(of: \.interiorDaylightParams), 1712)
        XCTAssertEqual(MemoryLayout<RasterFrameUniformsLayout>.offset(of: \.interiorDaylightHeights), 1744)

        // The mirror must stay byte-identical to the real GPU struct for this test to mean anything.
        XCTAssertEqual(MemoryLayout<GPUFrameUniforms>.stride, MemoryLayout<RasterFrameUniformsLayout>.stride)
    }

    func testShaderMaterialFrameABIAliasesFrameUniformsAtmosphereBlock() throws {
        // The public `ShaderMaterialFrame` (buffer(1)) is a documented view of the *full* frame-uniform
        // buffer the engine binds. Its leading header stays put, and the appended atmosphere block must alias
        // the real `GPUFrameUniforms` atmosphere fields byte-for-byte so a custom transparent fragment can call
        // `atomic_aerial_perspective` against buffer(1) directly.
        XCTAssertEqual(MemoryLayout<ShaderMaterialFrameLayout>.stride, MemoryLayout<GPUFrameUniforms>.stride)
        XCTAssertEqual(MemoryLayout<ShaderMaterialFrameLayout>.alignment, 16)

        // Leading header, unchanged from the original 3-field ABI.
        XCTAssertEqual(MemoryLayout<ShaderMaterialFrameLayout>.offset(of: \.viewProj), 0)
        XCTAssertEqual(MemoryLayout<ShaderMaterialFrameLayout>.offset(of: \.cameraPositionAndTime), 64)
        XCTAssertEqual(MemoryLayout<ShaderMaterialFrameLayout>.offset(of: \.ambientColorAndLightCount), 80)

        // Appended atmosphere block, aliased at the true GPUFrameUniforms offsets.
        XCTAssertEqual(MemoryLayout<ShaderMaterialFrameLayout>.offset(of: \.atmosphereEnabledRadii), 880)
        XCTAssertEqual(MemoryLayout<ShaderMaterialFrameLayout>.offset(of: \.atmosphereRayleigh), 896)
        XCTAssertEqual(MemoryLayout<ShaderMaterialFrameLayout>.offset(of: \.atmosphereMie), 912)
        XCTAssertEqual(MemoryLayout<ShaderMaterialFrameLayout>.offset(of: \.atmospherePlanetCenter), 928)
        XCTAssertEqual(MemoryLayout<ShaderMaterialFrameLayout>.offset(of: \.spotShadowAreaRadii), 1040)
        XCTAssertEqual(MemoryLayout<ShaderMaterialFrameLayout>.offset(of: \.atmosphereOzone), 1056)
        XCTAssertEqual(MemoryLayout<ShaderMaterialFrameLayout>.offset(of: \.inverseViewProj),
                       MemoryLayout<RasterFrameUniformsLayout>.offset(of: \.inverseViewProj))
        XCTAssertEqual(MemoryLayout<ShaderMaterialFrameLayout>.offset(of: \.skySunColor),
                       MemoryLayout<RasterFrameUniformsLayout>.offset(of: \.skySunColor))
        XCTAssertEqual(
            MemoryLayout<ShaderMaterialFrameLayout>.offset(of: \.atmosphereEnabledRadii),
            MemoryLayout<RasterFrameUniformsLayout>.offset(of: \.atmosphereEnabledRadii)
        )
        XCTAssertEqual(
            MemoryLayout<ShaderMaterialFrameLayout>.offset(of: \.spotShadowAreaRadii),
            MemoryLayout<RasterFrameUniformsLayout>.offset(of: \.spotShadowAreaRadii)
        )
    }

    func testShaderMaterialABIHeaderDeclaresAerialPerspectiveHelpers() throws {
        let metalDirectory = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .appendingPathComponent("../../../Sources/Metal")
            .standardizedFileURL
        let abiHeader = try String(
            contentsOf: metalDirectory.appendingPathComponent("AtomicShaderMaterial.h"), encoding: .utf8)
        let sharedHeader = try String(
            contentsOf: metalDirectory.appendingPathComponent("AtomicAerialPerspective.h"), encoding: .utf8)
        let engineHeader = try String(
            contentsOf: metalDirectory.appendingPathComponent("AtomicForwardShading.h"), encoding: .utf8)

        // ShaderMaterialFrame carries the atmosphere block the helper needs.
        XCTAssertTrue(abiHeader.contains("float4 atmosphereEnabledRadii"))
        XCTAssertTrue(abiHeader.contains("float4 atmosphereRayleigh"))
        XCTAssertTrue(abiHeader.contains("float4 atmosphereMie"))
        XCTAssertTrue(abiHeader.contains("float4 atmospherePlanetCenter"))
        XCTAssertTrue(abiHeader.contains("float4 atmosphereOzone"))
        XCTAssertTrue(abiHeader.contains("_reservedForwardBlock[49]"))
        XCTAssertTrue(abiHeader.contains("float4 spotShadowAreaRadii"))
        XCTAssertTrue(abiHeader.contains("texture(29)"))

        // Public helper is declared and delegates to the shared core (no copy-pasted march).
        XCTAssertTrue(abiHeader.contains("constant ShaderMaterialFrame& frame"))
        XCTAssertTrue(abiHeader.contains("atomic_aerial_perspective_core("))
        XCTAssertFalse(abiHeader.contains("for (int i = 0; i < kSteps"))

        // The march lives once, in the shared struct-free header, and the engine path delegates to it too.
        XCTAssertTrue(sharedHeader.contains("atomic_aerial_perspective_core("))
        XCTAssertTrue(sharedHeader.contains("for (int i = 0; i < kSteps"))
        XCTAssertTrue(sharedHeader.contains("ozoneAbsorption * dO"))
        XCTAssertTrue(sharedHeader.contains("multipleScatteringLUT.sample"))
        XCTAssertTrue(sharedHeader.contains("multipleDaylight"))
        let environmentSource = try String(
            contentsOf: metalDirectory.appendingPathComponent("Environment.metal"), encoding: .utf8)
        XCTAssertTrue(environmentSource.contains("float multipleDaylight = smoothstep(-0.08, 0.08"))
        // V2 LUT transport (ad616393): the engine delegates to the froxel-LUT core, which itself
        // falls back to the inline march core when the LUTs are 1x1x1 placeholders — same math, no
        // drift. The guard tracks the delegation, not the pre-V2 core name.
        XCTAssertTrue(engineHeader.contains("return atomic_aerial_perspective_lut_core("))
        XCTAssertFalse(engineHeader.contains("float phaseR = (3.0 / (16.0 * pi))"))
    }

    func testSkyUniformsAlignmentAndProceduralLayerShader() throws {
        XCTAssertEqual(MemoryLayout<GPUSkyUniforms>.size, 384)
        XCTAssertEqual(MemoryLayout<GPUSkyUniforms>.stride, 384)
        XCTAssertEqual(MemoryLayout<GPUSkyUniforms>.alignment, 16)
        XCTAssertEqual(MemoryLayout<GPUSkyUniforms>.offset(of: \.inverseViewProj), 0)
        XCTAssertEqual(MemoryLayout<GPUSkyUniforms>.offset(of: \.cameraPosition), 64)
        XCTAssertEqual(MemoryLayout<GPUSkyUniforms>.offset(of: \.zenithColor), 80)
        XCTAssertEqual(MemoryLayout<GPUSkyUniforms>.offset(of: \.horizonColor), 96)
        XCTAssertEqual(MemoryLayout<GPUSkyUniforms>.offset(of: \.groundColor), 112)
        XCTAssertEqual(MemoryLayout<GPUSkyUniforms>.offset(of: \.sunDirection), 128)
        XCTAssertEqual(MemoryLayout<GPUSkyUniforms>.offset(of: \.sunColor), 144)
        XCTAssertEqual(MemoryLayout<GPUSkyUniforms>.offset(of: \.environment), 160)
        XCTAssertEqual(MemoryLayout<GPUSkyUniforms>.offset(of: \.stars), 176)
        XCTAssertEqual(MemoryLayout<GPUSkyUniforms>.offset(of: \.starColorSeed), 192)
        XCTAssertEqual(MemoryLayout<GPUSkyUniforms>.offset(of: \.noiseLayer0), 208)
        XCTAssertEqual(MemoryLayout<GPUSkyUniforms>.offset(of: \.noiseLayer0ColorMode), 224)
        XCTAssertEqual(MemoryLayout<GPUSkyUniforms>.offset(of: \.noiseLayer0MotionSeedSoftness), 240)
        XCTAssertEqual(MemoryLayout<GPUSkyUniforms>.offset(of: \.noiseLayer1), 256)
        XCTAssertEqual(MemoryLayout<GPUSkyUniforms>.offset(of: \.noiseLayer1ColorMode), 272)
        XCTAssertEqual(MemoryLayout<GPUSkyUniforms>.offset(of: \.noiseLayer1MotionSeedSoftness), 288)
        XCTAssertEqual(MemoryLayout<GPUSkyUniforms>.offset(of: \.atmosphereEnabledRadii), 304)
        XCTAssertEqual(MemoryLayout<GPUSkyUniforms>.offset(of: \.atmosphereRayleigh), 320)
        XCTAssertEqual(MemoryLayout<GPUSkyUniforms>.offset(of: \.atmosphereMie), 336)
        XCTAssertEqual(MemoryLayout<GPUSkyUniforms>.offset(of: \.atmospherePlanetCenter), 352)
        XCTAssertEqual(MemoryLayout<GPUSkyUniforms>.offset(of: \.atmosphereOzone), 368)

        let sourceURL = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .appendingPathComponent("../../../Sources/Metal/Sky.metal")
            .standardizedFileURL
        let source = try String(contentsOf: sourceURL, encoding: .utf8)
        XCTAssertTrue(source.contains("float3 procedural_sky_stars"))
        XCTAssertTrue(source.contains("sky_hash21(cell, seed)"))
        XCTAssertTrue(source.contains("float3 procedural_sky_noise_layer"))
        XCTAssertTrue(source.contains("sky_fbm(animatedUV * max(params.y, 0.1)"))
        XCTAssertTrue(source.contains("color += procedural_sky_stars(skyUV, sky)"))
        XCTAssertTrue(source.contains("float4 atmosphereOzone;"))
        XCTAssertTrue(source.contains("atmosphereMultipleScatteringLUT [[texture(4)]]"))
        XCTAssertTrue(source.contains("float multipleDaylight = smoothstep(-0.08, 0.08, muSun)"))
    }

    func testRasterPostUniformsAlignment() {
        // 128 → 144: `aoTechniqueParams` appended (never reordered) for the SSAO/GTAO
        // technique selector; `.zero` default keeps pre-item-25 callers byte-identical.
        // 144 → 160: `viewTransformParams` appended for the deferred view transform
        // (HDR ordering); `.zero` default keeps the display-referred composite byte-identical.
        // 160 → 176: `vignette` appended (shared raster + PT still); `.zero` (intensity 0)
        // default is a shader no-op, so the raster path is byte-identical.
        XCTAssertEqual(MemoryLayout<GPURasterPostUniforms>.size, 176)
        XCTAssertEqual(MemoryLayout<GPURasterPostUniforms>.stride, 176)
        XCTAssertEqual(MemoryLayout<GPURasterPostUniforms>.alignment, 16)
        XCTAssertEqual(MemoryLayout<GPURasterPostUniforms>.offset(of: \.tintAndSaturation), 0)
        XCTAssertEqual(MemoryLayout<GPURasterPostUniforms>.offset(of: \.gradeParams), 16)
        XCTAssertEqual(MemoryLayout<GPURasterPostUniforms>.offset(of: \.aoParams), 32)
        XCTAssertEqual(MemoryLayout<GPURasterPostUniforms>.offset(of: \.bloomParams), 48)
        XCTAssertEqual(MemoryLayout<GPURasterPostUniforms>.offset(of: \.bloomOptions), 64)
        XCTAssertEqual(MemoryLayout<GPURasterPostUniforms>.offset(of: \.aoWorldParams), 80)
        XCTAssertEqual(MemoryLayout<GPURasterPostUniforms>.offset(of: \.aoDepthParams), 96)
        XCTAssertEqual(MemoryLayout<GPURasterPostUniforms>.offset(of: \.aoUpsampleParams), 112)
        XCTAssertEqual(MemoryLayout<GPURasterPostUniforms>.offset(of: \.aoTechniqueParams), 128)
        XCTAssertEqual(MemoryLayout<GPURasterPostUniforms>.offset(of: \.viewTransformParams), 144)
        XCTAssertEqual(MemoryLayout<GPURasterPostUniforms>.offset(of: \.vignette), 160)
    }

    func testSSGIUniformsAlignmentAndShaderMirror() throws {
        // Swift ↔ MSL layout guard for the screen-space GI passes.
        XCTAssertEqual(MemoryLayout<GPUSSGIUniforms>.size, 192)
        XCTAssertEqual(MemoryLayout<GPUSSGIUniforms>.stride, 192)
        XCTAssertEqual(MemoryLayout<GPUSSGIUniforms>.alignment, 16)
        XCTAssertEqual(MemoryLayout<GPUSSGIUniforms>.offset(of: \.viewProj), 0)
        XCTAssertEqual(MemoryLayout<GPUSSGIUniforms>.offset(of: \.invViewProj), 64)
        XCTAssertEqual(MemoryLayout<GPUSSGIUniforms>.offset(of: \.cameraPos), 128)
        XCTAssertEqual(MemoryLayout<GPUSSGIUniforms>.offset(of: \.params0), 144)
        XCTAssertEqual(MemoryLayout<GPUSSGIUniforms>.offset(of: \.params1), 160)
        XCTAssertEqual(MemoryLayout<GPUSSGIUniforms>.offset(of: \.depthParams), 176)

        // The MSL mirror and the algorithm's load-bearing pieces stay present in SSGI.metal:
        // cosine-weighted hemisphere sampling, velocity reprojection, min-max rectification, the
        // Karis-weighted feedback, and the depth-aware upsample.
        let sourceURL = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .appendingPathComponent("../../../Sources/Metal/SSGI.metal")
            .standardizedFileURL
        let source = try String(contentsOf: sourceURL, encoding: .utf8)
        XCTAssertTrue(source.contains("struct SSGIUniforms"))
        XCTAssertTrue(source.contains("fragment SSGITargets f_ssgi_gather"))
        XCTAssertTrue(source.contains("fragment SSGITargets f_ssgi_temporal"))
        XCTAssertTrue(source.contains("fragment float4 f_ssgi_upsample"))
        XCTAssertTrue(source.contains("float sinTheta = sqrt(xi.y);"), "cosine-weighted hemisphere sampling")
        XCTAssertTrue(source.contains("float2 xi = fract(float2(0.7548776662, 0.5698402910)"),
                      "decorrelated R2 sample pair (one noise value for both dimensions banded)")
        XCTAssertTrue(source.contains("uv = (floor(in.uv * depthDims) + 0.5) / depthDims;"),
                      "half-resolution depth-lattice snap")
        XCTAssertTrue(source.contains("motion / float2(motionTexture.get_width()"), "velocity reprojection")
        XCTAssertTrue(source.contains("clamp(reprojected, minBox, maxBox)"), "temporal rectification")
        XCTAssertTrue(source.contains("1.0 + ssgi_luminance"), "Karis-weighted HDR feedback")
        XCTAssertTrue(source.contains("exp(-abs(tapMetric - centerMetric)"), "depth-aware upsample")

        // The gather hemispheres around the velocity pass's normals when they are bound, and
        // rebuilds them from depth otherwise.
        XCTAssertTrue(source.contains("ssgi_octahedral_decode(sceneNormals.sample(pointSampler, uv).xy)"),
                      "velocity-pass normals")
        XCTAssertTrue(source.contains("ssgi_reconstruct_normal(uv, depth, P, sceneDepth, U.invViewProj)"),
                      "depth-reconstructed fallback")

        // The forward injection replaces ambient/IBL by confidence (energy fallback contract) and
        // occludes the environment reflection by the same confidence.
        let forwardURL = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .appendingPathComponent("../../../Sources/Metal/AtomicForwardShading.h")
            .standardizedFileURL
        let forward = try String(contentsOf: forwardURL, encoding: .utf8)
        XCTAssertTrue(forward.contains("frame.ssgiOptions.x > 0.5"))
        XCTAssertTrue(forward.contains("diffuseIrradiance = mix(diffuseIrradiance, ssgiBounce * relief, ssgiConfidence)"),
                      "the bounce replaces the ambient, shaded by the relief")
        XCTAssertTrue(forward.contains("specular_occlusion_from_visibility(NdotV, 1.0 - ssgiConfidence, specularRoughness)"))

        // The post composite hands AO's occlusion over to SSGI where the gather hit.
        let postURL = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .appendingPathComponent("../../../Sources/Metal/PostProcess.metal")
            .standardizedFileURL
        let post = try String(contentsOf: postURL, encoding: .utf8)
        XCTAssertTrue(post.contains("ao = mix(ao, 1.0, ssgiConfidence);"))
    }

    func testViewportBillboardShaderLayouts() throws {
        XCTAssertEqual(MemoryLayout<GPUViewportBillboardTemplateVertex>.size, 8)
        XCTAssertEqual(MemoryLayout<GPUViewportBillboardTemplateVertex>.stride, 8)
        XCTAssertEqual(MemoryLayout<GPUViewportBillboardTemplateVertex>.alignment, 8)

        XCTAssertEqual(MemoryLayout<GPUViewportBillboardInstance>.size, 48)
        XCTAssertEqual(MemoryLayout<GPUViewportBillboardInstance>.stride, 48)
        XCTAssertEqual(MemoryLayout<GPUViewportBillboardInstance>.alignment, 16)
        XCTAssertEqual(MemoryLayout<GPUViewportBillboardInstance>.offset(of: \.worldPositionAndSize), 0)
        XCTAssertEqual(MemoryLayout<GPUViewportBillboardInstance>.offset(of: \.colorAndAlpha), 16)
        XCTAssertEqual(MemoryLayout<GPUViewportBillboardInstance>.offset(of: \.options), 32)

        XCTAssertEqual(MemoryLayout<GPUViewportBillboardUniforms>.size, 16)
        XCTAssertEqual(MemoryLayout<GPUViewportBillboardUniforms>.stride, 16)
        XCTAssertEqual(MemoryLayout<GPUViewportBillboardUniforms>.alignment, 16)

        let sourceURL = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .appendingPathComponent("../../../Sources/Metal/EditorOverlays.metal")
            .standardizedFileURL
        let source = try String(contentsOf: sourceURL, encoding: .utf8)
        XCTAssertTrue(source.contains("struct ViewportBillboardInstance"))
        XCTAssertTrue(source.contains("clip.xy += ndcOffset * clip.w"))
        XCTAssertTrue(source.contains("fragment float4 f_viewport_billboard"))
    }

    func testRasterDrawUniformsAlignment() {
        // model (64) + normalMatrix (48) + clipControl (16) = 128. clipControl is an appended slot
        // (`.zero` default), so the stock forward/shadow draw path is unchanged when there is no cut.
        XCTAssertEqual(MemoryLayout<RasterDrawUniformsLayout>.size, 128)
        XCTAssertEqual(MemoryLayout<RasterDrawUniformsLayout>.stride, 128)
        XCTAssertEqual(MemoryLayout<RasterDrawUniformsLayout>.alignment, 16)
        XCTAssertEqual(MemoryLayout<RasterDrawUniformsLayout>.offset(of: \.clipControl), 112)
        XCTAssertEqual(MemoryLayout<GPUDrawUniforms>.stride, MemoryLayout<RasterDrawUniformsLayout>.stride)
    }

    func testForwardAndClipCapShadersIndexDrawUniformArrayByInstanceID() throws {
        let metalDirectory = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .appendingPathComponent("../../../Sources/Metal")
            .standardizedFileURL
        let shaderSource = try String(
            contentsOf: metalDirectory.appendingPathComponent("Shaders.metal"), encoding: .utf8)

        // Both geometry entry points use the same array ABI. A legacy one-instance draw made with
        // `setVertexBytes` remains valid because its sole vertex invocation reads `draws[0]`.
        XCTAssertEqual(
            shaderSource.components(separatedBy: "device const DrawUniforms* draws [[buffer(2)]]").count - 1,
            2
        )
        XCTAssertEqual(
            shaderSource.components(separatedBy: "uint instanceID [[instance_id]]").count - 1,
            2
        )
        XCTAssertEqual(
            shaderSource.components(separatedBy: "device const DrawUniforms& D = draws[instanceID];").count - 1,
            2
        )

        let encoderSource = try String(
            contentsOf: metalDirectory.appendingPathComponent("MetalForwardDrawEncoder.swift"),
            encoding: .utf8
        )
        XCTAssertTrue(
            encoderSource.contains(
                "setVertexBytes(&drawUniforms, length: MemoryLayout<GPUDrawUniforms>.stride, index: 2)"
            ),
            "the scalar allocation-failure/unbatchable fallback must retain its buffer(2) binding"
        )
    }


    func testPathTracerShaderLayouts() {
        // 19 float4 = 304; +3 float4 motion-delta rows (appended) = 352;
        // +4 float4 baked-lighting layers (secondary UV set, layer slots, weights — appended) = 416;
        // +3 float4 world-space vertex normals (smooth shading normal — appended) = 464.
        XCTAssertEqual(MemoryLayout<GPUPathTracerTriangle>.size, 480)
        XCTAssertEqual(MemoryLayout<GPUPathTracerTriangle>.stride, 480)
        XCTAssertEqual(MemoryLayout<GPUPathTracerTriangle>.alignment, 16)
        XCTAssertEqual(MemoryLayout<GPUPathTracerTriangle>.offset(of: \.v0), 0)
        XCTAssertEqual(MemoryLayout<GPUPathTracerTriangle>.offset(of: \.v1), 16)
        XCTAssertEqual(MemoryLayout<GPUPathTracerTriangle>.offset(of: \.v2), 32)
        XCTAssertEqual(MemoryLayout<GPUPathTracerTriangle>.offset(of: \.normalAndLighting), 48)
        XCTAssertEqual(MemoryLayout<GPUPathTracerTriangle>.offset(of: \.baseColorAndRoughness), 64)
        XCTAssertEqual(MemoryLayout<GPUPathTracerTriangle>.offset(of: \.material), 80)
        XCTAssertEqual(MemoryLayout<GPUPathTracerTriangle>.offset(of: \.emissionColorAndStrength), 96)
        XCTAssertEqual(MemoryLayout<GPUPathTracerTriangle>.offset(of: \.clearcoat), 112)
        XCTAssertEqual(MemoryLayout<GPUPathTracerTriangle>.offset(of: \.sheen), 128)
        XCTAssertEqual(MemoryLayout<GPUPathTracerTriangle>.offset(of: \.anisotropy), 144)
        XCTAssertEqual(MemoryLayout<GPUPathTracerTriangle>.offset(of: \.uv0uv1), 160)
        XCTAssertEqual(MemoryLayout<GPUPathTracerTriangle>.offset(of: \.uv2AndTexture), 176)
        XCTAssertEqual(MemoryLayout<GPUPathTracerTriangle>.offset(of: \.textureSlots), 192)
        XCTAssertEqual(MemoryLayout<GPUPathTracerTriangle>.offset(of: \.textureSlots2), 208)
        XCTAssertEqual(MemoryLayout<GPUPathTracerTriangle>.offset(of: \.textureSlots3), 224)
        XCTAssertEqual(MemoryLayout<GPUPathTracerTriangle>.offset(of: \.textureFactors), 240)
        XCTAssertEqual(MemoryLayout<GPUPathTracerTriangle>.offset(of: \.transmission), 256)
        XCTAssertEqual(MemoryLayout<GPUPathTracerTriangle>.offset(of: \.attenuationAndSubsurface), 272)
        XCTAssertEqual(MemoryLayout<GPUPathTracerTriangle>.offset(of: \.subsurfaceColorAndRadius), 288)
        // Per-object motion delta rows (appended — GPU-struct append-only).
        XCTAssertEqual(MemoryLayout<GPUPathTracerTriangle>.offset(of: \.motionRow0), 304)
        XCTAssertEqual(MemoryLayout<GPUPathTracerTriangle>.offset(of: \.motionRow1), 320)
        XCTAssertEqual(MemoryLayout<GPUPathTracerTriangle>.offset(of: \.motionRow2), 336)
        // Baked-lighting layers: secondary UV set per corner, layer atlas slots, per-layer weights
        // (appended — GPU-struct append-only).
        XCTAssertEqual(MemoryLayout<GPUPathTracerTriangle>.offset(of: \.lightmapUV01), 352)
        XCTAssertEqual(MemoryLayout<GPUPathTracerTriangle>.offset(of: \.lightmapUV2AndCount), 368)
        XCTAssertEqual(MemoryLayout<GPUPathTracerTriangle>.offset(of: \.lightmapSlots), 384)
        XCTAssertEqual(MemoryLayout<GPUPathTracerTriangle>.offset(of: \.lightLayerWeights), 400)
        // Vertex normals for the interpolated shading normal (appended — GPU-struct append-only).
        XCTAssertEqual(MemoryLayout<GPUPathTracerTriangle>.offset(of: \.vertexNormal0), 416)
        XCTAssertEqual(MemoryLayout<GPUPathTracerTriangle>.offset(of: \.vertexNormal1), 432)
        XCTAssertEqual(MemoryLayout<GPUPathTracerTriangle>.offset(of: \.vertexNormal2), 448)
        // Packed authored tangents (appended — GPU-struct append-only).
        XCTAssertEqual(MemoryLayout<GPUPathTracerTriangle>.offset(of: \.vertexTangents), 464)

        XCTAssertEqual(MemoryLayout<GPUPathTracerBVHNode>.size, 48)
        XCTAssertEqual(MemoryLayout<GPUPathTracerBVHNode>.stride, 48)
        XCTAssertEqual(MemoryLayout<GPUPathTracerBVHNode>.alignment, 16)
        XCTAssertEqual(MemoryLayout<GPUPathTracerBVHNode>.offset(of: \.boundsMin), 0)
        XCTAssertEqual(MemoryLayout<GPUPathTracerBVHNode>.offset(of: \.boundsMax), 16)
        XCTAssertEqual(MemoryLayout<GPUPathTracerBVHNode>.offset(of: \.data), 32)

        XCTAssertEqual(MemoryLayout<GPUPathTracerUniforms>.size, 640)
        XCTAssertEqual(MemoryLayout<GPUPathTracerUniforms>.stride, 640)
        XCTAssertEqual(MemoryLayout<GPUPathTracerUniforms>.offset(of: \.volumetricRender), 624)
        XCTAssertEqual(MemoryLayout<GPUPathTracerUniforms>.offset(of: \.volumetricFootprint), 496)
        XCTAssertEqual(MemoryLayout<GPUPathTracerUniforms>.offset(of: \.volumetricBoundsMin), 464)
        XCTAssertEqual(MemoryLayout<GPUPathTracerUniforms>.offset(of: \.volumetricBoundsMax), 480)
        XCTAssertEqual(MemoryLayout<GPUPathTracerUniforms>.alignment, 16)
        XCTAssertEqual(MemoryLayout<GPUPathTracerUniforms>.offset(of: \.previousViewProjection), 320)
        // Appended (GPU-struct append-only) for the balance-heuristic MIS knob + total emissive power.
        XCTAssertEqual(MemoryLayout<GPUPathTracerUniforms>.offset(of: \.samplingParams), 384)
        // Appended (GPU-struct append-only) for the ReSTIR spatial-reuse enable/tap/radius.
        XCTAssertEqual(MemoryLayout<GPUPathTracerUniforms>.offset(of: \.restirReuse), 400)
        // Appended (GPU-struct append-only) for the thin-lens depth-of-field aperture/focus.
        XCTAssertEqual(MemoryLayout<GPUPathTracerUniforms>.offset(of: \.cameraLens), 416)
        // Environment lighting as light transport sees it (appended — GPU-struct append-only).
        XCTAssertEqual(MemoryLayout<GPUPathTracerUniforms>.offset(of: \.environmentLighting), 432)
        // Frame slicing and light selection (appended — GPU-struct append-only).
        XCTAssertEqual(MemoryLayout<GPUPathTracerUniforms>.offset(of: \.frameSlice), 448)
        XCTAssertEqual(MemoryLayout<GPUPathTracerUniforms>.offset(of: \.cameraPosition), 0)
        XCTAssertEqual(MemoryLayout<GPUPathTracerUniforms>.offset(of: \.cameraForward), 16)
        XCTAssertEqual(MemoryLayout<GPUPathTracerUniforms>.offset(of: \.cameraRight), 32)
        XCTAssertEqual(MemoryLayout<GPUPathTracerUniforms>.offset(of: \.cameraUp), 48)
        XCTAssertEqual(MemoryLayout<GPUPathTracerUniforms>.offset(of: \.viewport), 64)
        XCTAssertEqual(MemoryLayout<GPUPathTracerUniforms>.offset(of: \.principalPointAndCounts), 80)
        XCTAssertEqual(MemoryLayout<GPUPathTracerUniforms>.offset(of: \.ambient), 96)
        XCTAssertEqual(MemoryLayout<GPUPathTracerUniforms>.offset(of: \.backgroundZenith), 112)
        XCTAssertEqual(MemoryLayout<GPUPathTracerUniforms>.offset(of: \.backgroundHorizon), 128)
        XCTAssertEqual(MemoryLayout<GPUPathTracerUniforms>.offset(of: \.backgroundGround), 144)
        XCTAssertEqual(MemoryLayout<GPUPathTracerUniforms>.offset(of: \.viewOptions), 160)
        XCTAssertEqual(MemoryLayout<GPUPathTracerUniforms>.offset(of: \.acceleration), 176)
        XCTAssertEqual(MemoryLayout<GPUPathTracerUniforms>.offset(of: \.accumulation), 192)
        XCTAssertEqual(MemoryLayout<GPUPathTracerUniforms>.offset(of: \.viewProjection), 208)
        XCTAssertEqual(MemoryLayout<GPUPathTracerUniforms>.offset(of: \.volumetricParams), 272)
        XCTAssertEqual(MemoryLayout<GPUPathTracerUniforms>.offset(of: \.volumetricAmbient), 288)
        XCTAssertEqual(MemoryLayout<GPUPathTracerUniforms>.offset(of: \.volumetricOptions), 304)
    }

    /// The ReSTIR DI reservoir mirrors `PathTracerReservoir` in `PathTracerTypes.h`; the ping-pong buffers are
    /// sized by `MemoryLayout<GPUReservoir>.stride`, so a drift here silently corrupts reuse. 48 bytes since
    /// the format gained the store-time geometry (`geometry`) for the spatial-reuse validity guard.
    func testPathTracerReservoirLayout() {
        XCTAssertEqual(MemoryLayout<GPUReservoir>.size, 48)
        XCTAssertEqual(MemoryLayout<GPUReservoir>.stride, 48)
        XCTAssertEqual(MemoryLayout<GPUReservoir>.alignment, 16)
        XCTAssertEqual(MemoryLayout<GPUReservoir>.offset(of: \.sample), 0)
        XCTAssertEqual(MemoryLayout<GPUReservoir>.offset(of: \.weight), 16)
        XCTAssertEqual(MemoryLayout<GPUReservoir>.offset(of: \.geometry), 32)
    }

    func testSceneLightShaderLayout() {
        // 128 bytes since the format gained the two area-rect slots (GPU-struct append-only: existing
        // field offsets are pinned below and must never move).
        XCTAssertEqual(MemoryLayout<SceneLightLayout>.size, 128)
        XCTAssertEqual(MemoryLayout<SceneLightLayout>.stride, 128)
        XCTAssertEqual(MemoryLayout<SceneLightLayout>.alignment, 16)
        // The mirror must stay byte-identical to the GPULight the renderer uploads.
        XCTAssertEqual(MemoryLayout<GPULight>.stride, MemoryLayout<SceneLightLayout>.stride)
        XCTAssertEqual(MemoryLayout<GPULight>.offset(of: \.positionAndType), 0)
        XCTAssertEqual(MemoryLayout<GPULight>.offset(of: \.directionAndRange), 16)
        XCTAssertEqual(MemoryLayout<GPULight>.offset(of: \.colorAndIntensity), 32)
        XCTAssertEqual(MemoryLayout<GPULight>.offset(of: \.shadowData), 48)
        XCTAssertEqual(MemoryLayout<GPULight>.offset(of: \.volumetricData), 64)
        XCTAssertEqual(MemoryLayout<GPULight>.offset(of: \.rtShadowData), 80)
        XCTAssertEqual(MemoryLayout<GPULight>.offset(of: \.areaTangentAndHalfWidth), 96)
        XCTAssertEqual(MemoryLayout<GPULight>.offset(of: \.areaData), 112)
    }
}

private struct RasterFrameUniformsLayout {
    var viewProj: simd_float4x4
    var cameraPositionAndTime: SIMD4<Float>
    var ambientColorAndLightCount: SIMD4<Float>
    var rendererOptions: SIMD4<Float>
    var environmentLighting: SIMD4<Float>
    var environmentSpecularLighting: SIMD4<Float>
    var shadowCascade0: simd_float4x4
    var shadowCascade1: simd_float4x4
    var shadowCascade2: simd_float4x4
    var shadowCascade3: simd_float4x4
    var shadowCascadeSplits: SIMD4<Float>
    var shadowCascadeTexelSizes: SIMD4<Float>
    var shadowOptions: SIMD4<Float>
    var shadowParameters: SIMD4<Float>
    var cameraForward: SIMD4<Float>
    var iblParameters: SIMD4<Float>
    var spotShadowViewProj0: simd_float4x4
    var spotShadowViewProj1: simd_float4x4
    var spotShadowViewProj2: simd_float4x4
    var spotShadowViewProj3: simd_float4x4
    var spotShadowParams: SIMD4<Float>
    var forwardTileOptions: SIMD4<Float>
    var fogColorAndDensity: SIMD4<Float>
    var fogParams: SIMD4<Float>
    var volumetricParams: SIMD4<Float>
    var volumetricAmbient: SIMD4<Float>
    var volumetricOptions: SIMD4<Float>
    var specularAAOptions: SIMD4<Float>
    var atmosphereEnabledRadii: SIMD4<Float>
    var atmosphereRayleigh: SIMD4<Float>
    var atmosphereMie: SIMD4<Float>
    var atmospherePlanetCenter: SIMD4<Float>
    var volumetricRender: SIMD4<Float>
    var clipPlane: SIMD4<Float>
    var clipCapColorAndEnabled: SIMD4<Float>
    var rtShadowOptions: SIMD4<Float>
    var viewTransformOptions: SIMD4<Float>
    var ssgiOptions: SIMD4<Float>
    var spotShadowAreaRadii: SIMD4<Float>
    var atmosphereOzone: SIMD4<Float>
    var inverseViewProj: simd_float4x4
    var viewportSize: SIMD4<Float>
    var sceneInputs: SIMD4<Float>
    var skyZenith: SIMD4<Float>
    var skyHorizon: SIMD4<Float>
    var skyGround: SIMD4<Float>
    var skySunDirection: SIMD4<Float>
    var skySunColor: SIMD4<Float>
    var shadowCascadeWrapU: SIMD4<Float>
    var shadowCascadeWrapV: SIMD4<Float>
    var clipBound: SIMD4<Float>
    var skyOcclusionViewProj: simd_float4x4
    var skyOcclusionParams: SIMD4<Float>
    var skyOcclusionDepth: SIMD4<Float>
    var probeVolumeOrigin: SIMD4<Float>
    var probeVolumeSpacing: SIMD4<Float>
    var probeVolumeCounts: SIMD4<Float>
    var probeVolumeParams: SIMD4<Float>
    var shadowCascadeCasterReach0: SIMD4<Float>
    var shadowCascadeCasterReach1: SIMD4<Float>
    var shadowCascadeCasterReach2: SIMD4<Float>
    var shadowCascadeCasterReach3: SIMD4<Float>
    var reflectionOptions: SIMD4<Float>
    var lightmapParams: SIMD4<Float>
    var skyOcclusionLight: SIMD4<Float>
    var surfaceShadowRegionParams: SIMD4<Float>
    var surfaceShadowRegion0: SIMD4<Float>
    var surfaceShadowRegion1: SIMD4<Float>
    var surfaceShadowRegion2: SIMD4<Float>
    var surfaceShadowRegion3: SIMD4<Float>
    var surfaceShadowRegion4: SIMD4<Float>
    var surfaceShadowRegion5: SIMD4<Float>
    var surfaceShadowRegion6: SIMD4<Float>
    var surfaceShadowRegion7: SIMD4<Float>
    var interiorDaylightParams: SIMD4<Float>
    var interiorDaylightGrid: SIMD4<Float>
    var interiorDaylightHeights: SIMD4<Float>
    var volumetricBoundsMin: SIMD4<Float>
    var volumetricBoundsMax: SIMD4<Float>
    var volumetricFootprint: SIMD32<UInt32>
    var interiorDaylightGains: SIMD4<Float>
}

/// Mirror of the public `ShaderMaterialFrame` (AtomicShaderMaterial.h). The engine binds the full
/// `GPUFrameUniforms` at buffer(1); this ABI view keeps the original leading header, then aliases the
/// trailing atmosphere block at its true offsets via a reserved gap.
private struct ShaderMaterialFrameLayout {
    var viewProj: simd_float4x4
    var cameraPositionAndTime: SIMD4<Float>
    var ambientColorAndLightCount: SIMD4<Float>
    var reservedForwardBlock: (
        SIMD4<Float>, SIMD4<Float>, SIMD4<Float>, SIMD4<Float>, SIMD4<Float>, SIMD4<Float>, SIMD4<Float>,
        SIMD4<Float>, SIMD4<Float>, SIMD4<Float>, SIMD4<Float>, SIMD4<Float>, SIMD4<Float>, SIMD4<Float>,
        SIMD4<Float>, SIMD4<Float>, SIMD4<Float>, SIMD4<Float>, SIMD4<Float>, SIMD4<Float>, SIMD4<Float>,
        SIMD4<Float>, SIMD4<Float>, SIMD4<Float>, SIMD4<Float>, SIMD4<Float>, SIMD4<Float>, SIMD4<Float>,
        SIMD4<Float>, SIMD4<Float>, SIMD4<Float>, SIMD4<Float>, SIMD4<Float>, SIMD4<Float>, SIMD4<Float>,
        SIMD4<Float>, SIMD4<Float>, SIMD4<Float>, SIMD4<Float>, SIMD4<Float>, SIMD4<Float>, SIMD4<Float>,
        SIMD4<Float>, SIMD4<Float>, SIMD4<Float>, SIMD4<Float>, SIMD4<Float>, SIMD4<Float>, SIMD4<Float>
    )
    var atmosphereEnabledRadii: SIMD4<Float>
    var atmosphereRayleigh: SIMD4<Float>
    var atmosphereMie: SIMD4<Float>
    var atmospherePlanetCenter: SIMD4<Float>
    var volumetricRender: SIMD4<Float>
    var clipPlane: SIMD4<Float>
    var clipCapColorAndEnabled: SIMD4<Float>
    var rtShadowOptions: SIMD4<Float>
    var viewTransformOptions: SIMD4<Float>
    var ssgiOptions: SIMD4<Float>
    var spotShadowAreaRadii: SIMD4<Float>
    var atmosphereOzone: SIMD4<Float>
    var inverseViewProj: simd_float4x4
    var viewportSize: SIMD4<Float>
    var sceneInputs: SIMD4<Float>
    var skyZenith: SIMD4<Float>
    var skyHorizon: SIMD4<Float>
    var skyGround: SIMD4<Float>
    var skySunDirection: SIMD4<Float>
    var skySunColor: SIMD4<Float>
    var shadowCascadeWrapU: SIMD4<Float>
    var shadowCascadeWrapV: SIMD4<Float>
    var clipBound: SIMD4<Float>
    var skyOcclusionViewProj: simd_float4x4
    var skyOcclusionParams: SIMD4<Float>
    var skyOcclusionDepth: SIMD4<Float>
    var probeVolumeOrigin: SIMD4<Float>
    var probeVolumeSpacing: SIMD4<Float>
    var probeVolumeCounts: SIMD4<Float>
    var probeVolumeParams: SIMD4<Float>
    var shadowCascadeCasterReach0: SIMD4<Float>
    var shadowCascadeCasterReach1: SIMD4<Float>
    var shadowCascadeCasterReach2: SIMD4<Float>
    var shadowCascadeCasterReach3: SIMD4<Float>
    var reflectionOptions: SIMD4<Float>
    var lightmapParams: SIMD4<Float>
    var skyOcclusionLight: SIMD4<Float>
    var surfaceShadowRegionParams: SIMD4<Float>
    var surfaceShadowRegion0: SIMD4<Float>
    var surfaceShadowRegion1: SIMD4<Float>
    var surfaceShadowRegion2: SIMD4<Float>
    var surfaceShadowRegion3: SIMD4<Float>
    var surfaceShadowRegion4: SIMD4<Float>
    var surfaceShadowRegion5: SIMD4<Float>
    var surfaceShadowRegion6: SIMD4<Float>
    var surfaceShadowRegion7: SIMD4<Float>
    var interiorDaylightParams: SIMD4<Float>
    var interiorDaylightGrid: SIMD4<Float>
    var interiorDaylightHeights: SIMD4<Float>
    var volumetricBoundsMin: SIMD4<Float>
    var volumetricBoundsMax: SIMD4<Float>
    var volumetricFootprint: SIMD32<UInt32>
    var interiorDaylightGains: SIMD4<Float>
}

private struct RasterDrawUniformsLayout {
    var model: simd_float4x4
    var normalMatrix: simd_float3x3
    var clipControl: SIMD4<Float>
}

private struct SceneLightLayout {
    var positionAndType: SIMD4<Float>
    var directionAndRange: SIMD4<Float>
    var colorAndIntensity: SIMD4<Float>
    var shadowData: SIMD4<Float>
    var volumetricData: SIMD4<Float>
    var rtShadowData: SIMD4<Float>
    // Appended for LTC rect area lights (GPU-struct append-only).
    var areaTangentAndHalfWidth: SIMD4<Float>
    var areaData: SIMD4<Float>
}

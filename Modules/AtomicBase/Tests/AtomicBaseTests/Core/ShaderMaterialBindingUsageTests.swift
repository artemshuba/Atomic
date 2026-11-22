//
//  ShaderMaterialBindingUsageTests.swift
//  AtomicBaseTests
//
//  Host shader materials bind only the encoder slots their compiled functions read
//  (`RenderPipelineBindingUsage`, from build-time pipeline reflection). Before this, every
//  shader-material draw was handed the full forward binding set — MaterialUniforms, both
//  frame-uniform copies, the light/tile buffers, the shading textures and samplers, the vertex-stage
//  parameter mirror — and a procedural fragment that reads only its parameter block left all of it
//  unread. Alone in the reduced-resolution side encoder that was 38 unused bindings per frame, plus
//  a base pipeline bound and replaced before any draw ("previous setRenderPipelineState was unused"),
// which turned the engine Metal debug-layer scan red.
//
//  The live-render scan (`verify_atomic.sh --engine-metal-scan`) is the end-to-end gate; these
//  tests pin the reflection contract it relies on, and the frame-plan predicate that keeps a frame
//  whose only transparency is a reduced-resolution shell from opening an inline transparent encoder
//  with nothing to draw ("endEncoding without encoding GPU work").
//

import Metal
import XCTest
@testable import AtomicBase

@MainActor
final class ShaderMaterialBindingUsageTests: XCTestCase {
    private func makeDevice() throws -> MTLDevice {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal device unavailable") }
        return device
    }

    private func makeAtomicBaseLibrary(device: MTLDevice) throws -> MTLLibrary {
        for bundle in [Bundle(for: ShaderMaterialBindingUsageTests.self), Bundle.main] {
            if let url = bundle.url(forResource: "Atomic_AtomicBase", withExtension: "bundle"),
               let resources = Bundle(url: url),
               let library = try? device.makeDefaultLibrary(bundle: resources) { return library }
        }
        throw XCTSkip("AtomicBase Metal library bundle unavailable")
    }

    /// Registers `definition` and builds its forward pipeline the way the draw path does.
    private func makePipeline(
        _ definition: MetalShaderMaterialDefinition,
        device: MTLDevice,
        isBlendingEnabled: Bool = false
    ) throws -> ShaderMaterialPipeline {
        let engineLibrary = try makeAtomicBaseLibrary(device: device)
        let registry = MetalShaderMaterialRegistry()
        try registry.register(definition, defaultLibrary: engineLibrary)
        return try XCTUnwrap(registry.pipeline(
            for: definition.shaderID,
            device: device,
            defaultLibrary: engineLibrary,
            colorPixelFormat: .bgra8Unorm_srgb,
            depthPixelFormat: .depth32Float,
            sampleCount: 1,
            isBlendingEnabled: isBlendingEnabled
        ))
    }

    private static let proceduralFragment = """
    fragment float4 f_usage_procedural(ShaderMaterialVertex in [[stage_in]],
                                       constant ShaderMaterialParameters& params [[buffer(5)]]) {
        return params.vector0;
    }
    """

    // MARK: - Reflection contract

    /// A fragment that reads only its parameter block: fragment buffer 5 and nothing else, and the
    /// stock `v_main` vertex stage — mesh (0), frame uniforms (1), draw uniforms (2) — without the
    /// vertex-stage parameter mirror at 5 that only a host vertex function reads.
    func testProceduralFragmentReadsOnlyItsParameterBlock() throws {
        let device = try makeDevice()
        let library = try device.makeLibrary(source: ShaderMaterialABISource.header() + Self.proceduralFragment, options: nil)
        let pipeline = try makePipeline(MetalShaderMaterialDefinition(
            shaderID: "atomic.test.usage.procedural", fragmentFunctionName: "f_usage_procedural", library: library), device: device)
        let usage = pipeline.bindingUsage

        XCTAssertEqual(usage.fragmentBuffers, 1 << 5, "the fragment reads its parameter block and nothing else")
        XCTAssertEqual(usage.fragmentTextures, 0)
        XCTAssertEqual(usage.fragmentSamplers, 0)
        XCTAssertTrue(usage.readsVertexBuffer(0), "v_main fetches the mesh through [[stage_in]] at vertex buffer 0")
        XCTAssertTrue(usage.readsVertexBuffer(1), "v_main reads FrameUniforms")
        XCTAssertTrue(usage.readsVertexBuffer(2), "v_main reads the draw uniforms")
        XCTAssertFalse(usage.readsVertexBuffer(5), "v_main never reads the vertex-stage parameter mirror")
        XCTAssertNotEqual(usage, .all)
    }

    /// Custom textures count per slot: a fragment sampling slot 19 alone must not be handed slot 18
    /// (or the placeholder for it).
    func testCustomTextureSlotsAreReflectedIndividually() throws {
        let device = try makeDevice()
        let source = try ShaderMaterialABISource.header() + """
        fragment float4 f_usage_textured(ShaderMaterialVertex in [[stage_in]],
                                         constant ShaderMaterialParameters& params [[buffer(5)]],
                                         texture2d<float> detail [[texture(19)]]) {
            constexpr sampler s(filter::linear);
            return detail.sample(s, in.uv) * params.vector0;
        }
        """
        let library = try device.makeLibrary(source: source, options: nil)
        let usage = try makePipeline(MetalShaderMaterialDefinition(
            shaderID: "atomic.test.usage.textured", fragmentFunctionName: "f_usage_textured", library: library),
            device: device).bindingUsage

        XCTAssertEqual(usage.fragmentTextures, 1 << 19)
        XCTAssertTrue(usage.readsFragmentTexture(19))
        XCTAssertFalse(usage.readsFragmentTexture(18))
        XCTAssertEqual(usage.fragmentSamplers, 0, "a constexpr sampler is not an encoder binding")
    }

    /// A host vertex function written with `ATOMIC_SHADER_MATERIAL_VERTEX` reads the vertex-stage
    /// parameter mirror at buffer 5 — the one case the material binder must upload it.
    func testHostVertexFunctionReadsTheVertexStageParameterMirror() throws {
        let device = try makeDevice()
        let source = try ShaderMaterialABISource.vertexHeader() + """
        void usage_displace(thread AtomicVertexDisplacement& v, constant ShaderMaterialParameters& params) {
            v.position.y += params.vector1.x * v.uv.y;
        }
        ATOMIC_SHADER_MATERIAL_VERTEX(v_usage_displaced, usage_displace)
        """ + Self.proceduralFragment
        let library = try device.makeLibrary(source: source, options: nil)
        let usage = try makePipeline(MetalShaderMaterialDefinition(
            shaderID: "atomic.test.usage.displaced",
            fragmentFunctionName: "f_usage_procedural",
            vertexFunctionName: "v_usage_displaced",
            library: library), device: device).bindingUsage

        XCTAssertTrue(usage.readsVertexBuffer(5), "the displaced vertex stage reads the parameter mirror")
        XCTAssertTrue(usage.readsVertexBuffer(1))
        XCTAssertTrue(usage.readsVertexBuffer(2))
        XCTAssertEqual(usage.fragmentBuffers, 1 << 5)
    }

    /// A surface shader (`ATOMIC_SURFACE_LIGHTING_BINDINGS`) shades with the engine's lighting, so it
    /// reads the same set `f_main` does: the fallback MaterialUniforms, FrameUniforms, lights and
    /// tiles, both samplers, and the shading textures — reflection must hand it all of that back.
    func testSurfaceShaderReadsTheForwardLightingBindingSet() throws {
        let device = try makeDevice()
        let source = try ShaderMaterialABISource.surfaceHeader() + """
        fragment float4 f_usage_surface(ShaderMaterialVertex in [[stage_in]],
            constant ShaderMaterialParameters& params [[buffer(5)]]
            ATOMIC_SURFACE_LIGHTING_BINDINGS) {
            AtomicSurface s;
            s.baseColor = params.vector0.rgb;
            s.opacity = 1.0;
            s.normal = in.normal;
            s.roughness = 0.5;
            s.metallic = 0.0;
            s.specular = 1.0;
            s.clearcoat = 0.0;
            s.clearcoatRoughness = 0.1;
            s.ambientOcclusion = 1.0;
            s.emission = float3(0.0);
            return atomic_shade_surface(s, in ATOMIC_SURFACE_LIGHTING_ARGS);
        }
        """
        let library = try device.makeLibrary(source: source, options: nil)
        let usage = try makePipeline(MetalShaderMaterialDefinition(
            shaderID: "atomic.test.usage.surface", fragmentFunctionName: "f_usage_surface", library: library),
            device: device).bindingUsage

        for buffer in 0...5 {
            XCTAssertTrue(usage.readsFragmentBuffer(buffer), "surface shading reads fragment buffer \(buffer)")
        }
        XCTAssertTrue(usage.readsFragmentSampler(0))
        XCTAssertTrue(usage.readsFragmentSampler(1))
        // 24/25 are the LTC area-light tables and 26 the screen-space GI injection, which surface shaders
        // receive like `f_main`.
        for texture in [3, 8, 9, 10, 11, 12, 24, 25, 26] {
            XCTAssertTrue(usage.readsFragmentTexture(texture), "surface shading reads texture slot \(texture)")
        }
    }

    func testUsageSetAlgebra() {
        var bound = RenderPipelineBindingUsage.none
        let first = RenderPipelineBindingUsage(vertexBuffers: 0b111, fragmentBuffers: 1 << 5, fragmentTextures: 1 << 19, fragmentSamplers: 0)
        let second = RenderPipelineBindingUsage(vertexBuffers: 0b111, fragmentBuffers: 0b11_1111, fragmentTextures: 1 << 3 | 1 << 19, fragmentSamplers: 0b11)

        XCTAssertEqual(first.subtracting(bound), first, "nothing bound yet: everything is pending")
        bound.formUnion(first)
        let pending = second.subtracting(bound)
        XCTAssertEqual(pending.fragmentBuffers, 0b01_1111, "buffer 5 is already bound")
        XCTAssertEqual(pending.fragmentTextures, 1 << 3, "texture 19 is already bound")
        XCTAssertEqual(pending.fragmentSamplers, 0b11)
        XCTAssertEqual(pending.vertexBuffers, 0)
        XCTAssertEqual(RenderPipelineBindingUsage.all.subtracting(.all), .none)
        XCTAssertFalse(RenderPipelineBindingUsage.none.readsFragmentTexture(64), "out-of-range slots read as unused")
    }

    // MARK: - Frame plan: inline transparency excludes reduced-resolution shells

    /// The refraction split / weighted-OIT plan hinges on "is there inline transparent work". A
    /// reduced-resolution shell draws in its own side pass, so with that pass available it must not
    /// count — otherwise the frame opens an inline transparent encoder that ends with no GPU work.
    func testInlineTransparentPredicateExcludesReducedResolutionShells() throws {
        let device = try makeDevice()
        let resourceCache = MetalResourceCache(device: device)
        let pass = MetalForwardRenderPass(
            device: device,
            materialBinder: MetalMaterialBinder(resourceCache: resourceCache),
            resourceCache: resourceCache,
            frameSlotCount: 1
        )
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 5), lookAt: .zero)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        scene.addMesh(name: "opaque", mesh: Primitives.cube(size: 1), material: BasicMaterial(), castsShadows: false)
        let shell = scene.addMesh(name: "shell", mesh: Primitives.sphere(radius: 1.5), material: ShaderMaterial(
            shaderID: "atomic.test.usage.shell", fallbackSurface: SurfaceProperties(transmission: 0.5),
            rasterBlendMode: .alphaBlend,
            reducedResolution: RendererReducedResolutionSettings(scale: 0.5, upsample: .bilinear)), castsShadows: false)

        let shellOnly = RenderFrameSnapshot.make(scene: scene, camera: camera)
        XCTAssertTrue(pass.hasRasterTransparentMainItems(in: shellOnly),
                      "without the reduced side pass the shell draws inline")
        XCTAssertFalse(pass.hasRasterTransparentMainItems(in: shellOnly, separatesReducedResolution: true),
                       "with the reduced side pass the shell is not inline transparent work")

        scene.addMesh(name: "glass", mesh: Primitives.cube(size: 0.5),
                      material: BasicMaterial(surface: SurfaceProperties(transmission: 0.5)), castsShadows: false)
        let withGlass = RenderFrameSnapshot.make(scene: scene, camera: camera)
        XCTAssertTrue(pass.hasRasterTransparentMainItems(in: withGlass, separatesReducedResolution: true),
                      "an ordinary transparent item is inline work regardless of the shell")

        shell.isVisible = false
        let glassOnly = RenderFrameSnapshot.make(scene: scene, camera: camera)
        XCTAssertTrue(pass.hasRasterTransparentMainItems(in: glassOnly, separatesReducedResolution: true))
    }

    /// The renderer must feed the frame plan the inline predicate, gated on the same condition the
    /// graph uses to route shells to the side pass (the composite pass exists). Source guard, following
    /// the repo precedent for graph wiring the live path cannot reach headlessly.
    func testRendererPlansInlineTransparencyWithTheReducedSidePassSourceGuard() throws {
        let sourceURL = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent("Sources/Metal/MetalRenderer.swift")
        let source = try String(contentsOf: sourceURL, encoding: .utf8)
        let planStart = try XCTUnwrap(source.range(of: "let hasRasterTransparentMainItems = forwardPass.hasRasterTransparentMainItems("),
                                      "the live frame plan derives inline transparency from the forward pass predicate")
        let planEnd = try XCTUnwrap(source.range(of: ")", range: planStart.upperBound..<source.endIndex))
        let planCall = source[planStart.lowerBound..<planEnd.upperBound]
        XCTAssertTrue(planCall.contains("separatesReducedResolution: reducedResolutionCompositePass != nil"),
                      "the live frame plan must exclude reduced shells from inline transparency exactly when the side pass exists")
    }
}

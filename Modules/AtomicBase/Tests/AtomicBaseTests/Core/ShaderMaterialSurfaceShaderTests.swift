import Metal
import XCTest
@testable import AtomicBase

/// Procedural PBR surface shaders (ENGINE_CONTRACTS.md → "Procedural PBR Surface Shaders", slices B/C):
/// a host `ShaderMaterial` fragment fills an `AtomicSurface` and returns `atomic_shade_surface(...)`, so the
/// engine applies its standard forward PBR lighting instead of a host-authored final color. These tests
/// build a host library from the public `AtomicShaderMaterial.h` — exactly how a consuming app ships one.
@MainActor
final class ShaderMaterialSurfaceShaderTests: XCTestCase {
    private var metalDirectory: URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .appendingPathComponent("../../../Sources/Metal")
            .standardizedFileURL
    }

    /// `AtomicSurfaceShader.h` `#include`s `AtomicShaderMaterial.h` and the shared lighting composition
    /// `AtomicForwardShading.h`. Compiling from a source string (`makeLibrary(source:)`) has no include search
    /// path, so we inline both includes here — a build-time host compiling a `.metal` file resolves them from
    /// the include path instead.
    private func surfaceShaderSource(fragmentBody: String) throws -> String {
        func read(_ name: String) throws -> String {
            try String(contentsOf: metalDirectory.appendingPathComponent(name), encoding: .utf8)
        }
        var source = try read("AtomicSurfaceShader.h")
        source = source.replacingOccurrences(of: "#include \"AtomicLightingABI.h\"", with: try read("AtomicLightingABI.h"))
        source = source.replacingOccurrences(of: "#include \"AtomicShaderMaterial.h\"", with: try read("AtomicShaderMaterial.h"))
        source = source.replacingOccurrences(of: "#include \"AtomicForwardShading.h\"", with: try read("AtomicForwardShading.h"))
        // Both of the above pull in the shared aerial-perspective header; inline it too (the include guard
        // makes the second textual inclusion a no-op).
        source = source.replacingOccurrences(of: "#include \"AtomicAerialPerspective.h\"", with: try read("AtomicAerialPerspective.h"))
        return source + "\n" + fragmentBody
    }

    /// A host surface-shader fragment: fills `AtomicSurface` from its params and returns `atomic_shade_surface`,
    /// declaring the full lighting binding set the engine binds for a forward draw.
    private static let surfaceFragment = """
    fragment float4 f_surface_test(ShaderMaterialVertex in [[stage_in]],
        constant ShaderMaterialParameters& params [[buffer(5)]]
        ATOMIC_SURFACE_LIGHTING_BINDINGS) {
        AtomicSurface s;
        s.baseColor = params.vector0.rgb;
        s.opacity = 1.0;
        s.normal = in.normal;
        s.roughness = clamp(params.vector1.x, 0.04, 1.0);
        s.metallic = saturate(params.vector1.y);
        s.specular = 1.0;
        s.clearcoat = 0.0;
        s.clearcoatRoughness = 0.1;
        s.ambientOcclusion = 1.0;
        s.emission = float3(0.0);
        return atomic_shade_surface(s, in ATOMIC_SURFACE_LIGHTING_ARGS);
    }
    """

    func testSurfaceShaderFragmentCompilesAndRegisters() throws {
        let renderer = try MetalRenderer()
        let source = try surfaceShaderSource(fragmentBody: Self.surfaceFragment)
        let library = try renderer.device.makeLibrary(source: source, options: nil)
        XCTAssertNoThrow(try renderer.registerShaderMaterial(MetalShaderMaterialDefinition(
            shaderID: "atomic.test.surface.ok",
            fragmentFunctionName: "f_surface_test",
            library: library)),
            "a surface-shader fragment that fills AtomicSurface and calls atomic_shade_surface must register")
    }

    /// The shape the material-graph codegen emits: `params [[buffer(5)]]`, then one or more custom textures
    /// at 18.., then the `ATOMIC_SURFACE_LIGHTING_BINDINGS` token — reproduced byte-for-byte from
    /// `MaterialCodeGenerator.assembleSource`. Custom textures precede the token with a *leading* comma, so
    /// this is the case where the macro's leading-comma convention actually has to compose with preceding
    /// arguments; the token-less fixtures above never exercise it. See `testGeneratedShapeWithCustomTextureCompiles`.
    private static let generatedShapeFragment = """
    fragment float4 f_generated_shape_test(ShaderMaterialVertex in [[stage_in]],
        constant ShaderMaterialParameters& params [[buffer(5)]]
        , texture2d<float> customTexture0 [[texture(18)]]
        ATOMIC_SURFACE_LIGHTING_BINDINGS) {
        AtomicSurface s;
        s.baseColor = customTexture0.sample(textureSampler, in.uv).rgb * params.vector0.rgb;
        s.opacity = 1.0;
        s.normal = in.normal;
        s.roughness = material.surface.x;
        s.metallic = material.surface.y;
        s.specular = material.surface.z;
        s.clearcoat = material.clearcoat.x;
        s.clearcoatRoughness = material.clearcoat.y;
        s.ambientOcclusion = 1.0;
        s.emission = material.emission.rgb * material.emission.w;
        return atomic_shade_surface(s, in ATOMIC_SURFACE_LIGHTING_ARGS);
    }
    """

    /// Downstream compile-smoke for the codegen's output shape. `MaterialCodeGeneratorTests` pins that the
    /// generator *emits* the `ATOMIC_SURFACE_LIGHTING_BINDINGS`/`ATOMIC_SURFACE_LIGHTING_ARGS` tokens with
    /// custom textures ahead of them; this compiles that exact shape via Metal, closing the loop — a malformed
    /// binding block (or a macro that breaks when a leading-comma custom texture precedes it) fails the engine's
    /// own tests instead of only surfacing at runtime in a consuming app. (`MaterialGraphDomain` is deliberately
    /// Metal-free, so it cannot compile its own output; the full graph→generate→compile integration belongs to
    /// the app layer that wires both together.)
    func testGeneratedShapeWithCustomTextureCompiles() throws {
        let renderer = try MetalRenderer()
        let source = try surfaceShaderSource(fragmentBody: Self.generatedShapeFragment)
        let library = try renderer.device.makeLibrary(source: source, options: nil)
        XCTAssertNoThrow(try renderer.registerShaderMaterial(MetalShaderMaterialDefinition(
            shaderID: "atomic.test.surface.generated.shape",
            fragmentFunctionName: "f_generated_shape_test",
            library: library)),
            "the codegen-emitted host shape (custom texture + lighting-binding tokens) must compile and register")
    }

    /// The core promise: a registered surface-shader fragment is lit by the engine's forward PBR
    /// path — it responds to the key light (bright toward it, dark away from it) and matches a `BasicMaterial`
    /// with the same channels — rather than returning a flat host-authored color. A side directional light
    /// splits the sphere into a lit (+X) and a shadowed (-X) half; a flat fragment would render both halves
    /// equally, so `lit > dark` is exactly the "not a final-color fragment" assertion.
    func testSurfaceShaderIsLitByTheEngineLikeABasicMaterial() async throws {
        let renderer = try MetalRenderer()
        let source = try surfaceShaderSource(fragmentBody: Self.surfaceFragment)
        let library = try await renderer.device.makeLibrary(source: source, options: nil)
        try renderer.registerShaderMaterial(MetalShaderMaterialDefinition(
            shaderID: "atomic.test.surface.lit",
            fragmentFunctionName: "f_surface_test",
            library: library))

        let albedo = Vector3(0.6, 0.6, 0.6)
        let roughness: Float = 0.5

        func renderSphere(_ material: any Material) async throws -> RenderedImage {
            let scene = Scene(environment: SceneEnvironment(
                background: .color(Vector3(0, 0, 0)), ambientLight: .none))
            let camera = scene.addCamera(position: Vector3(0, 0, 4), lookAt: .zero, fov: 50)
            // Side light travelling toward -X lights the +X (right) hemisphere the camera sees.
            scene.addLight(type: .directional, intensity: 1, rotation: Vector3(0, .pi / 2, 0))
            scene.addMesh(name: "Sphere", mesh: Primitives.sphere(radius: 1), material: material)
            let __pt77 = await renderer.renderImage(
                scene: scene, camera: camera, size: CGSize(width: 64, height: 64), supersampleFactor: 1)
            return try XCTUnwrap(__pt77)
        }

        // Half-image brightness sums (background is black, sphere centred).
        func halfBrightness(_ image: RenderedImage) -> (left: Int, right: Int, total: Int) {
            var left = 0, right = 0
            for y in 0..<image.height {
                for x in 0..<image.width {
                    let i = (y * image.width + x) * 4
                    let b = Int(image.rgba8Pixels[i]) + Int(image.rgba8Pixels[i + 1]) + Int(image.rgba8Pixels[i + 2])
                    if x < image.width / 2 { left += b } else { right += b }
                }
            }
            return (left, right, left + right)
        }

        let surfaceMaterial = ShaderMaterial(
            shaderID: "atomic.test.surface.lit",
            parameters: ShaderMaterialParameters([
                SIMD4<Float>(albedo.x, albedo.y, albedo.z, 1),
                SIMD4<Float>(roughness, 0, 0, 0)
            ]),
            fallbackSurface: SurfaceProperties(baseColor: albedo, roughness: roughness),
            rasterBlendMode: .opaque)

        let surface = halfBrightness(try await renderSphere(surfaceMaterial))
        // Key-light response: the lit (+X) half must clearly outshine the shadowed (-X) half. A flat
        // final-color fragment (no engine lighting) would make these equal.
        XCTAssertGreaterThan(surface.right, surface.left * 2,
            "surface shader must brighten toward the key light (engine lighting, not a flat color)")

        // Parity: lit like a BasicMaterial with the same channels (linear albedo, matched roughness/specular).
        let basic = BasicMaterial(color: albedo, colorEncoding: .linear,
                                  specularStrength: 1.0, roughness: roughness, metallic: 0)
        let reference = halfBrightness(try await renderSphere(basic))
        XCTAssertGreaterThan(reference.total, 0, "reference BasicMaterial must render")
        let ratio = Double(surface.total) / Double(reference.total)
        XCTAssertEqual(ratio, 1.0, accuracy: 0.25,
            "surface shader must be lit within 25% of the equivalent BasicMaterial, not diverge")
    }

    /// A rect area light reaches a surface shader as it reaches a `BasicMaterial`. Before the surface ABI
    /// carried the LTC tables (texture 24/25), `shade_surface` skipped area lights on the host path, so the
    /// host floor under a softbox stayed black.
    func testSurfaceShaderIsLitByAnAreaLightLikeABasicMaterial() async throws {
        let renderer = try MetalRenderer()
        let source = try surfaceShaderSource(fragmentBody: Self.surfaceFragment)
        let library = try await renderer.device.makeLibrary(source: source, options: nil)
        try renderer.registerShaderMaterial(MetalShaderMaterialDefinition(
            shaderID: "atomic.test.surface.area",
            fragmentFunctionName: "f_surface_test",
            library: library))

        let albedo = Vector3(0.6, 0.6, 0.6)
        let roughness: Float = 0.6

        // A floor quad seen from above, lit only by a 1 m softbox 0.8 m over it, facing down.
        func totalBrightness(_ material: any Material) async throws -> Int {
            let scene = Scene(environment: SceneEnvironment(
                background: .color(Vector3(0, 0, 0)), ambientLight: .none))
            let camera = scene.addCamera(position: Vector3(0, 4, 0.01), lookAt: .zero, fov: 50)
            let light = scene.addLight(type: .area, intensity: 2, range: 10, position: Vector3(0, 0.8, 0))
            // Straight down: the default world-up would be parallel to the view axis.
            light.lookAt(target: Vector3(0, -1, 0), up: Vector3(0, 0, 1))
            scene.addMesh(name: "Floor", mesh: Primitives.plane(width: 3, depth: 3), material: material)
            let rendered = await renderer.renderImage(
                scene: scene, camera: camera, size: CGSize(width: 64, height: 64), supersampleFactor: 1)
            let image = try XCTUnwrap(rendered)
            return stride(from: 0, to: image.rgba8Pixels.count, by: 4).reduce(0) {
                $0 + Int(image.rgba8Pixels[$1]) + Int(image.rgba8Pixels[$1 + 1]) + Int(image.rgba8Pixels[$1 + 2])
            }
        }

        let surfaceMaterial = ShaderMaterial(
            shaderID: "atomic.test.surface.area",
            parameters: ShaderMaterialParameters([
                SIMD4<Float>(albedo.x, albedo.y, albedo.z, 1),
                SIMD4<Float>(roughness, 0, 0, 0)
            ]),
            fallbackSurface: SurfaceProperties(baseColor: albedo, roughness: roughness),
            rasterBlendMode: .opaque)
        let basic = BasicMaterial(color: albedo, colorEncoding: .linear,
                                  specularStrength: 1.0, roughness: roughness, metallic: 0)

        let surface = try await totalBrightness(surfaceMaterial)
        let reference = try await totalBrightness(basic)
        XCTAssertGreaterThan(reference, 0, "the reference BasicMaterial floor must catch the softbox")
        XCTAssertEqual(Double(surface) / Double(reference), 1.0, accuracy: 0.1,
            "a surface shader must catch a rect area light like the equivalent BasicMaterial")
    }

    /// A surface fragment with a fibre highlight (`AtomicFibre`) whose amount is `params.vector2.x`, fibres
    /// running up the sphere.
    private static let fibreFragment = """
    fragment float4 f_fibre_test(ShaderMaterialVertex in [[stage_in]],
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
        AtomicFibre fibre;
        fibre.amount = params.vector2.x;
        fibre.tint = params.vector0.rgb;
        fibre.direction = float3(0.0, 1.0, 0.0);
        fibre.width = 0.2;
        return atomic_shade_surface_fibre(s, fibre, in ATOMIC_SURFACE_LIGHTING_ARGS);
    }
    """

    /// The fibre highlight adds light where fibres scatter it to the eye, and with no amount the surface
    /// draws exactly as `atomic_shade_surface` does.
    func testFibreHighlightAddsLightAndVanishesAtZero() async throws {
        let renderer = try MetalRenderer()
        let source = try surfaceShaderSource(fragmentBody: Self.surfaceFragment + "\n" + Self.fibreFragment)
        let library = try await renderer.device.makeLibrary(source: source, options: nil)
        for (id, function) in [("atomic.test.surface.plain", "f_surface_test"), ("atomic.test.surface.fibre", "f_fibre_test")] {
            try renderer.registerShaderMaterial(MetalShaderMaterialDefinition(
                shaderID: id, fragmentFunctionName: function, library: library))
        }

        func total(_ shaderID: String, fibre: Float) async throws -> Int {
            let scene = Scene(environment: SceneEnvironment(background: .color(Vector3(0, 0, 0)), ambientLight: .none))
            let camera = scene.addCamera(position: Vector3(0, 0, 4), lookAt: .zero, fov: 50)
            scene.addLight(type: .directional, intensity: 1, rotation: Vector3(-0.4, 0.3, 0))
            let material = ShaderMaterial(
                shaderID: shaderID,
                parameters: ShaderMaterialParameters([
                    SIMD4<Float>(0.5, 0.35, 0.2, 1), SIMD4<Float>(0.5, 0, 0, 0), SIMD4<Float>(fibre, 0, 0, 0)
                ]),
                fallbackSurface: SurfaceProperties(baseColor: Vector3(0.5, 0.35, 0.2), roughness: 0.5),
                rasterBlendMode: .opaque)
            scene.addMesh(name: "Sphere", mesh: Primitives.sphere(radius: 1), material: material)
            let rendered = await renderer.renderImage(
                scene: scene, camera: camera, size: CGSize(width: 64, height: 64), supersampleFactor: 1)
            let image = try XCTUnwrap(rendered)
            return stride(from: 0, to: image.rgba8Pixels.count, by: 4).reduce(0) {
                $0 + Int(image.rgba8Pixels[$1]) + Int(image.rgba8Pixels[$1 + 1]) + Int(image.rgba8Pixels[$1 + 2])
            }
        }

        let plain = try await total("atomic.test.surface.plain", fibre: 0)
        let none = try await total("atomic.test.surface.fibre", fibre: 0)
        let full = try await total("atomic.test.surface.fibre", fibre: 1)
        XCTAssertEqual(none, plain, "no fibre amount draws as atomic_shade_surface")
        XCTAssertGreaterThan(Double(full), Double(plain) * 1.05, "the fibre highlight adds light")
    }

    /// Append-only channel contract for the public `AtomicSurface`. Guards against silent reordering/removal
    /// that would break host surface shaders pinned to this header.
    func testAtomicSurfaceExposesExpectedChannels() throws {
        let header = try String(contentsOf: metalDirectory.appendingPathComponent("AtomicSurfaceShader.h"), encoding: .utf8)
        XCTAssertTrue(header.contains("struct AtomicSurface"))
        for channel in ["float3 baseColor;", "float opacity;", "float3 normal;", "float roughness;",
                        "float metallic;", "float specular;", "float clearcoat;", "float clearcoatRoughness;",
                        "float ambientOcclusion;", "float3 emission;"] {
            XCTAssertTrue(header.contains(channel), "AtomicSurface must declare \(channel)")
        }
        XCTAssertTrue(header.contains("float4 atomic_shade_surface("),
                      "the engine lighting entry point must be public")
    }

    /// Structural gate for the forward-lighting binding ABI. Every surface-shader host (hand-written or
    /// graph-generated) binds this exact set of textures; the list lives once in the header's
    /// `ATOMIC_FORWARD_LIGHTING_TEXTURE_LIST` X-macro, and the fragment signature, `atomic_shade_surface`,
    /// and its `shade_surface` forward all expand from it. Any change to the list is an ABI change with a
    /// ~12-app blast radius, so it must land deliberately: update this golden AND add a `CHANGELOG.md` line
    /// (the signature gate). Pinning order+slot+type also catches the silent-miswire this refactor removes
    /// — swapping two same-typed textures (e.g. specular ↔ brdfLUT) trips it.
    func testForwardLightingTextureBindingListIsPinned() throws {
        let header = try String(contentsOf: metalDirectory.appendingPathComponent("AtomicSurfaceShader.h"), encoding: .utf8)
        XCTAssertEqual(Self.parseLightingTextureList(header), [
            "texture2d<float> specularTexture @1",
            "depth2d_array<float> shadowTexture @3",
            "texturecube<float> irradianceTexture @8",
            "texturecube<float> prefilteredTexture @9",
            "texture2d<float> brdfLUT @10",
            "texturecube_array<float> pointShadowTexture @11",
            "depth2d_array<float> spotShadowTexture @12",
            "texture2d<float> refractiveSceneTexture @16",
            "texture2d<float> atmosphereTransmittanceLUT @22",
            "texture2d<float> atmosphereMultipleScatteringLUT @29",
            "texture3d<float> atmosphereAerialRadianceLUT @27",
            "texture3d<float> atmosphereAerialTransmittanceLUT @28",
            "texture2d_array<float> rtShadowMask @23",
        ], "forward-lighting binding ABI changed — update this golden and add a CHANGELOG.md entry (the signature gate)")
    }

    /// Extracts the `X(type, name, slot)` rows from the `ATOMIC_FORWARD_LIGHTING_TEXTURE_LIST` macro block,
    /// as "type name @slot" in declaration order. Scoped to the macro's continued lines so nothing else in
    /// the header can contribute rows.
    private static func parseLightingTextureList(_ header: String) -> [String] {
        guard let start = header.range(of: "#define ATOMIC_FORWARD_LIGHTING_TEXTURE_LIST(X)") else { return [] }
        var block = ""
        for line in header[start.lowerBound...].components(separatedBy: "\n") {
            block += line + "\n"
            if !line.hasSuffix("\\") { break } // the last continued line ends the macro
        }
        let regex = try! NSRegularExpression(pattern: #"X\(\s*([^,]+?)\s*,\s*(\w+)\s*,\s*(\d+)\s*\)"#)
        let ns = block as NSString
        return regex.matches(in: block, range: NSRange(location: 0, length: ns.length)).map { match in
            "\(ns.substring(with: match.range(at: 1))) \(ns.substring(with: match.range(at: 2))) @\(ns.substring(with: match.range(at: 3)))"
        }
    }
}

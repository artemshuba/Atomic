import Metal
import Testing
@testable import AtomicBase

/// What ``ShaderMaterialInputLayout`` reads from a compiled fragment, and what it refuses.
struct ShaderMaterialInputLayoutTests {
    private let device: MTLDevice

    init() throws {
        device = try #require(MTLCreateSystemDefaultDevice())
    }

    @Test func everySupportedMemberIsFound() throws {
        let layout = try #require(try layout(of: """
            texture2d<float> wear;
            float depth;
            texture2d_array<half> leaves;
            float2 scale;
            float3 tint;
            float4 area;
            texture2d<half> unread;
            """, reading: "inputs.wear.sample(s, 0) * inputs.depth"))

        #expect(layout.members == [
            .init(name: "wear", offset: 0, kind: .texture(.type2D)),
            .init(name: "depth", offset: 8, kind: .value(componentCount: 1)),
            .init(name: "leaves", offset: 16, kind: .texture(.type2DArray)),
            .init(name: "scale", offset: 24, kind: .value(componentCount: 2)),
            .init(name: "tint", offset: 32, kind: .value(componentCount: 3)),
            .init(name: "area", offset: 48, kind: .value(componentCount: 4)),
            .init(name: "unread", offset: 64, kind: .texture(.type2D))
        ])
        #expect(layout.byteCount == 80)
    }

    @Test func aFragmentWithoutTheStructHasNoLayout() throws {
        let library = try makeLibrary("fragment float4 f() { return 1; }")

        #expect(try make(library) == nil)
    }

    @Test(arguments: [
        "depth2d<float> member;", "texture2d<uint> member;", "texturecube<float> member;", "int member;",
        "sampler member;", "float4x4 member;", "array<texture2d<float>, 4> member;",
        "texture2d<float, access::write> member;"
    ])
    func anUnsupportedMemberIsNamed(declaration: String) {
        #expect(throwsDefinitionErrorMentioning("member") { try layout(of: declaration, reading: "1") })
    }

    @Test func aBufferThatIsNoStructIsRefused() throws {
        let library = try makeLibrary(
            "fragment float4 f(constant float4& tint [[buffer(6)]]) { return tint; }")

        #expect(throwsDefinitionErrorMentioning("tint") { try make(library) })
    }

    @Test func aStructOverTheLimitIsRefused() throws {
        let fitting = (0..<512).map { "texture2d<float> t\($0);" }.joined(separator: "\n")

        #expect(try layout(of: fitting, reading: "inputs.t0.sample(s, 0)")?.byteCount == 4096)
        #expect(throwsDefinitionErrorMentioning("4096") {
            try layout(of: fitting + "float over;", reading: "inputs.over")
        })
    }

    @Test func aDeviceWithoutTextureHandlesIsRefusedOnlyForInputs() throws {
        let plain = try makeLibrary("fragment float4 f() { return 1; }")
        let withInputs = try makeLibrary(source(of: "float depth;", reading: "inputs.depth"))

        #expect(try make(plain, supportsTextureHandles: false) == nil)
        #expect(throwsDefinitionErrorMentioning("tier 2") { try make(withInputs, supportsTextureHandles: false) })
    }

    /// Registration checks both fragments, and leaves an earlier definition in place when it throws.
    @Test func registrationChecksTheWeightedOITFragmentToo() throws {
        let library = try makeLibrary("""
            fragment float4 good() { return 1; }
            struct Bad { int member; };
            fragment float4 bad(constant Bad& inputs [[buffer(6)]]) { return inputs.member; }
            """)
        let registry = MetalShaderMaterialRegistry()

        #expect(throwsDefinitionErrorMentioning("bad: ") {
            try registry.register(
                MetalShaderMaterialDefinition(shaderID: "test", fragmentFunctionName: "good",
                                              oitFragmentFunctionName: "bad", library: library),
                defaultLibrary: nil)
        })
        #expect(!registry.contains(shaderID: "test"))
    }

    private func layout(of members: String, reading expression: String) throws -> ShaderMaterialInputLayout? {
        try make(makeLibrary(source(of: members, reading: expression)))
    }

    private func source(of members: String, reading expression: String) -> String {
        """
        constexpr sampler s;
        struct Inputs { \(members) };
        fragment float4 f(constant Inputs& inputs [[buffer(6)]]) { return float4(\(expression)); }
        """
    }

    private func makeLibrary(_ source: String) throws -> MTLLibrary {
        try device.makeLibrary(source: "#include <metal_stdlib>\nusing namespace metal;\n" + source, options: nil)
    }

    private func make(_ library: MTLLibrary, supportsTextureHandles: Bool = true) throws -> ShaderMaterialInputLayout? {
        try ShaderMaterialInputLayout.make(functionName: "f", library: library,
                                           supportsTextureHandles: supportsTextureHandles)
    }

    private func throwsDefinitionErrorMentioning(_ text: String, _ body: () throws -> some Any) -> Bool {
        do {
            _ = try body()
            return false
        } catch MetalRendererError.invalidShaderMaterialDefinition(let message) {
            return message.contains(text)
        } catch {
            return false
        }
    }
}

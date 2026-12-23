import Metal
import Testing
@testable import AtomicBase

/// What a fragment reads from its named inputs, checked by the values it writes.
struct ShaderMaterialInputBindingTests {
    /// Opaque white, which stands in for a texture that cannot be used.
    private static let placeholder = SIMD4<Float>(1, 1, 1, 1)

    @Test func twelveTexturesOfDifferentSizesReachTheirMembers() throws {
        let indices = 0..<12
        let harness = try ShaderMaterialInputHarness(
            members: indices.map { "texture2d<float> t\($0);" }.joined(),
            body: "switch (x) {" + indices.map { "case \($0): return inputs.t\($0).sample(s, 0.5);" }.joined()
                + "default: return 0; }")
        var inputs = ShaderMaterialInputs()
        for index in indices {
            inputs[texture: "t\(index)"] = texture(red: UInt8(index * 20 + 1), width: index + 1, height: 2 * index + 1)
        }

        let row = try harness.draw([ShaderMaterialInputHarness.material(inputs)])[0]
        for index in indices {
            #expect(row[index].x == Float(index * 20 + 1) / 255)
        }
        #expect(harness.binder.inputWriter.reported.isEmpty)
    }

    @Test func valuesOfEveryWidthAndArraySlicesSitBesideTextures() throws {
        let harness = try ShaderMaterialInputHarness(
            members: "float a; texture2d_array<half> leaves; float2 b; float3 c; float4 d; float unset;",
            body: """
                switch (x) {
                case 0: return float4(inputs.a, 0, 0, inputs.unset);
                case 1: return float4(inputs.b, 0, 0);
                case 2: return float4(inputs.c, 0);
                case 3: return inputs.d;
                case 4: return float4(inputs.leaves.sample(s, 0.5, 0));
                default: return float4(inputs.leaves.sample(s, 0.5, 1));
                }
                """)
        var inputs = ShaderMaterialInputs()
        for name in ["a", "b", "c", "d"] {
            inputs[value: name] = SIMD4(1, 2, 3, 4)
        }
        let leaves = DynamicTextureAsset(width: 1, height: 1, arrayLength: 2, mipmapped: false,
                                         initialBytes: [255, 0, 0, 255, 0, 255, 0, 255])
        inputs[texture: "leaves"] = .dynamic(leaves, colorEncoding: .linear)

        let row = try harness.draw([ShaderMaterialInputHarness.material(inputs)])[0]
        #expect(row[0] == SIMD4(1, 0, 0, 0))
        #expect(row[1] == SIMD4(1, 2, 0, 0))
        #expect(row[2] == SIMD4(1, 2, 3, 0))
        #expect(row[3] == SIMD4(1, 2, 3, 4))
        #expect(row[4] == SIMD4(1, 0, 0, 1))
        #expect(row[5] == SIMD4(0, 1, 0, 1))
        #expect(harness.binder.inputWriter.reported.isEmpty)
    }

    @Test func slotsAndNamedInputsWorkTogether() throws {
        let harness = try ShaderMaterialInputHarness(
            members: "texture2d<float> wear;",
            body: "return x == 0 ? inputs.wear.sample(s, 0.5) : slot.sample(s, 0.5) * params.vector0;",
            arguments: """
                , constant ShaderMaterialParameters& params [[buffer(5)]], texture2d<float> slot [[texture(18)]]
                """)
        let material = ShaderMaterialInputHarness.material(textures(["wear": 51]), textures: [texture(red: 102)])
        material.parameters.vector0 = .one

        let row = try harness.draw([material])[0]
        #expect(row[0].x == 51.0 / 255)
        #expect(row[1].x == 102.0 / 255)
    }

    /// Materials of one shader take turns in one encoder. Each keeps its own textures, made resident once.
    @Test func materialsOfOneShaderDoNotMix() throws {
        let harness = try wearHarness()
        let first = ShaderMaterialInputHarness.capture(ShaderMaterialInputHarness.material(textures(["wear": 10])))
        let second = ShaderMaterialInputHarness.capture(ShaderMaterialInputHarness.material(textures(["wear": 20])))

        let rows = try harness.draw([first, second, first, first, second])
        #expect(rows.map { $0[0].x * 255 }.map { $0.rounded() } == [10, 20, 10, 10, 20])
        #expect(harness.state.residentInputBlockCount == 2)
    }

    @Test func aChangedTextureAppearsInTheNextFrame() throws {
        let harness = try wearHarness()
        let dynamic = DynamicTextureAsset(width: 1, height: 1, mipmapped: false, initialBytes: [10, 0, 0, 255])
        let animated = try #require(AnimatedTextureAsset(frames: [texture(red: 30), texture(red: 40)]))
        let material = ShaderMaterialInputHarness.material(ShaderMaterialInputs())
        func red() throws -> Float { try (harness.draw([material])[0][0].x * 255).rounded() }

        material.inputs[texture: "wear"] = .dynamic(dynamic, colorEncoding: .linear)
        #expect(try red() == 10)
        dynamic.replaceSlice([20, 0, 0, 255])
        #expect(try red() == 20)

        material.inputs[texture: "wear"] = .animated(animated, colorEncoding: .linear)
        #expect(try red() == 30)
        animated.frameIndex = 1
        #expect(try red() == 40)

        material.inputs[texture: "wear"] = nil
        #expect(try red() == 255)
    }

    @Test func aValueEditUploadsNothing() throws {
        let harness = try ShaderMaterialInputHarness(
            members: "texture2d<float> wear; float depth;",
            body: "return float4(inputs.wear.sample(s, 0.5).r, inputs.depth, 0, 0);")
        let material = ShaderMaterialInputHarness.material(textures(["wear": 255]))
        material.inputs[value: "depth"] = SIMD4(1, 0, 0, 0)
        #expect(try harness.draw([material])[0][0] == SIMD4(1, 1, 0, 0))

        material.inputs[value: "depth"] = SIMD4(2, 0, 0, 0)
        #expect(try harness.draw([material])[0][0] == SIMD4(1, 2, 0, 0))
        #expect(harness.stats.textureUploadCount == 1)
    }

    @Test func unusableTexturesDrawThePlaceholderAndAreReportedOnce() throws {
        let harness = try ShaderMaterialInputHarness(
            members: "texture2d<float> unset; texture2d_array<float> flat; texture2d<float> integer; float depth;",
            body: """
                switch (x) {
                case 0: return inputs.unset.sample(s, 0.5);
                case 1: return inputs.flat.sample(s, 0.5, 0);
                case 2: return inputs.integer.sample(s, 0.5);
                default: return inputs.depth;
                }
                """)
        let integerTexture = try #require(harness.device.makeTexture(descriptor: .texture2DDescriptor(
            pixelFormat: .rgba8Uint, width: 1, height: 1, mipmapped: false)))
        var inputs = textures(["flat": 10, "typo": 20])
        inputs[texture: "integer"] = .external(ExternalTextureHandle(texture: integerTexture), colorEncoding: .linear)
        inputs[value: "dept"] = .one
        let material = ShaderMaterialInputHarness.material(inputs)

        for _ in 0..<2 {
            let row = try harness.draw([material])[0]
            #expect(row[0...2].allSatisfy { $0 == Self.placeholder })
            #expect(row[3] == .zero)
        }
        let expected: [(String, ShaderMaterialInputWriter.Problem)] = [
            ("unset", .textureNotSet), ("flat", .textureMismatch), ("integer", .textureMismatch),
            ("typo", .textureNotDeclared), ("dept", .valueNotDeclared)
        ]
        #expect(harness.binder.inputWriter.reported == Set(expected.map {
            .init(shaderID: ShaderMaterialInputHarness.shaderID, name: $0.0, problem: $0.1)
        }))
    }

    @Test func aTextureStillLoadingDrawsThePlaceholderInSilence() throws {
        let harness = try wearHarness()
        harness.cache.unpreparedResourcePolicy = .deferWithPlaceholder

        let row = try harness.draw([ShaderMaterialInputHarness.material(textures(["wear": 10]))])[0]
        #expect(row[0] == Self.placeholder)
        #expect(harness.binder.inputWriter.reported.isEmpty)
    }

    /// The host drops a texture right after its frame is submitted and others take its heap range, before the
    /// GPU has started. The frame must still show the first one, and let go of it afterwards.
    @Test func aTextureReleasedAfterSubmissionStillDraws() throws {
        let side = 64
        let harness = try wearHarness()
        weak var drawnBlock: ShaderMaterialInputBlock?
        let submission = try autoreleasepool {
            let capture = ShaderMaterialInputHarness.capture(
                ShaderMaterialInputHarness.material(textures(["wear": 10], side: side)))
            let submission = try harness.submit([capture])
            drawnBlock = harness.state.lastInputBlock
            return submission
        }

        try autoreleasepool {
            var stats = RendererStats()
            harness.cache.pruneTextureResourceCache(retaining: [], stats: &stats)
            #expect(stats.texturePruneCount == 1)
            // Another encoder takes over the state cache, which lets go of the submitted one's block.
            _ = try harness.submit([])
            for _ in 0..<8 {
                _ = harness.cache.resolveTexture(texture(red: 200, width: side, height: side), stats: &stats)
            }
        }
        #expect(drawnBlock != nil, "held until the GPU has finished")
        #expect((harness.finish(submission)[0][0].x * 255).rounded() == 10)
        #expect(drawnBlock == nil, "and no longer")
    }

    /// A stock pipeline claims every slot in its usage mask, and must still not get the block.
    @Test func aPipelineWithoutALayoutGetsNoBlock() throws {
        let harness = try wearHarness()
        let capture = ShaderMaterialInputHarness.capture(ShaderMaterialInputHarness.material(textures(["wear": 10])))
        let queue = try #require(harness.device.makeCommandQueue())
        let commandBuffer = try #require(queue.makeCommandBuffer())
        let pass = MTLRenderPassDescriptor()
        pass.renderTargetWidth = 1
        pass.renderTargetHeight = 1
        pass.defaultRasterSampleCount = 1
        let encoder = try #require(commandBuffer.makeRenderCommandEncoder(descriptor: pass))
        var stats = RendererStats()
        harness.state.begin(encoder, commandBuffer: commandBuffer)
        harness.binder.bind(capture, usage: .all.withoutShaderMaterialParameters, state: harness.state,
                            encoder: encoder, stats: &stats)
        encoder.endEncoding()

        #expect(harness.state.residentInputBlockCount == 0)
        #expect(stats.textureUploadCount == 0)
        #expect((try harness.draw([capture])[0][0].x * 255).rounded() == 10, "the same capture, once it has a pipeline")
    }

    private func wearHarness() throws -> ShaderMaterialInputHarness {
        try ShaderMaterialInputHarness(members: "texture2d<float> wear;", body: "return inputs.wear.sample(s, 0.5);")
    }

    private func textures(_ reds: [String: UInt8], side: Int = 1) -> ShaderMaterialInputs {
        reds.reduce(into: ShaderMaterialInputs()) {
            $0[texture: $1.key] = texture(red: $1.value, width: side, height: side)
        }
    }

    private func texture(red: UInt8, width: Int = 1, height: Int = 1) -> TextureReference {
        let bytes = [[UInt8]](repeating: [red, 0, 0, 255], count: width * height).flatMap { $0 }
        return .generated(TextureAsset(width: width, height: height, bytes: bytes), colorEncoding: .linear)
    }
}

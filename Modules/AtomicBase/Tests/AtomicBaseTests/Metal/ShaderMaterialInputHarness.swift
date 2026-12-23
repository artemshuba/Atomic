import Foundation
import Metal
import Testing
@testable import AtomicBase

/// Draws shader materials through the registry and the material binder alone, and reads back exact values.
///
/// Every material fills one row of a float target, so its fragment can answer a question per column.
final class ShaderMaterialInputHarness {
    /// Finds the test bundle, beside which the engine's resources lie.
    private final class BundleToken {}

    /// A committed frame the GPU has not started.
    struct Submission {
        let commandBuffer: MTLCommandBuffer
        let gate: MTLSharedEvent
        let target: MTLTexture
    }

    static let shaderID = "atomic.test.inputs"
    static let columnCount = 16

    let device: MTLDevice
    let cache: MetalResourceCache
    let binder: MetalMaterialBinder
    let state = MetalEncoderStateCache()
    let pipeline: ShaderMaterialPipeline
    private(set) var stats = RendererStats()
    /// CPU time the last frame took to bind and record its draws.
    private(set) var encodingDuration = Duration.zero
    private let queue: MTLCommandQueue
    /// The pipeline has the engine's vertex layout, so Metal wants a mesh bound although the triangle reads none.
    private let unreadMesh: MTLBuffer

    /// - Parameters:
    ///   - members: the members of the inputs struct; empty for a fragment that takes none.
    ///   - body: the statements of the fragment, which sees `inputs`, a nearest sampler `s` and the column `x`.
    ///   - arguments: further fragment arguments, each after a comma.
    init(members: String, body: String, arguments: String = "") throws {
        device = try #require(MTLCreateSystemDefaultDevice())
        queue = try #require(device.makeCommandQueue())
        unreadMesh = try #require(device.makeBuffer(length: 4096, options: .storageModeShared))
        cache = MetalResourceCache(device: device)
        binder = MetalMaterialBinder(resourceCache: cache)

        let inputsArgument = members.isEmpty ? "" : ", constant Inputs& inputs [[buffer(6)]]"
        let source = try ShaderMaterialABISource.header() + """
            struct Inputs { \(members.isEmpty ? "float unread;" : members) };
            vertex float4 v(uint id [[vertex_id]]) {
                return float4(id == 1 ? 3 : -1, id == 2 ? 3 : -1, 0, 1);
            }
            fragment float4 f(float4 position [[position]]\(inputsArgument)\(arguments)) {
                constexpr sampler s(filter::nearest);
                uint x = uint(position.x);
                \(body)
            }
            """
        let bundleURL = [Bundle(for: BundleToken.self), .main].lazy
            .compactMap { $0.url(forResource: "Atomic_AtomicBase", withExtension: "bundle") }.first
        let engineLibrary = try device.makeDefaultLibrary(bundle: #require(bundleURL.flatMap(Bundle.init(url:))))
        let registry = MetalShaderMaterialRegistry()
        try registry.register(
            MetalShaderMaterialDefinition(shaderID: Self.shaderID, fragmentFunctionName: "f", vertexFunctionName: "v",
                                          library: device.makeLibrary(source: source, options: nil)),
            defaultLibrary: engineLibrary)
        pipeline = try #require(registry.pipeline(
            for: Self.shaderID, device: device, defaultLibrary: engineLibrary, colorPixelFormat: .rgba32Float,
            depthPixelFormat: .invalid, sampleCount: 1, isBlendingEnabled: false))
    }

    static func material(_ inputs: ShaderMaterialInputs, textures: [TextureReference] = []) -> ShaderMaterial {
        ShaderMaterial(shaderID: shaderID, textures: textures, inputs: inputs)
    }

    static func capture(_ material: ShaderMaterial) -> RasterMaterialBox {
        RasterMaterialBox(RasterMaterialSnapshot(material: material))
    }

    /// Draws one row per material in one encoder and returns the rows.
    func draw(_ materials: [ShaderMaterial]) throws -> [[SIMD4<Float>]] {
        try draw(materials.map(Self.capture))
    }

    func draw(_ captures: [RasterMaterialBox]) throws -> [[SIMD4<Float>]] {
        try finish(submit(captures))
    }

    /// Commits a frame of one row per capture that the GPU does not start before ``finish(_:)``.
    func submit(_ captures: [RasterMaterialBox]) throws -> Submission {
        let submission = try Submission(commandBuffer: #require(queue.makeCommandBuffer()),
                                        gate: #require(device.makeSharedEvent()),
                                        target: makeTarget(rowCount: max(1, captures.count)))
        let commandBuffer = submission.commandBuffer
        commandBuffer.encodeWaitForEvent(submission.gate, value: 1)

        let pass = MTLRenderPassDescriptor()
        pass.colorAttachments[0].texture = submission.target
        pass.colorAttachments[0].loadAction = .clear
        pass.colorAttachments[0].storeAction = .store
        let encoder = try #require(commandBuffer.makeRenderCommandEncoder(descriptor: pass))
        state.begin(encoder, commandBuffer: commandBuffer)
        state.setRenderPipelineState(pipeline.state, on: encoder)
        encoder.setVertexBuffer(unreadMesh, offset: 0, index: 0)
        let start = ContinuousClock.now
        for (row, capture) in captures.enumerated() {
            encoder.setScissorRect(MTLScissorRect(x: 0, y: row, width: Self.columnCount, height: 1))
            binder.bind(capture, usage: pipeline.bindingUsage, inputLayout: pipeline.inputLayout, state: state,
                        encoder: encoder, stats: &stats)
            encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
        }
        encodingDuration = .now - start
        encoder.endEncoding()
        commandBuffer.commit()
        return submission
    }

    /// Lets the GPU draw the frame and returns its rows.
    func finish(_ submission: Submission) -> [[SIMD4<Float>]] {
        submission.gate.signaledValue = 1
        submission.commandBuffer.waitUntilCompleted()
        #expect(submission.commandBuffer.error == nil)
        return rows(of: submission.target)
    }

    private func makeTarget(rowCount: Int) throws -> MTLTexture {
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .rgba32Float, width: Self.columnCount, height: rowCount, mipmapped: false)
        descriptor.usage = .renderTarget
        descriptor.storageMode = .shared
        return try #require(device.makeTexture(descriptor: descriptor))
    }

    private func rows(of target: MTLTexture) -> [[SIMD4<Float>]] {
        (0..<target.height).map { row in
            var pixels = [SIMD4<Float>](repeating: .zero, count: target.width)
            target.getBytes(&pixels, bytesPerRow: target.width * MemoryLayout<SIMD4<Float>>.stride,
                            from: MTLRegionMake2D(0, row, target.width, 1), mipmapLevel: 0)
            return pixels
        }
    }
}

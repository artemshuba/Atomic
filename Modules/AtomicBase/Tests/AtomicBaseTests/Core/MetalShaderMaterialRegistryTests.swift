import Foundation
import Metal
import Testing
@testable import AtomicBase

/// When ``MetalShaderMaterialRegistry`` builds a pipeline on the spot and when in the background.
struct MetalShaderMaterialRegistryTests {
    /// Finds the test bundle, beside which the engine's resources lie.
    private final class BundleToken {}

    private static let shaderID = "atomic.test.registry"
    private static let landingDeadline: Duration = .seconds(15)

    private let device: MTLDevice
    private let engineLibrary: MTLLibrary
    private let registry = MetalShaderMaterialRegistry()

    init() throws {
        device = try #require(MTLCreateSystemDefaultDevice())
        let bundleURL = [Bundle(for: BundleToken.self), .main].lazy
            .compactMap { $0.url(forResource: "Atomic_AtomicBase", withExtension: "bundle") }.first
        engineLibrary = try device.makeDefaultLibrary(bundle: #require(bundleURL.flatMap(Bundle.init(url:))))
        try register(brightness: 1)
    }

    @Test func aStillBuildsAPipelineOnTheSpot() {
        registry.beginFrame(waitsForPipelines: true)

        #expect(pipeline() != nil)
        #expect(!registry.hasPendingPipelines)
    }

    @Test func aLiveFrameLeavesThePipelineToALaterOne() async throws {
        registry.beginFrame(waitsForPipelines: false)
        #expect(pipeline() == nil)
        #expect(registry.hasPendingPipelines)

        try await waitForPipelines()
        #expect(pipeline() != nil)
    }

    @Test func aStillDoesNotWaitForAPipelineUnderWay() async throws {
        registry.beginFrame(waitsForPipelines: false)
        _ = pipeline()
        registry.beginFrame(waitsForPipelines: true)

        #expect(pipeline() != nil)
        #expect(!registry.hasPendingPipelines)
    }

    @Test func aNewDefinitionDropsThePipelineUnderWay() async throws {
        registry.beginFrame(waitsForPipelines: false)
        _ = pipeline()
        try register(brightness: 0.5)
        #expect(!registry.hasPendingPipelines)

        #expect(pipeline() == nil)
        try await waitForPipelines()
        #expect(pipeline() != nil)
    }

    @Test func anUnknownShaderIsNotPending() {
        registry.unregister(shaderID: Self.shaderID)
        registry.beginFrame(waitsForPipelines: false)

        #expect(pipeline() == nil)
        #expect(!registry.hasPendingPipelines)
    }

    /// Begins live frames until the pipelines under way are in use.
    private func waitForPipelines() async throws {
        let start = ContinuousClock.now
        while registry.hasPendingPipelines, ContinuousClock.now - start < Self.landingDeadline {
            try await Task.sleep(for: .milliseconds(5))
            registry.beginFrame(waitsForPipelines: false)
        }
        #expect(!registry.hasPendingPipelines)
    }

    private func pipeline() -> ShaderMaterialPipeline? {
        registry.pipeline(for: Self.shaderID, device: device, defaultLibrary: engineLibrary,
                          colorPixelFormat: .rgba16Float, depthPixelFormat: .depth32Float, sampleCount: 1,
                          isBlendingEnabled: false)
    }

    private func register(brightness: Float) throws {
        let source = try ShaderMaterialABISource.header() + """
        fragment float4 f_registry(ShaderMaterialVertex in [[stage_in]],
                                   constant ShaderMaterialParameters& params [[buffer(5)]]) {
            return params.vector0 * \(brightness);
        }
        """
        try registry.register(
            MetalShaderMaterialDefinition(shaderID: Self.shaderID, fragmentFunctionName: "f_registry",
                                          library: device.makeLibrary(source: source, options: nil)),
            defaultLibrary: engineLibrary)
    }
}

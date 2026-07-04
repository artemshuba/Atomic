import Metal
import XCTest
@testable import AtomicBase

/// Behavioral cache-hit + invalidation coverage for the image-based-lighting precompute
/// (``MetalEnvironmentIBLPass``). The split-sum convolution (equirect→cube, irradiance, prefilter) is
/// GPU-heavy and runs once per environment source; a Plan↔Design switch or an idle frame must reuse the
/// built cubemaps. A silent per-frame rebuild is invisible to output (identical lighting), so this test
/// asserts the expensive path via the pass's `preparedTextureBuildCount` counter, mirroring the
/// `RendererStats.iblPrepareCount` per-frame stat the renderer publishes.
final class EnvironmentIBLCacheEffectivenessTests: XCTestCase {
    /// A small equirectangular HDR-like source. Zeroed contents are fine — the convolution still runs,
    /// and this test only measures *how many times* it runs, not the pixels it produces.
    private func makeEquirectSource(device: MTLDevice) throws -> MTLTexture {
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .rgba16Float, width: 16, height: 8, mipmapped: false)
        descriptor.usage = [.shaderRead]
        descriptor.storageMode = .private
        return try XCTUnwrap(device.makeTexture(descriptor: descriptor))
    }

    /// The same environment source built twice must run the GPU convolution exactly once — the second
    /// `build` returns `.ready` from the cached maps. A 100%-miss (rebuild every call) would show
    /// `preparedTextureBuildCount == 2` here.
    @MainActor
    func testUnchangedEnvironmentBuildsOnce() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal device unavailable") }
        let queue = try XCTUnwrap(device.makeCommandQueue())
        let library = try makeAtomicBaseLibrary(device: device)
        let pass = MetalEnvironmentIBLPass(device: device)
        try pass.configure(library: library)

        let source = try makeEquirectSource(device: device)

        XCTAssertEqual(pass.build(from: source, commandQueue: queue), .ready)
        XCTAssertEqual(pass.preparedTextureBuildCount, 1, "First build must run the split-sum convolution once.")

        XCTAssertEqual(pass.build(from: source, commandQueue: queue), .ready)
        XCTAssertEqual(
            pass.preparedTextureBuildCount,
            1,
            "Re-building the same environment source must reuse the cached maps, not re-run the convolution."
        )
    }

    /// A different environment source (host loads a new HDR) is a real cache miss, so the convolution
    /// runs again — exactly once for the new source, then hits.
    @MainActor
    func testEnvironmentChangeRebuildsOnce() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal device unavailable") }
        let queue = try XCTUnwrap(device.makeCommandQueue())
        let library = try makeAtomicBaseLibrary(device: device)
        let pass = MetalEnvironmentIBLPass(device: device)
        try pass.configure(library: library)

        let first = try makeEquirectSource(device: device)
        XCTAssertEqual(pass.build(from: first, commandQueue: queue), .ready)
        XCTAssertEqual(pass.build(from: first, commandQueue: queue), .ready)
        XCTAssertEqual(pass.preparedTextureBuildCount, 1)

        let second = try makeEquirectSource(device: device)
        XCTAssertEqual(pass.build(from: second, commandQueue: queue), .ready)
        XCTAssertEqual(
            pass.preparedTextureBuildCount,
            2,
            "A new environment source must rebuild the IBL maps exactly once."
        )
        XCTAssertEqual(pass.build(from: second, commandQueue: queue), .ready)
        XCTAssertEqual(pass.preparedTextureBuildCount, 2, "The new source must then hit the cache.")
    }

    /// Clearing the environment (`nil` source) then re-supplying it must rebuild, since the prepared
    /// maps were dropped — the invalidation path the renderer drives on a Plan↔Design switch.
    @MainActor
    func testClearingEnvironmentInvalidatesCache() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal device unavailable") }
        let queue = try XCTUnwrap(device.makeCommandQueue())
        let library = try makeAtomicBaseLibrary(device: device)
        let pass = MetalEnvironmentIBLPass(device: device)
        try pass.configure(library: library)

        let source = try makeEquirectSource(device: device)
        XCTAssertEqual(pass.build(from: source, commandQueue: queue), .ready)
        XCTAssertEqual(pass.preparedTextureBuildCount, 1)

        pass.invalidatePreparedEnvironment()
        XCTAssertEqual(pass.build(from: source, commandQueue: queue), .ready)
        XCTAssertEqual(
            pass.preparedTextureBuildCount,
            2,
            "After invalidation the same source must rebuild once."
        )
    }

    private func makeAtomicBaseLibrary(device: MTLDevice) throws -> MTLLibrary {
        let testBundle = Bundle(for: EnvironmentIBLCacheEffectivenessTests.self)
        for bundle in [testBundle, Bundle.main] {
            if let url = bundle.url(forResource: "Atomic_AtomicBase", withExtension: "bundle"),
               let resourceBundle = Bundle(url: url),
               let library = try? device.makeDefaultLibrary(bundle: resourceBundle) {
                return library
            }
            if let library = try? device.makeDefaultLibrary(bundle: bundle) {
                return library
            }
        }
        throw XCTSkip("AtomicBase Metal library unavailable")
    }
}

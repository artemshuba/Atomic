import Metal
import XCTest

@testable import AtomicBase

/// Runs ``SurfaceShadowTexelSelection`` over a handful of surface points.
struct SurfaceShadowSelectionProbe {
    /// A point of a surface and the way it faces.
    struct Point {
        let position: SIMD3<Float>
        let normal: SIMD3<Float>

        init(_ position: SIMD3<Float>, normal: SIMD3<Float> = SIMD3(0, 1, 0)) {
            self.position = position
            self.normal = normal
        }
    }

    /// The sun straight overhead.
    static let sun = GPURTShadowLight(positionOrDirectionAndType: SIMD4(0, 1, 0, 1), params: SIMD4(0.01, 0, 0, 0))
    static let sky = GPURTShadowLight(positionOrDirectionAndType: SIMD4(0, 1, 0, GPURTShadowLight.skyType),
                                      params: .zero)

    private let queue: MTLCommandQueue
    private let pipeline: MTLComputePipelineState

    init() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        queue = try XCTUnwrap(device.makeCommandQueue())
        pipeline = try MetalPipelineFactory.makeComputePipelineState(
            device: device, library: Self.makeLibrary(device: device), function: "surface_shadow_select")
    }

    /// The indices of the `points` picked for each of `lights`, in order.
    func pick(_ points: [Point], regions: SurfaceShadowRegions?, lights: [GPURTShadowLight],
              skyChange: SurfaceSkyChange? = nil) throws -> [[Int]] {
        let texels = points.map {
            LightmapAtlasLayout.Texel(position: SIMD4($0.position, 0), normal: SIMD4($0.normal, 0))
        }
        let buffer = try XCTUnwrap(queue.device.makeBuffer(
            bytes: texels, length: texels.count * MemoryLayout<LightmapAtlasLayout.Texel>.stride,
            options: .storageModeShared))
        let selection = SurfaceShadowTexelSelection(regions: regions, lights: lights, skyAim: 0)
        selection.encode(texels: buffer, count: points.count, skyChange: skyChange, pipeline: pipeline, queue: queue)

        return try XCTUnwrap(waitForLists(of: selection)).map(indices)
    }

    private func waitForLists(of selection: SurfaceShadowTexelSelection) -> [SurfaceShadowTexelSelection.List]? {
        let deadline = Date(timeIntervalSinceNow: 5)
        while Date() < deadline {
            if case .finished(let lists) = selection.result() { return lists }
            Thread.sleep(forTimeInterval: 0.001)
        }
        return nil
    }

    private func indices(of list: SurfaceShadowTexelSelection.List) throws -> [Int] {
        guard list.count > 0 else { return [] }

        let length = list.count * MemoryLayout<UInt32>.stride
        let copy = try XCTUnwrap(queue.device.makeBuffer(length: length, options: .storageModeShared))
        let commandBuffer = try XCTUnwrap(queue.makeCommandBuffer())
        let blit = try XCTUnwrap(commandBuffer.makeBlitCommandEncoder())
        blit.copy(from: list.indices, sourceOffset: 0, to: copy, destinationOffset: 0, size: length)
        blit.endEncoding()
        commandBuffer.commit()
        commandBuffer.waitUntilCompleted()
        let picked = copy.contents().bindMemory(to: UInt32.self, capacity: list.count)
        return (0..<list.count).map { Int(picked[$0]) }.sorted()
    }

    private static func makeLibrary(device: MTLDevice) throws -> MTLLibrary {
        for bundle in [Bundle(for: SurfaceShadowRegionsTests.self), Bundle.main] {
            if let url = bundle.url(forResource: "Atomic_AtomicBase", withExtension: "bundle"),
               let resources = Bundle(url: url),
               let library = try? device.makeDefaultLibrary(bundle: resources) { return library }
        }
        throw XCTSkip("AtomicBase Metal library bundle unavailable")
    }
}

import CoreGraphics
import XCTest
import Metal
import simd
@testable import AtomicBase

/// GTAO: the `aoTechnique` settings contract (default `.ssao` keeps every
/// pre-item-25 output byte-identical) and the horizon-slice kernel driven at pass level against
/// synthetic depth — flat plane (no occlusion), grazing plane (no self-occlusion, the classic
/// depth-only-AO failure), and a step edge (occluded boundary, clean interior).
@MainActor
final class GroundTruthAmbientOcclusionTests: XCTestCase {

    // MARK: - Settings contract

    func testTechniqueDefaultsPreserveSSAO() {
        let defaults = RendererAmbientOcclusionSettings()
        XCTAssertEqual(defaults.technique, .ssao, "default technique must keep the historical estimator")
        XCTAssertEqual(defaults.quality, .balanced)
        XCTAssertEqual(defaults.gpuTechniqueParams.x, 0, "SSAO packs technique 0 (the appended-slot default)")

        let gtao = RendererAmbientOcclusionSettings(technique: .gtao)
        XCTAssertEqual(gtao.gpuTechniqueParams, SIMD4<Float>(1, 2, 4, 0), "balanced = 2 slices x 4 steps")
        let high = RendererAmbientOcclusionSettings(technique: .gtao, quality: .high)
        XCTAssertEqual(high.gpuTechniqueParams, SIMD4<Float>(1, 3, 6, 0), "high = 3 slices x 6 steps")
        XCTAssertEqual(gtao.sanitized().technique, .gtao, "sanitized() must preserve the technique")
    }

    // MARK: - GPU kernel (pass level, synthetic depth)

    private struct Harness {
        let device: MTLDevice
        let queue: MTLCommandQueue
        let pass: MetalAmbientOcclusionPass
    }

    /// 60° vertical FOV, square aspect — P11/A/B are read from this exactly like the renderer does.
    private let projection = Matrix4x4.perspective(fovY: 60 * .pi / 180, aspect: 1, near: 0.1, far: 100)

    private func makeHarness() throws -> Harness {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal device unavailable") }
        let queue = try XCTUnwrap(device.makeCommandQueue())
        let library = try makeAtomicBaseLibrary(device: device)
        return Harness(device: device, queue: queue, pass: try MetalAmbientOcclusionPass(device: device, library: library))
    }

    /// Device depth for a plane at positive view distance `d` under `projection`
    /// (`viewDist = B / (depth + A)` inverted).
    private func deviceDepth(viewDistance d: Float) -> Float {
        let a = projection[2, 2]
        let b = projection[2, 3]
        return b / d - a
    }

    /// Encodes the GTAO estimator (via the reduced AO pass entry, the same `raster_ssao_factor`
    /// dispatch the composite uses) over a synthetic per-pixel view-distance field.
    private func encodeGTAO(
        harness: Harness,
        size: Int = 64,
        worldRadius: Float = 0.5,
        intensity: Float = 1,
        viewDistance: (Int, Int) -> Float
    ) throws -> MTLTexture {
        let device = harness.device
        let depthDescriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .depth32Float, width: size, height: size, mipmapped: false)
        depthDescriptor.usage = [.renderTarget, .shaderRead]
        depthDescriptor.storageMode = .private
        let depth = try XCTUnwrap(device.makeTexture(descriptor: depthDescriptor))
        let factorDescriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .r16Float, width: size, height: size, mipmapped: false)
        factorDescriptor.usage = [.shaderWrite, .shaderRead]
        factorDescriptor.storageMode = .private
        let factor = try XCTUnwrap(device.makeTexture(descriptor: factorDescriptor))

        var depthValues = [Float](repeating: 0, count: size * size)
        for y in 0..<size {
            for x in 0..<size {
                depthValues[y * size + x] = deviceDepth(viewDistance: viewDistance(x, y))
            }
        }
        let bytesPerRow = size * MemoryLayout<Float>.stride
        let staging = try XCTUnwrap(device.makeBuffer(
            bytes: &depthValues, length: bytesPerRow * size, options: .storageModeShared))
        let uploadCmd = try XCTUnwrap(harness.queue.makeCommandBuffer())
        let upload = try XCTUnwrap(uploadCmd.makeBlitCommandEncoder())
        upload.copy(from: staging, sourceOffset: 0, sourceBytesPerRow: bytesPerRow,
                    sourceBytesPerImage: bytesPerRow * size,
                    sourceSize: MTLSize(width: size, height: size, depth: 1),
                    to: depth, destinationSlice: 0, destinationLevel: 0,
                    destinationOrigin: MTLOrigin(x: 0, y: 0, z: 0))
        upload.endEncoding()
        uploadCmd.commit()
        uploadCmd.waitUntilCompleted()

        let settings = RendererAmbientOcclusionSettings(
            isEnabled: true, intensity: intensity, radiusMode: .world,
            worldRadius: worldRadius, technique: .gtao)
        var uniforms = GPURasterPostUniforms.identity
        uniforms.aoParams = settings.gpuParams
        uniforms.aoWorldParams = settings.gpuWorldParams(projectionMatrix: projection)
        uniforms.aoDepthParams = settings.gpuDepthParams(projectionMatrix: projection)
        uniforms.aoTechniqueParams = settings.gpuTechniqueParams

        let cmd = try XCTUnwrap(harness.queue.makeCommandBuffer())
        let encoder = try XCTUnwrap(harness.pass.makeEncoder(commandBuffer: cmd))
        harness.pass.encode(sceneDepth: depth, target: factor, postUniforms: uniforms, encoder: encoder)
        encoder.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()
        return factor
    }

    private func readFactor(_ harness: Harness, _ texture: MTLTexture, _ x: Int, _ y: Int) throws -> Float {
        let bytesPerRow = texture.width * MemoryLayout<Float16>.stride
        let buffer = try XCTUnwrap(harness.device.makeBuffer(
            length: bytesPerRow * texture.height, options: .storageModeShared))
        let cmd = try XCTUnwrap(harness.queue.makeCommandBuffer())
        let blit = try XCTUnwrap(cmd.makeBlitCommandEncoder())
        blit.copy(from: texture, sourceSlice: 0, sourceLevel: 0, sourceOrigin: MTLOrigin(x: 0, y: 0, z: 0),
                  sourceSize: MTLSize(width: texture.width, height: texture.height, depth: 1),
                  to: buffer, destinationOffset: 0, destinationBytesPerRow: bytesPerRow,
                  destinationBytesPerImage: bytesPerRow * texture.height)
        blit.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()
        let pointer = buffer.contents().bindMemory(to: Float16.self, capacity: texture.width * texture.height)
        return Float(pointer[y * texture.width + x])
    }

    /// A flat plane facing the camera is fully visible: the cosine-weighted horizon integral must
    /// come out ≈ 1 (this pins the arc integral's normalization — a sign or γ bug reads as
    /// systematic darkening here).
    func testFlatPlaneIsUnoccluded() throws {
        let harness = try makeHarness()
        let factor = try encodeGTAO(harness: harness) { _, _ in 3.0 }
        for (x, y) in [(32, 32), (16, 48), (48, 16)] {
            let v = try readFactor(harness, factor, x, y)
            XCTAssertEqual(v, 1.0, accuracy: 0.03, "flat plane must not self-occlude at (\(x),\(y))")
        }
    }

    /// A steeply tilted plane must not self-occlude either — the classic depth-only-AO failure the
    /// GTAO normal reconstruction + hemisphere clamp fix. The view distance ramps 30% across the
    /// frame (a strongly grazing surface).
    func testGrazingPlaneDoesNotSelfOcclude() throws {
        let harness = try makeHarness()
        let size = 64
        let factor = try encodeGTAO(harness: harness, size: size) { x, _ in
            2.0 + 0.6 * Float(x) / Float(size)
        }
        let center = try readFactor(harness, factor, size / 2, size / 2)
        XCTAssertGreaterThan(center, 0.9, "a grazing plane must stay (nearly) unoccluded, got \(center)")
    }

    /// A depth step (near left wall / far right floor): the far side adjacent to the step is
    /// occluded by the nearer geometry rising toward the camera; the far interior, outside the
    /// world radius's projected reach, stays clean.
    func testStepEdgeOccludesBoundaryOnly() throws {
        let harness = try makeHarness()
        let size = 64
        // 0.2 m step at 2 m distance, 0.35 m radius (projects to ~10 px of horizon reach).
        let factor = try encodeGTAO(harness: harness, size: size, worldRadius: 0.35) { x, _ in
            x < size / 2 ? 1.8 : 2.0
        }
        let boundary = try readFactor(harness, factor, size / 2 + 2, size / 2)
        let interior = try readFactor(harness, factor, size - 4, size / 2)
        XCTAssertLessThan(boundary, 0.9, "the far side at the step must be occluded, got \(boundary)")
        XCTAssertGreaterThan(interior, 0.97, "the far interior must stay clean, got \(interior)")
        XCTAssertLessThan(boundary, interior - 0.05, "occlusion must be localized to the boundary")
    }

    /// Zero technique params (every pre-item-25 caller, including `.identity`) must keep the SSAO
    /// dispatch — the byte-identity guarantee at the uniform level.
    func testZeroTechniqueParamsKeepSSAODispatch() {
        XCTAssertEqual(GPURasterPostUniforms.identity.aoTechniqueParams, .zero)
        XCTAssertEqual(RendererAmbientOcclusionSettings().gpuTechniqueParams.x, 0)
    }

    // MARK: - Helpers

    private func makeAtomicBaseLibrary(device: MTLDevice) throws -> MTLLibrary {
        for bundle in [Bundle(for: GroundTruthAmbientOcclusionTests.self), Bundle.main] {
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

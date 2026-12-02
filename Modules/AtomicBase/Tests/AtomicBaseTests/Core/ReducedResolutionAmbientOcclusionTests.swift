import CoreGraphics
import XCTest
import Metal
import simd
@testable import AtomicBase

/// Reduced-resolution SSAO: the world estimator is resolution-bound, so it moves
/// into its own pass at `RendererAmbientOcclusionSettings.resolutionScale × native` and the post
/// composite reconstructs the full-resolution factor with a depth-aware bilateral upsample. These
/// tests cover the settings contract (clamps/packing/default preservation), the reduced pass driven
/// directly against a synthetic depth buffer (pixel mode is undithered, so its factors are exact),
/// and the stills contract (offscreen renders stay on the inline full-resolution path).
@MainActor
final class ReducedResolutionAmbientOcclusionTests: XCTestCase {

    // MARK: - Settings contract

    func testResolutionScaleClampsAndSanitizes() {
        XCTAssertEqual(RendererAmbientOcclusionSettings(resolutionScale: 0.05).resolutionScale, 0.25)
        XCTAssertEqual(RendererAmbientOcclusionSettings(resolutionScale: 4).resolutionScale, 1)
        XCTAssertEqual(RendererAmbientOcclusionSettings(resolutionScale: 0.5).resolutionScale, 0.5)
        let sanitized = RendererAmbientOcclusionSettings(resolutionScale: 9).sanitized()
        XCTAssertEqual(sanitized.resolutionScale, 1)
        XCTAssertEqual(sanitized.upsampleFilter, .depthAware)
    }

    func testDefaultPreservesFullResolutionInlinePath() {
        let defaults = RendererAmbientOcclusionSettings()
        XCTAssertEqual(defaults.resolutionScale, 1, "default must keep the historical full-resolution path")
        XCTAssertFalse(defaults.usesReducedResolution)
        XCTAssertTrue(RendererAmbientOcclusionSettings(resolutionScale: 0.5).usesReducedResolution)
    }

    func testDenoiseStrengthClampsAndGates() {
        // Default off: the raw estimator output must stay byte-identical.
        let defaults = RendererAmbientOcclusionSettings()
        XCTAssertEqual(defaults.denoiseStrength, 0, "denoise must default off (byte-identity)")
        XCTAssertFalse(defaults.usesDenoise)

        XCTAssertEqual(RendererAmbientOcclusionSettings(denoiseStrength: -1).denoiseStrength, 0)
        XCTAssertEqual(RendererAmbientOcclusionSettings(denoiseStrength: 3).denoiseStrength, 1)
        XCTAssertEqual(RendererAmbientOcclusionSettings(denoiseStrength: 0.5).sanitized().denoiseStrength, 0.5)

        // usesDenoise requires AO itself to be on.
        XCTAssertFalse(RendererAmbientOcclusionSettings(isEnabled: false, denoiseStrength: 1).usesDenoise)
        XCTAssertTrue(RendererAmbientOcclusionSettings(isEnabled: true, denoiseStrength: 1).usesDenoise)

        // Kernel radius widens 1 → 3 texels across the strength range.
        XCTAssertEqual(RendererAmbientOcclusionSettings(denoiseStrength: 0.01).gpuDenoiseParams.z, 1)
        XCTAssertEqual(RendererAmbientOcclusionSettings(denoiseStrength: 0.5).gpuDenoiseParams.z, 2)
        XCTAssertEqual(RendererAmbientOcclusionSettings(denoiseStrength: 1).gpuDenoiseParams.z, 3)
    }

    func testUpsampleParamsPackModeAndSigma() {
        let depthAware = RendererAmbientOcclusionSettings(resolutionScale: 0.5, upsampleFilter: .depthAware)
        // Inactive this frame → mode 0 (composite estimates AO inline).
        XCTAssertEqual(depthAware.gpuUpsampleParams(reducedActive: false).x, 0)
        // Active → mode 2 for depth-aware, mode 1 for bilinear; y carries the metre sigma.
        let active = depthAware.gpuUpsampleParams(reducedActive: true)
        XCTAssertEqual(active.x, 2)
        XCTAssertGreaterThan(active.y, 0)
        let bilinear = RendererAmbientOcclusionSettings(resolutionScale: 0.5, upsampleFilter: .bilinear)
        XCTAssertEqual(bilinear.gpuUpsampleParams(reducedActive: true).x, 1)
    }

    // MARK: - Reduced pass (GPU)

    private struct Harness {
        let device: MTLDevice
        let queue: MTLCommandQueue
        let pass: MetalAmbientOcclusionPass
    }

    private func makeHarness() throws -> Harness {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal device unavailable") }
        let queue = try XCTUnwrap(device.makeCommandQueue())
        let library = try makeAtomicBaseLibrary(device: device)
        return Harness(device: device, queue: queue, pass: try MetalAmbientOcclusionPass(device: device, library: library))
    }

    /// Encodes the reduced AO pass over a `fullSize × fullSize` device-depth buffer (filled per column
    /// by `depthForColumn`) into a `reducedSize × reducedSize` r16Float factor target, pixel mode.
    private func encodeReducedAO(
        harness: Harness,
        fullSize: Int,
        reducedSize: Int,
        radiusPixels: Float = 4,
        intensity: Float = 1,
        depthForColumn: (Int) -> Float
    ) throws -> MTLTexture {
        let device = harness.device
        let depth = try XCTUnwrap(makeTexture(device, fullSize, fullSize, .depth32Float, usage: [.renderTarget, .shaderRead]))
        let factor = try XCTUnwrap(makeTexture(device, reducedSize, reducedSize, .r16Float, usage: [.shaderWrite, .shaderRead]))

        // Upload the per-column device depth through a shared staging buffer + blit (a depth texture
        // cannot be written directly, so stage a Float32 depth image and copy it in).
        var depthValues = [Float](repeating: 0, count: fullSize * fullSize)
        for y in 0..<fullSize {
            for x in 0..<fullSize {
                depthValues[y * fullSize + x] = depthForColumn(x)
            }
        }
        let bytesPerRow = fullSize * MemoryLayout<Float>.stride
        let staging = try XCTUnwrap(device.makeBuffer(bytes: &depthValues, length: bytesPerRow * fullSize, options: .storageModeShared))
        let uploadCmd = try XCTUnwrap(harness.queue.makeCommandBuffer())
        let upload = try XCTUnwrap(uploadCmd.makeBlitCommandEncoder())
        upload.copy(from: staging, sourceOffset: 0, sourceBytesPerRow: bytesPerRow, sourceBytesPerImage: bytesPerRow * fullSize,
                    sourceSize: MTLSize(width: fullSize, height: fullSize, depth: 1),
                    to: depth, destinationSlice: 0, destinationLevel: 0, destinationOrigin: MTLOrigin(x: 0, y: 0, z: 0))
        upload.endEncoding()
        uploadCmd.commit()
        uploadCmd.waitUntilCompleted()

        var uniforms = GPURasterPostUniforms.identity
        uniforms.aoParams = SIMD4<Float>(1, intensity, radiusPixels, 0.002)
        uniforms.aoWorldParams = SIMD4<Float>(0, 0.5, 1, 0) // pixel mode (undithered, deterministic)
        let cmd = try XCTUnwrap(harness.queue.makeCommandBuffer())
        let encoder = try XCTUnwrap(harness.pass.makeEncoder(commandBuffer: cmd))
        harness.pass.encode(sceneDepth: depth, target: factor, postUniforms: uniforms, encoder: encoder)
        encoder.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()
        return factor
    }

    /// A flat depth plane has no concavity: every reduced texel must read a factor of 1 (no false
    /// self-occlusion), proving the estimator is wired and reads the full-resolution depth correctly.
    func testFlatDepthProducesNoOcclusion() throws {
        let harness = try makeHarness()
        let reducedSize = 8
        let factor = try encodeReducedAO(harness: harness, fullSize: 16, reducedSize: reducedSize) { _ in 0.6 }
        for y in 0..<reducedSize {
            for x in 0..<reducedSize {
                let f = readPixelR16F(factor, x, y, device: harness.device, queue: harness.queue)
                XCTAssertEqual(f, 1, accuracy: 0.01, "flat depth must not self-occlude at (\(x),\(y))")
            }
        }
    }

    /// A depth step (near left half / far right half) darkens the far side at the boundary — its
    /// neighbours are nearer, so the concavity estimator occludes it — while the far interior, whose
    /// neighbourhood is uniform, stays unoccluded. This exercises the reduced pass end to end.
    func testDepthStepDarkensOccludedBoundary() throws {
        let harness = try makeHarness()
        let factor = try encodeReducedAO(harness: harness, fullSize: 16, reducedSize: 8) { x in
            x < 8 ? 0.5 : 0.6
        }
        // Reduced texel rx maps to full-res column 2·rx+1: rx=4 → col 9 (far side, adjacent to the
        // near half); rx=7 → col 15 (far interior, uniform neighbourhood).
        let boundary = readPixelR16F(factor, 4, 4, device: harness.device, queue: harness.queue)
        let interior = readPixelR16F(factor, 7, 4, device: harness.device, queue: harness.queue)
        XCTAssertEqual(interior, 1, accuracy: 0.01, "the far interior must stay unoccluded")
        XCTAssertLessThan(boundary, 0.99, "the far side at the depth step must be occluded by the nearer half")
    }

    // MARK: - Stills contract

    /// Offscreen stills always evaluate AO inline at full resolution (the quality path), so
    /// `resolutionScale` must not change their output — a still at 0.5 must be byte-identical to the
    /// same scene at 1.
    func testStillsIgnoreResolutionScale() async throws {
        let renderer = try MetalRenderer()
        let scene = Scene(environment: SceneEnvironment(
            background: .color(Vector3(0, 0, 0), colorEncoding: .linear),
            ambientLight: .color(Vector3(1, 1, 1))))
        let gray = BasicMaterial(color: Vector3(0.7, 0.7, 0.7))
        scene.addMesh(name: "Floor", mesh: Primitives.cube(size: 4), material: gray, position: Vector3(0, -2, 0))
        scene.addMesh(name: "Wall", mesh: Primitives.cube(size: 4), material: gray, position: Vector3(0, 2, -2))
        scene.addCamera(position: Vector3(0, 1.2, 2.5), lookAt: Vector3(0, 0.3, 0), fov: 60)
        let camera = try XCTUnwrap(scene.activeCamera)
        let options = RenderImageOptions(supersampleFactor: 1, includesPostProcessing: true)
        let size = CGSize(width: 96, height: 96)

        renderer.ambientOcclusion = RendererAmbientOcclusionSettings(
            isEnabled: true, intensity: 1, radiusMode: .world, worldRadius: 0.5, resolutionScale: 1)
        let __pt59 = await renderer.renderImage(scene: scene, camera: camera, size: size, options: options)
        let full = try XCTUnwrap(__pt59)
        renderer.ambientOcclusion = RendererAmbientOcclusionSettings(
            isEnabled: true, intensity: 1, radiusMode: .world, worldRadius: 0.5, resolutionScale: 0.5)
        let __pt60 = await renderer.renderImage(scene: scene, camera: camera, size: size, options: options)
        let reduced = try XCTUnwrap(__pt60)

        XCTAssertEqual(full.rgba8Pixels, reduced.rgba8Pixels,
                       "stills must stay on the inline full-resolution AO path regardless of resolutionScale")
    }

    // MARK: - helpers

    private func makeTexture(
        _ device: MTLDevice, _ w: Int, _ h: Int, _ format: MTLPixelFormat, usage: MTLTextureUsage
    ) -> MTLTexture? {
        let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: format, width: w, height: h, mipmapped: false)
        d.usage = usage
        d.storageMode = .private
        return device.makeTexture(descriptor: d)
    }

    private func readPixelR16F(
        _ tex: MTLTexture, _ x: Int, _ y: Int, device: MTLDevice, queue: MTLCommandQueue
    ) -> Float {
        let bytesPerRow = tex.width * MemoryLayout<Float16>.stride
        let buffer = device.makeBuffer(length: bytesPerRow * tex.height, options: .storageModeShared)!
        let cmd = queue.makeCommandBuffer()!
        let blit = cmd.makeBlitCommandEncoder()!
        blit.copy(from: tex, sourceSlice: 0, sourceLevel: 0, sourceOrigin: MTLOrigin(x: 0, y: 0, z: 0),
                  sourceSize: MTLSize(width: tex.width, height: tex.height, depth: 1),
                  to: buffer, destinationOffset: 0, destinationBytesPerRow: bytesPerRow,
                  destinationBytesPerImage: bytesPerRow * tex.height)
        blit.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()
        let ptr = buffer.contents().bindMemory(to: Float16.self, capacity: tex.width * tex.height)
        return Float(ptr[y * tex.width + x])
    }

    private func makeAtomicBaseLibrary(device: MTLDevice) throws -> MTLLibrary {
        for bundle in [Bundle(for: ReducedResolutionAmbientOcclusionTests.self), Bundle.main] {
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

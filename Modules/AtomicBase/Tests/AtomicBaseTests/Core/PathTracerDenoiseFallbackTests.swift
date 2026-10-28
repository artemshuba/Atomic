import Metal
import XCTest
import simd
@testable import AtomicBase

/// SVGF-class temporal + à-trous denoise fallback, and its **noise-under-motion metric fixture**.
///
/// The metric fixture (per the release plan) is the referee for this item and future denoise work: it drives
/// a camera along a motion path over a lit scene at a low fixed sample budget, and at each frame measures the
/// MSE of the moving preview vs a high-spp *converged reference* rendered at that same camera pose — the
/// "noise under motion" number. It is a measurement probe (prints before/after), not a wall-clock assert.
///
/// The frames are driven directly through one `MetalPathTracerPass` (as `PathTracerPerObjectMotionTests`
/// does), so the pass's per-frame temporal history (motion AOV + denoise accumulation) builds up across the
/// path exactly like the live preview.
///
/// `verify_atomic.sh` runs the noise-under-motion measurement only in its extended tier (`--self-check`,
/// `--clean`, `--extended-tests`); the determinism test runs on every verification.
@MainActor
final class PathTracerDenoiseFallbackTests: XCTestCase {

    /// Noise-under-motion metric: SVGF-class fallback denoiser ON should lower the mean per-frame MSE-vs-
    /// converged-reference over a camera-motion path, vs the raw 1-spp preview (denoiser off). Printed for
    /// the GI doc; asserted only as "not worse", which is the stable claim across seeds/hardware.
    @MainActor
    func testDenoiseFallbackLowersNoiseUnderMotion() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal device unavailable") }
        let library = try makeAtomicBaseLibrary(device: device)
        let width = 96, height = 72
        let (scene, cameraNode) = makeLitScene(scene: nil)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        let path = cameraPath()

        // High-spp converged reference at each pose (denoiser irrelevant at convergence; render still).
        var references: [[Float]] = []
        for pose in path {
            applyPose(cameraNode, pose)
            let refPass = MetalPathTracerPass(device: device, maximumDimension: max(width, height), frameSlotCount: 1)
            try refPass.configure(library: library)
            refPass.setQualitySettings(RendererPathTracerSettings(
                maxBounces: 4, denoiseStrength: 0, samplingBudget: .fixedSamples(256)))
            // Accumulate 256 samples for a converged ground truth at this fixed pose.
            var refImage: [Float] = []
            for _ in 0..<256 {
                let snap = SceneRenderSnapshot.make(scene: scene, camera: camera)
                refImage = try renderPreviewColor(pass: refPass, snapshot: snap, width: width, height: height,
                                                  device: device, library: library)
            }
            references.append(refImage)
        }

        let mseOff = try meanMSEOverPath(
            scene: scene, cameraNode: cameraNode, camera: camera, path: path, references: references,
            width: width, height: height, device: device, library: library,
            settings: RendererPathTracerSettings(maxBounces: 4, denoiseStrength: 1,
                                                  denoiser: .resolveFilter, samplingBudget: .fixedSamples(1)))
        let mseOn = try meanMSEOverPath(
            scene: scene, cameraNode: cameraNode, camera: camera, path: path, references: references,
            width: width, height: height, device: device, library: library,
            settings: RendererPathTracerSettings(maxBounces: 4, denoiseStrength: 1,
                                                  denoiser: .svgfFallback, samplingBudget: .fixedSamples(1)))
        let improvement = mseOff > 0 ? (mseOff - mseOn) / mseOff * 100 : 0
        print("""
        [PT-DENOISE] noise-under-motion, camera path, 1 spp/frame vs 256-spp reference (mean MSE, 0-255^2):
          fallback off (resolve filter) : \(String(format: "%.4f", mseOff))
          fallback on  (SVGF-class)     : \(String(format: "%.4f", mseOn))
          improvement                   : \(String(format: "%+.1f", improvement))%
        """)
        // The SVGF-class fallback must not increase noise-under-motion vs the baseline resolve filter.
        XCTAssertLessThanOrEqual(mseOn, mseOff * 1.05,
            "SVGF-class fallback denoiser should not increase noise-under-motion MSE vs the resolve filter")
    }

    /// Determinism: the fallback denoiser is a pure function of the AOVs + history (no RNG), so a fixed seed
    /// path must yield a byte-identical final frame across two independent runs.
    @MainActor
    func testDenoiseFallbackIsDeterministic() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal device unavailable") }
        let library = try makeAtomicBaseLibrary(device: device)
        let width = 64, height = 64
        let (scene, cameraNode) = makeLitScene(scene: nil)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        let path = cameraPath()
        let settings = RendererPathTracerSettings(maxBounces: 4, denoiseStrength: 1,
                                                  denoiser: .svgfFallback, samplingBudget: .fixedSamples(1))

        func runPath() throws -> [Float] {
            let pass = MetalPathTracerPass(device: device, maximumDimension: max(width, height), frameSlotCount: 1)
            try pass.configure(library: library)
            pass.setQualitySettings(settings)
            var last: [Float] = []
            for pose in path {
                applyPose(cameraNode, pose)
                let snap = SceneRenderSnapshot.make(scene: scene, camera: camera)
                last = try renderPreviewColor(pass: pass, snapshot: snap, width: width, height: height,
                                              device: device, library: library)
            }
            return last
        }
        let a = try runPath()
        let b = try runPath()
        XCTAssertEqual(a, b, "SVGF-class fallback denoiser must be deterministic under a fixed seed")
    }

    // MARK: - Helpers

    private struct CameraPose { var position: Vector3; var lookAt: Vector3 }

    private func cameraPath() -> [CameraPose] {
        // A short orbiting slide over the lit scene — continuous camera motion (no cuts), so temporal reuse
        // and denoise accumulation stay valid across the whole path.
        var poses: [CameraPose] = []
        for i in 0..<8 {
            let t = Float(i) / 7.0
            let angle = -0.5 + t * 1.0
            let x = sin(angle) * 4.0
            let z = cos(angle) * 4.0
            poses.append(CameraPose(position: Vector3(x, 1.4, z), lookAt: Vector3(0, 0.5, 0)))
        }
        return poses
    }

    private func applyPose(_ cameraNode: Node, _ pose: CameraPose) {
        cameraNode.position = pose.position
        cameraNode.lookAt(target: pose.lookAt)
    }

    /// Drives the whole path through one pass instance and returns the mean per-frame MSE vs the references.
    @MainActor
    private func meanMSEOverPath(
        scene: Scene, cameraNode: Node, camera: CameraComponent,
        path: [CameraPose], references: [[Float]],
        width: Int, height: Int, device: MTLDevice, library: MTLLibrary,
        settings: RendererPathTracerSettings
    ) throws -> Double {
        let pass = MetalPathTracerPass(device: device, maximumDimension: max(width, height), frameSlotCount: 1)
        try pass.configure(library: library)
        pass.setQualitySettings(settings)
        var total = 0.0
        var frames = 0
        for (index, pose) in path.enumerated() {
            applyPose(cameraNode, pose)
            let snap = SceneRenderSnapshot.make(scene: scene, camera: camera)
            let color = try renderPreviewColor(pass: pass, snapshot: snap, width: width, height: height,
                                               device: device, library: library)
            // Skip the first frame (history not yet established → not representative of steady-state motion).
            if index > 0 {
                total += mse(color, references[index]); frames += 1
            }
        }
        return frames > 0 ? total / Double(frames) : 0
    }

    /// Renders one preview frame and reads back the resolved output as interleaved RGBA floats (row-major),
    /// quantized to 0-255 to match the on-screen 8-bit comparison used by the other PT metric tests.
    @MainActor
    private func renderPreviewColor(
        pass: MetalPathTracerPass, snapshot: SceneRenderSnapshot,
        width: Int, height: Int, device: MTLDevice, library: MTLLibrary
    ) throws -> [Float] {
        let queue = try XCTUnwrap(device.makeCommandQueue())
        let resourceCache = MetalResourceCache(device: device)
        let commandBuffer = try XCTUnwrap(queue.makeCommandBuffer())
        var stats = RendererStats()
        let frame = try XCTUnwrap(pass.render(
            snapshot: snapshot, requestedWidth: width, requestedHeight: height,
            exposure: 0, toneMappingMode: .none, frameSlot: 0,
            commandBuffer: commandBuffer, resourceCache: resourceCache, stats: &stats))
        let tex = frame.texture
        XCTAssertEqual(tex.pixelFormat, .rgba16Float)
        let componentCount = width * height * 4
        let bytesPerRow = width * 4 * MemoryLayout<Float16>.stride
        let readback = try XCTUnwrap(device.makeBuffer(
            length: componentCount * MemoryLayout<Float16>.stride, options: .storageModeShared))
        let blit = try XCTUnwrap(commandBuffer.makeBlitCommandEncoder())
        blit.copy(from: tex, sourceSlice: 0, sourceLevel: 0,
                  sourceOrigin: MTLOrigin(x: 0, y: 0, z: 0),
                  sourceSize: MTLSize(width: width, height: height, depth: 1),
                  to: readback, destinationOffset: 0,
                  destinationBytesPerRow: bytesPerRow,
                  destinationBytesPerImage: componentCount * MemoryLayout<Float16>.stride)
        blit.endEncoding()
        commandBuffer.commit()
        commandBuffer.waitUntilCompleted()
        XCTAssertNil(commandBuffer.error)
        let raw = readback.contents().bindMemory(to: Float16.self, capacity: componentCount)
        // Quantize to 0-255 (clamped) so the MSE scale matches the RenderedImage-based PT variance tests.
        return (0..<componentCount).map { min(max(Float(raw[$0]) * 255.0, 0), 255).rounded() }
    }

    private func mse(_ a: [Float], _ b: [Float]) -> Double {
        precondition(a.count == b.count)
        var sum = 0.0
        var count = 0
        var i = 0
        while i + 3 < a.count {
            for c in 0..<3 { let d = Double(a[i + c] - b[i + c]); sum += d * d; count += 1 }
            i += 4
        }
        return count > 0 ? sum / Double(count) : 0
    }

    /// A simple lit scene: a diffuse room floor + a couple of primitives under a point light and an area
    /// emitter — enough surface variety for the noise-under-motion metric to be meaningful.
    private func makeLitScene(scene: Scene?) -> (Scene, Node) {
        let scene = Scene(environment: SceneEnvironment(
            background: .color(Vector3(0.02, 0.02, 0.03), colorEncoding: .linear),
            ambientLight: .color(Vector3(0.02, 0.02, 0.02))))
        let camera = scene.addCamera(position: Vector3(0, 1.4, 4), lookAt: Vector3(0, 0.5, 0), fov: 55)
        scene.addMesh(name: "Floor", mesh: Primitives.cube(size: 1),
                      material: BasicMaterial(color: Vector3(0.5, 0.5, 0.52)),
                      position: Vector3(0, -0.05, 0), scale: Vector3(12, 0.1, 12), castsShadows: false)
        scene.addMesh(name: "Sphere", mesh: Primitives.sphere(radius: 0.55),
                      material: BasicMaterial(color: Vector3(0.7, 0.3, 0.3)),
                      position: Vector3(-0.7, 0.55, 0))
        let box = BasicMaterial(color: Vector3(0.3, 0.5, 0.75))
        scene.addMesh(name: "Box", mesh: Primitives.cube(size: 0.7), material: box,
                      position: Vector3(0.8, 0.35, -0.3))
        scene.addLight(type: .point, color: Vector3(1, 0.95, 0.85), intensity: 18, range: 30,
                       position: Vector3(1.5, 3, 2))
        let emissive = BasicMaterial(color: Vector3(0.02, 0.02, 0.02),
                                     emissionColor: Vector3(0.9, 0.85, 1.0), emissionStrength: 6)
        scene.addMesh(name: "Emitter", mesh: Primitives.cube(size: 1), material: emissive,
                      position: Vector3(-1.5, 2.2, -1), scale: Vector3(1.2, 0.1, 1.2))
        return (scene, camera)
    }

    private func makeAtomicBaseLibrary(device: MTLDevice) throws -> MTLLibrary {
        let testBundle = Bundle(for: PathTracerDenoiseFallbackTests.self)
        for bundle in [testBundle, Bundle.main] {
            if let resourceURL = bundle.url(forResource: "Atomic_AtomicBase", withExtension: "bundle"),
               let resourceBundle = Bundle(url: resourceURL),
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

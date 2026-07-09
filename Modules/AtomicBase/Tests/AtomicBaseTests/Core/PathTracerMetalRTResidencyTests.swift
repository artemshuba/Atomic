import XCTest
import CoreGraphics
@testable import AtomicBase

/// Regression guard for the MetalRT bottom-level-acceleration-structure (BLAS) residency bug.
///
/// The hardware (`.automatic`) path bound only the *top-level* structure via `setAccelerationStructure`
/// and never marked the primitive (bottom-level) structures resident with `useResource`. Metal does not
/// make BLAS resident from the instance-AS binding alone, so under memory pressure — the large
/// accumulation/AOV textures at a real (high) render resolution — the driver evicted them. The intersector
/// then read freed memory, primary rays missed all geometry, and the progressively accumulated image
/// **collapsed toward the background over successive samples**. The software `.compute` BVH path, which
/// touches no acceleration structure, stayed correct, which is why the bug only showed on hardware and
/// only at high resolution.
///
/// Invariant restored by the fix: a static, well-lit scene must not *darken* as the path tracer
/// accumulates — the converged mean stays at or above the early-sample mean (indirect light only adds).
/// A collapse drops the whole frame to the near-black background.
///
/// Best-effort: reproducing the eviction needs enough memory pressure, so the resolution is deliberately
/// high. On a GPU with ample headroom the pre-fix bug may not surface, but the invariant is always valid.
@MainActor
final class PathTracerMetalRTResidencyTests: XCTestCase {
    // High enough to create the texture memory pressure that surfaced the eviction on Apple GPUs
    // (the real render that exposed the bug was 1080p).
    private let size = CGSize(width: 1920, height: 1080)

    private func makeRenderer(samples: Int, backend: RayTracingBackend) throws -> MetalRenderer {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Metal unavailable") }
        let renderer = try MetalRenderer()
        renderer.renderMode = .pathTracer
        renderer.pathTracerBackend = backend
        renderer.pathTracerSettings = RendererPathTracerSettings(
            maxBounces: 4,
            denoiseStrength: 0,           // measure the raw accumulation, not the resolve filter
            upscalerMode: .native,
            samplingBudget: .fixedSamples(samples),
            lightSampling: .nee
        )
        return renderer
    }

    /// A dark room lit by an area + spot + fill light, filled with many instances of ONE shared mesh —
    /// mirroring the scene that surfaced the bug (a single slab instanced ~130×, so one shared BLAS the
    /// whole image depends on). If that BLAS is evicted, the entire frame collapses to the background.
    private func makeScene() -> (Scene, Node) {
        let scene = Scene(environment: SceneEnvironment(
            background: .color(Vector3(0.005, 0.006, 0.008)),
            ambientLight: .color(Vector3(0.002, 0.002, 0.003))
        ))
        let camera = scene.addCamera(position: Vector3(0, 4, 15), lookAt: Vector3(0, 2, 0), fov: 60)
        let concrete = BasicMaterial(color: Vector3(0.8, 0.8, 0.8))
        // One shared unit cube instanced many times (shared mesh id → one shared BLAS, like the real scene).
        let slab = Primitives.cube(size: 1)
        scene.addMesh(name: "Floor", mesh: slab, material: concrete,
                      position: Vector3(0, -0.1, 0), scale: Vector3(40, 0.2, 40), castsShadows: true)
        var placed = 0
        for row in 0..<12 {
            for col in 0..<12 {
                let x = Float(col - 6) * 2.2
                let z = Float(row - 6) * 2.2
                scene.addMesh(name: "Column\(placed)", mesh: slab, material: concrete,
                              position: Vector3(x, 2.5, z),
                              scale: Vector3(0.5, 5.0, 0.5), castsShadows: true)
                placed += 1
            }
        }
        scene.addLight(name: "Key", type: .area, color: Vector3(1, 0.95, 0.85), intensity: 16, range: 60,
                       sourceRadius: 1.0, castsShadows: true, areaWidth: 10, areaHeight: 2,
                       position: Vector3(0, 12, 0), rotation: Vector3(-1.5708, 0, 0))
        scene.addLight(name: "Spot", type: .spot, color: Vector3(1, 0.97, 0.9), intensity: 60, range: 50,
                       sourceRadius: 0.3, castsShadows: true, innerConeAngle: 0.3, outerConeAngle: 0.6,
                       position: Vector3(0, 13, -2), rotation: Vector3(-1.5708, 0, 0))
        scene.addLight(name: "Fill", type: .point, color: Vector3(0.85, 0.9, 1), intensity: 8, range: 30,
                       sourceRadius: 2.0, castsShadows: false, position: Vector3(-3, 3, 8))
        return (scene, camera)
    }

    private func meanLuma(_ image: RenderedImage) -> Double {
        var total = 0.0
        let n = image.width * image.height
        for i in 0..<n {
            let base = i * 4
            total += 0.299 * Double(image.rgba8Pixels[base])
                + 0.587 * Double(image.rgba8Pixels[base + 1])
                + 0.114 * Double(image.rgba8Pixels[base + 2])
        }
        return total / Double(n)
    }

    /// Drives the progressive still path (one GPU command buffer per sample — the path that surfaced the
    /// eviction, unlike the single-submission `renderImage`) and returns the displayed mean luma at each
    /// requested sample count.
    private func renderStill(backend: RayTracingBackend, snapshots: [Int]) async throws -> [Int: Double] {
        let renderer = try makeRenderer(samples: 4096, backend: backend)
        let (scene, camera) = makeScene()
        guard let still = await renderer.beginPathTracerStillRender(
            scene: scene, camera: camera, size: size,
            options: RenderImageOptions(includesPostProcessing: false)) else {
            throw XCTSkip("no progressive still on this backend")
        }
        var out: [Int: Double] = [:]
        var count = 0
        for target in snapshots.sorted() {
            while count < target {
                _ = await still.accumulateSample()
                count += 1
            }
            let snapshot = await still.makeImage()
            out[target] = meanLuma(try XCTUnwrap(snapshot))
        }
        return out
    }

    /// The hardware path must not lose energy as it accumulates. Pre-fix this scene rendered bright early
    /// then collapsed toward the near-black background; the fix keeps it stable/rising as indirect light
    /// only adds.
    func testHardwarePathDoesNotDarkenWhileAccumulating() async throws {
        let means = try await renderStill(backend: .automatic, snapshots: [16, 128])
        let early = try XCTUnwrap(means[16]), converged = try XCTUnwrap(means[128])
        XCTAssertGreaterThan(early, 30, "the reference scene should be clearly lit at 16 spp")
        XCTAssertGreaterThan(
            converged, early * 0.75,
            "hardware MetalRT collapsed while accumulating (BLAS residency regression): "
            + "16 spp mean \(early), 128 spp mean \(converged)")
    }

    /// The hardware and software backends must converge to the same image; a residency regression makes the
    /// hardware render drop to the near-black background while compute stays correct.
    func testHardwareAndComputeBackendsAgree() async throws {
        let computeMeans = try await renderStill(backend: .compute, snapshots: [128])
        let compute = try XCTUnwrap(computeMeans[128])
        let hardwareMeans = try await renderStill(backend: .automatic, snapshots: [128])
        let hardware = try XCTUnwrap(hardwareMeans[128])
        XCTAssertGreaterThan(compute, 30, "the reference scene should be clearly lit")
        XCTAssertEqual(
            hardware, compute, accuracy: max(8, compute * 0.2),
            "hardware MetalRT must converge to the same image as the compute BVH backend "
            + "(compute \(compute), hardware \(hardware))")
    }
}

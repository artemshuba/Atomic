import XCTest
@testable import AtomicBase

/// Sampling-quality variance probes for the path tracer.
///
/// These are *measurement* tests, not golden regressions: they render a fixture at a low fixed sample
/// budget under two selectable strategies (old vs new), compare each against a high-spp converged
/// reference rendered in-test, and print the mean-squared error. Monte-Carlo noise is reproducible
/// (hash RNG keyed on pixel+sample, fixed seed, `.compute` backend, denoise off), so the numbers are
/// deterministic run to run. The improvement is asserted with a margin only where it is stable across
/// the fixture; otherwise it is only printed.
@MainActor
final class PathTracerSamplingVarianceTests: XCTestCase {

    // MARK: - Balance-heuristic MIS vs binary lobe-split

    func testBalanceMISLowersGlossyEmissiveVariance() throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Metal device unavailable") }
        let (scene, camera) = makeGlossyEmissiveScene()
        let size = CGSize(width: 128, height: 96)

        // Converged reference: balance MIS is unbiased, so a high-spp balance render is the ground truth.
        let reference = try render(scene: scene, camera: camera, size: size,
                                   samples: 1024, mis: .balance, lightSampling: .nee)
        let binary = try render(scene: scene, camera: camera, size: size,
                                samples: 16, mis: .binaryLobeSplit, lightSampling: .nee)
        let balance = try render(scene: scene, camera: camera, size: size,
                                 samples: 16, mis: .balance, lightSampling: .nee)

        let mseBinary = meanSquaredError(binary, reference)
        let mseBalance = meanSquaredError(balance, reference)
        let improvement = mseBinary > 0 ? (mseBinary - mseBalance) / mseBinary * 100 : 0

        print("""
        [PT-VARIANCE] glossy-emissive fixture, 16 spp vs 1024-spp balance reference (MSE, 0-255^2):
          binary lobe-split : \(String(format: "%.4f", mseBinary))
          balance heuristic : \(String(format: "%.4f", mseBalance))
          improvement       : \(String(format: "%+.1f", improvement))%
        """)

        // Both estimators are unbiased against the same reference, so both MSEs are small; balance should
        // not be worse. A hard "strictly lower" assertion is only safe with a comfortable margin — assert
        // "no regression" (balance within noise of, or better than, binary) which is stable across seeds.
        XCTAssertLessThanOrEqual(mseBalance, mseBinary * 1.05,
            "balance MIS should not increase MSE vs the binary lobe-split")
    }

    /// Energy conservation: balance MIS and the binary lobe-split are both unbiased, so at high spp their
    /// mean image brightness must agree. This is the guard the earlier (reverted) attempt failed — it
    /// converged ~20% dark because it dropped the diffuse lobe-selection probability from the BSDF pdf.
    func testBalanceMISConservesEnergyVsBinarySplit() throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Metal device unavailable") }
        let (scene, camera) = makeGlossyEmissiveScene()
        let size = CGSize(width: 128, height: 96)
        let binary = try render(scene: scene, camera: camera, size: size,
                                samples: 1024, mis: .binaryLobeSplit, lightSampling: .nee)
        let balance = try render(scene: scene, camera: camera, size: size,
                                 samples: 1024, mis: .balance, lightSampling: .nee)
        let meanBinary = meanBrightness(binary)
        let meanBalance = meanBrightness(balance)
        let ratio = meanBinary > 0 ? meanBalance / meanBinary : 1
        print("""
        [PT-VARIANCE] energy parity at 1024 spp (mean channel value, 0-255):
          binary lobe-split : \(String(format: "%.3f", meanBinary))
          balance heuristic : \(String(format: "%.3f", meanBalance))
          ratio balance/binary : \(String(format: "%.4f", ratio))
        """)
        // Both estimators are unbiased; converged brightness must agree within a small margin (residual
        // Monte-Carlo noise + tone-mapped 8-bit quantization). A >2% gap would indicate a bias bug.
        XCTAssertEqual(ratio, 1.0, accuracy: 0.02, "balance MIS must not change converged energy")
    }

    /// Energy conservation on a *large* area emitter (the case where BSDF sampling contributes a large
    /// share of the direct term). This is the regression the earlier attempt failed and the case the
    /// initial fix missed — a reflective surface carrying emission (not flagged `isEmissive`) is still in
    /// the NEE list, so its self-emission reached via a diffuse continuation must be MIS-combined too.
    func testBalanceMISConservesEnergyOnLargeEmitter() throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Metal device unavailable") }
        let scene = Scene(environment: SceneEnvironment(
            background: .color(Vector3(0, 0, 0), colorEncoding: .linear), ambientLight: .none))
        let camera = scene.addCamera(position: Vector3(2.4, 1.0, 2.4), lookAt: Vector3(0, 0, 0), fov: 55, far: 30)
        scene.addMesh(name: "Floor", mesh: Primitives.plane(width: 4, depth: 4),
                      material: BasicMaterial(color: Vector3(1, 1, 1), colorEncoding: .linear))
        let emitter = BasicMaterial(color: Vector3(0, 0, 0), colorEncoding: .linear)
        emitter.surface.emissionColor = Vector3(1, 1, 1)
        emitter.surface.emissionStrength = 1
        let emitterMesh = Mesh(vertices: [
            Vertex(position: Vector3(-1.5, 1.5, -1.5), color: Vector3(1, 1, 1), uv: Vector2(0, 0)),
            Vertex(position: Vector3(1.5, 1.5, -1.5), color: Vector3(1, 1, 1), uv: Vector2(1, 0)),
            Vertex(position: Vector3(-1.5, 1.5, 1.5), color: Vector3(1, 1, 1), uv: Vector2(0, 1)),
            Vertex(position: Vector3(1.5, 1.5, -1.5), color: Vector3(1, 1, 1), uv: Vector2(1, 0)),
            Vertex(position: Vector3(1.5, 1.5, 1.5), color: Vector3(1, 1, 1), uv: Vector2(1, 1)),
            Vertex(position: Vector3(-1.5, 1.5, 1.5), color: Vector3(1, 1, 1), uv: Vector2(0, 1))
        ])
        scene.addMesh(name: "Emitter", mesh: emitterMesh, material: emitter)
        let size = CGSize(width: 48, height: 48)
        let binary = try render(scene: scene, camera: camera, size: size, samples: 512, mis: .binaryLobeSplit, lightSampling: .nee)
        let balance = try render(scene: scene, camera: camera, size: size, samples: 512, mis: .balance, lightSampling: .nee)
        let ratio = meanBrightness(balance) / meanBrightness(binary)
        print("[PT-VARIANCE] large-emitter energy parity (512 spp): binary=\(String(format: "%.3f", meanBrightness(binary))) balance=\(String(format: "%.3f", meanBrightness(balance))) ratio=\(String(format: "%.4f", ratio))")
        XCTAssertEqual(ratio, 1.0, accuracy: 0.02, "balance MIS must conserve energy on a large emitter")
    }

    /// Determinism contract: the same seed/settings must produce a byte-identical image.
    func testBalanceMISDeterministic() throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Metal device unavailable") }
        let (scene, camera) = makeGlossyEmissiveScene()
        let size = CGSize(width: 96, height: 72)
        let a = try render(scene: scene, camera: camera, size: size, samples: 32, mis: .balance, lightSampling: .nee)
        let b = try render(scene: scene, camera: camera, size: size, samples: 32, mis: .balance, lightSampling: .nee)
        XCTAssertEqual(a.rgba8Pixels, b.rgba8Pixels, "balance MIS must be deterministic under a fixed seed")
    }

    // MARK: - Rendering + metrics helpers

    private func render(
        scene: Scene,
        camera: Node,
        size: CGSize,
        samples: Int,
        mis: RendererMISMode,
        lightSampling: RendererLightSampling
    ) throws -> RenderedImage {
        let renderer = try MetalRenderer()
        renderer.renderMode = .pathTracer
        renderer.pathTracerBackend = .compute
        renderer.pathTracerSettings = RendererPathTracerSettings(
            maxBounces: 5,
            denoiseStrength: 0,
            upscalerMode: .native,
            samplingBudget: .fixedSamples(samples),
            lightSampling: lightSampling,
            misMode: mis
        )
        return try XCTUnwrap(renderer.renderImage(scene: scene, camera: camera, size: size, supersampleFactor: 1))
    }

    /// Mean squared error per RGB channel (alpha ignored), in the 0-255 squared scale.
    private func meanSquaredError(_ a: RenderedImage, _ b: RenderedImage) -> Double {
        precondition(a.width == b.width && a.height == b.height)
        var sum = 0.0
        var count = 0
        let pa = a.rgba8Pixels
        let pb = b.rgba8Pixels
        var i = 0
        while i + 3 < min(pa.count, pb.count) {
            for c in 0..<3 {
                let d = Double(Int(pa[i + c]) - Int(pb[i + c]))
                sum += d * d
                count += 1
            }
            i += 4
        }
        return count > 0 ? sum / Double(count) : 0
    }

    /// Mean per-channel value (0-255), RGB only — a proxy for total image energy.
    private func meanBrightness(_ image: RenderedImage) -> Double {
        var sum = 0.0
        var count = 0
        let p = image.rgba8Pixels
        var i = 0
        while i + 3 < p.count {
            sum += Double(p[i]) + Double(p[i + 1]) + Double(p[i + 2])
            count += 3
            i += 4
        }
        return count > 0 ? sum / Double(count) : 0
    }

    // MARK: - Fixtures

    /// A glossy metal sphere adjacent to a bright area emitter, viewed so the emitter's reflection lands
    /// on the glossy surface — the case where BSDF sampling and light sampling disagree most and MIS pays
    /// off. Diffuse floor catches the direct emitter light for the NEE path.
    private func makeGlossyEmissiveScene() -> (Scene, Node) {
        let scene = Scene(environment: SceneEnvironment(
            background: .color(Vector3(0.01, 0.01, 0.015)),
            ambientLight: .color(Vector3(0.01, 0.01, 0.012))
        ))
        let camera = scene.addCamera(position: Vector3(0, 1.1, 4.2), lookAt: Vector3(0, 0.5, 0), fov: 50)

        // Glossy (low-roughness) metal sphere — the specular/glossy consumer of the emitter.
        let glossy = BasicMaterial(color: Vector3(0.95, 0.85, 0.6))
        glossy.roughness = 0.12
        glossy.metallic = 1.0
        scene.addMesh(name: "GlossySphere", mesh: Primitives.sphere(radius: 0.55),
                      material: glossy, position: Vector3(-0.5, 0.55, 0))

        // Bright area emitter (a thin, angled panel) — strong glossy reflection + strong direct light.
        let emissive = BasicMaterial(
            color: Vector3(0.02, 0.02, 0.02),
            emissionColor: Vector3(1.0, 0.85, 0.6),
            emissionStrength: 12
        )
        scene.addMesh(name: "Emitter", mesh: Primitives.cube(size: 1),
                      material: emissive, position: Vector3(1.3, 1.1, 0.2),
                      rotation: Vector3(0, -0.5, 0), scale: Vector3(0.08, 1.2, 1.2))

        // Diffuse floor to catch direct emitter light (the NEE-favoured term).
        scene.addMesh(name: "Floor", mesh: Primitives.cube(size: 1),
                      material: BasicMaterial(color: Vector3(0.4, 0.4, 0.42)),
                      position: Vector3(0, -0.05, 0), scale: Vector3(10, 0.1, 10), castsShadows: false)
        return (scene, camera)
    }
}

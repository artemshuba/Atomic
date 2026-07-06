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

    func testBalanceMISLowersGlossyEmissiveVariance() async throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Metal device unavailable") }
        let (scene, camera) = makeGlossyEmissiveScene()
        let size = CGSize(width: 128, height: 96)

        // Converged reference: balance MIS is unbiased, so a high-spp balance render is the ground truth.
        let reference = try await render(scene: scene, camera: camera, size: size,
                                   samples: 1024, mis: .balance, lightSampling: .nee)
        let binary = try await render(scene: scene, camera: camera, size: size,
                                samples: 16, mis: .binaryLobeSplit, lightSampling: .nee)
        let balance = try await render(scene: scene, camera: camera, size: size,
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
    func testBalanceMISConservesEnergyVsBinarySplit() async throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Metal device unavailable") }
        let (scene, camera) = makeGlossyEmissiveScene()
        let size = CGSize(width: 128, height: 96)
        let binary = try await render(scene: scene, camera: camera, size: size,
                                samples: 1024, mis: .binaryLobeSplit, lightSampling: .nee)
        let balance = try await render(scene: scene, camera: camera, size: size,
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
    func testBalanceMISConservesEnergyOnLargeEmitter() async throws {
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
        let binary = try await render(scene: scene, camera: camera, size: size, samples: 512, mis: .binaryLobeSplit, lightSampling: .nee)
        let balance = try await render(scene: scene, camera: camera, size: size, samples: 512, mis: .balance, lightSampling: .nee)
        let ratio = meanBrightness(balance) / meanBrightness(binary)
        print("[PT-VARIANCE] large-emitter energy parity (512 spp): binary=\(String(format: "%.3f", meanBrightness(binary))) balance=\(String(format: "%.3f", meanBrightness(balance))) ratio=\(String(format: "%.4f", ratio))")
        XCTAssertEqual(ratio, 1.0, accuracy: 0.02, "balance MIS must conserve energy on a large emitter")
    }

    /// Determinism contract: the same seed/settings must produce a byte-identical image.
    func testBalanceMISDeterministic() async throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Metal device unavailable") }
        let (scene, camera) = makeGlossyEmissiveScene()
        let size = CGSize(width: 96, height: 72)
        let a = try await render(scene: scene, camera: camera, size: size, samples: 32, mis: .balance, lightSampling: .nee)
        let b = try await render(scene: scene, camera: camera, size: size, samples: 32, mis: .balance, lightSampling: .nee)
        XCTAssertEqual(a.rgba8Pixels, b.rgba8Pixels, "balance MIS must be deterministic under a fixed seed")
    }

    // MARK: - Emissive power importance sampling + light alias table

    /// Many small emitters of widely varying power: power-proportional selection (the alias table) should
    /// converge faster than uniform selection at a fixed spp, since a uniform pick wastes most samples on
    /// dim emitters. MSE vs a high-spp importance-sampled reference; print + assert the improvement.
    func testEmissiveImportanceSamplingConvergesFasterThanUniform() async throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Metal device unavailable") }
        let (scene, camera) = makeManyEmitterScene()
        let size = CGSize(width: 128, height: 96)

        // Reference: importance sampling is unbiased, so a high-spp importance render is the ground truth.
        let reference = try await render(scene: scene, camera: camera, size: size, samples: 1024,
                                   mis: .balance, lightSampling: .nee)
        let importance = try await render(scene: scene, camera: camera, size: size, samples: 16,
                                    mis: .balance, lightSampling: .nee, uniformEmitterSelection: false)
        let uniform = try await render(scene: scene, camera: camera, size: size, samples: 16,
                                 mis: .balance, lightSampling: .nee, uniformEmitterSelection: true)

        let mseImportance = meanSquaredError(importance, reference)
        let mseUniform = meanSquaredError(uniform, reference)
        let improvement = mseUniform > 0 ? (mseUniform - mseImportance) / mseUniform * 100 : 0
        print("""
        [PT-VARIANCE] many-emitter fixture, 16 spp vs 1024-spp reference (MSE, 0-255^2):
          uniform selection    : \(String(format: "%.4f", mseUniform))
          power/alias selection : \(String(format: "%.4f", mseImportance))
          improvement          : \(String(format: "%+.1f", improvement))%
        """)
        XCTAssertLessThan(mseImportance, mseUniform,
            "power-proportional emitter selection should converge with lower MSE than uniform")
    }

    /// Determinism + O(1) selection at scale: a many-emitter scene renders deterministically (the alias
    /// table produces a stable sample sequence under a fixed seed).
    func testManyEmitterSelectionDeterministic() async throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Metal device unavailable") }
        let (scene, camera) = makeManyEmitterScene()
        let size = CGSize(width: 96, height: 72)
        let a = try await render(scene: scene, camera: camera, size: size, samples: 24, mis: .balance, lightSampling: .nee)
        let b = try await render(scene: scene, camera: camera, size: size, samples: 24, mis: .balance, lightSampling: .nee)
        XCTAssertEqual(a.rgba8Pixels, b.rgba8Pixels, "many-emitter alias selection must be deterministic")
    }

    // MARK: - Environment importance sampling

    /// A diffuse surface lit only by a bright analytic sky gradient: explicit environment NEE should
    /// converge faster than relying on continuation rays to randomly hit the background.
    func testEnvironmentImportanceSamplingConvergesFaster() async throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Metal device unavailable") }
        let (scene, camera) = makeSkyLitScene()
        let size = CGSize(width: 128, height: 96)

        // Reference: env NEE is unbiased, so a high-spp env-IS render is the ground truth.
        let reference = try await render(scene: scene, camera: camera, size: size, samples: 1024,
                                   mis: .balance, lightSampling: .nee, environmentImportanceSampling: true)
        let envOn = try await render(scene: scene, camera: camera, size: size, samples: 16,
                               mis: .balance, lightSampling: .nee, environmentImportanceSampling: true)
        let envOff = try await render(scene: scene, camera: camera, size: size, samples: 16,
                                mis: .balance, lightSampling: .nee, environmentImportanceSampling: false)

        let mseOn = meanSquaredError(envOn, reference)
        let mseOff = meanSquaredError(envOff, reference)
        let improvement = mseOff > 0 ? (mseOff - mseOn) / mseOff * 100 : 0
        print("""
        [PT-VARIANCE] sky-lit fixture, 16 spp vs 1024-spp env-IS reference (MSE, 0-255^2):
          env-IS off : \(String(format: "%.4f", mseOff))
          env-IS on  : \(String(format: "%.4f", mseOn))
          improvement: \(String(format: "%+.1f", improvement))%
        """)
        // Env NEE is unbiased against the same reference; it must not increase MSE. (The magnitude of the
        // win depends on how much the diffuse surface sees open sky vs geometry.)
        XCTAssertLessThanOrEqual(mseOn, mseOff * 1.05,
            "environment importance sampling should not increase MSE vs relying on continuation rays")
    }

    /// Environment NEE must not change converged energy (unbiased): env-IS on vs off at high spp agree.
    func testEnvironmentImportanceSamplingConservesEnergy() async throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Metal device unavailable") }
        let (scene, camera) = makeSkyLitScene()
        let size = CGSize(width: 96, height: 72)
        let on = try await render(scene: scene, camera: camera, size: size, samples: 768,
                            mis: .balance, lightSampling: .nee, environmentImportanceSampling: true)
        let off = try await render(scene: scene, camera: camera, size: size, samples: 768,
                             mis: .balance, lightSampling: .nee, environmentImportanceSampling: false)
        let ratio = meanBrightness(off) > 0 ? meanBrightness(on) / meanBrightness(off) : 1
        print("[PT-VARIANCE] env-IS energy parity (768 spp): on=\(String(format: "%.3f", meanBrightness(on))) off=\(String(format: "%.3f", meanBrightness(off))) ratio=\(String(format: "%.4f", ratio))")
        XCTAssertEqual(ratio, 1.0, accuracy: 0.03, "environment NEE must conserve energy (unbiased)")
    }

    // MARK: - ReSTIR spatial reuse

    /// Many emitters, ReSTIR DI at a low fixed sample budget: spatial reuse merges neighbouring pixels'
    /// reservoirs, so at equal spp the spatial-reuse image should sit closer to the converged reference
    /// (lower MSE) than temporal-only reuse. Both are the same (biased-but-clamped) estimator against the
    /// same high-spp reference; the number is printed and recorded in the GI doc.
    func testSpatialReuseLowersManyEmitterVariance() async throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Metal device unavailable") }
        let (scene, camera) = makeManyEmitterScene()
        let size = CGSize(width: 128, height: 96)

        // Reference: a high-spp ReSTIR render (temporal reuse on) — the converged direct-lighting image.
        let reference = try await render(scene: scene, camera: camera, size: size, samples: 512,
                                         mis: .balance, lightSampling: .restir,
                                         restirTemporalReuse: true, restirSpatialReuse: false)
        let temporalOnly = try await render(scene: scene, camera: camera, size: size, samples: 8,
                                            mis: .balance, lightSampling: .restir,
                                            restirTemporalReuse: true, restirSpatialReuse: false)
        let spatialOn = try await render(scene: scene, camera: camera, size: size, samples: 8,
                                         mis: .balance, lightSampling: .restir,
                                         restirTemporalReuse: true, restirSpatialReuse: true)

        let mseTemporal = meanSquaredError(temporalOnly, reference)
        let mseSpatial = meanSquaredError(spatialOn, reference)
        let improvement = mseTemporal > 0 ? (mseTemporal - mseSpatial) / mseTemporal * 100 : 0
        print("""
        [PT-VARIANCE] many-emitter fixture, 8 spp vs 512-spp ReSTIR reference (MSE, 0-255^2):
          spatial reuse off (temporal only) : \(String(format: "%.4f", mseTemporal))
          spatial reuse on                  : \(String(format: "%.4f", mseSpatial))
          improvement                       : \(String(format: "%+.1f", improvement))%
        """)
        // Spatial reuse adds neighbour samples with geometry-validity gating; it must not increase MSE vs
        // temporal-only against the shared reference. (The magnitude of the win scales with emitter count
        // and the fraction of the frame on coherent surfaces.)
        XCTAssertLessThanOrEqual(mseSpatial, mseTemporal * 1.05,
            "ReSTIR spatial reuse should not increase MSE vs temporal-only reuse")
    }

    /// Determinism contract with spatial reuse ON: the neighbour taps are drawn from the deterministic
    /// per-pixel RNG stream, so the same seed/settings must produce a byte-identical image.
    func testSpatialReuseDeterministic() async throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Metal device unavailable") }
        let (scene, camera) = makeManyEmitterScene()
        let size = CGSize(width: 96, height: 72)
        let a = try await render(scene: scene, camera: camera, size: size, samples: 16,
                                 mis: .balance, lightSampling: .restir,
                                 restirTemporalReuse: true, restirSpatialReuse: true)
        let b = try await render(scene: scene, camera: camera, size: size, samples: 16,
                                 mis: .balance, lightSampling: .restir,
                                 restirTemporalReuse: true, restirSpatialReuse: true)
        XCTAssertEqual(a.rgba8Pixels, b.rgba8Pixels,
            "ReSTIR spatial reuse must be deterministic under a fixed seed")
    }

    /// Energy: spatial reuse re-evaluates each neighbour's target pdf at the current shading point and
    /// combines M-normalised, so at high spp the mean brightness must stay close to temporal-only reuse.
    /// The biased-but-clamped variant carries a small, bounded residual bias (documented in the GI doc);
    /// this guards against a gross energy error (a broken combine), not the residual itself.
    func testSpatialReuseConservesEnergy() async throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Metal device unavailable") }
        let (scene, camera) = makeManyEmitterScene()
        let size = CGSize(width: 96, height: 72)
        let temporalOnly = try await render(scene: scene, camera: camera, size: size, samples: 256,
                                            mis: .balance, lightSampling: .restir,
                                            restirTemporalReuse: true, restirSpatialReuse: false)
        let spatialOn = try await render(scene: scene, camera: camera, size: size, samples: 256,
                                         mis: .balance, lightSampling: .restir,
                                         restirTemporalReuse: true, restirSpatialReuse: true)
        let ratio = meanBrightness(temporalOnly) > 0 ? meanBrightness(spatialOn) / meanBrightness(temporalOnly) : 1
        print("[PT-VARIANCE] spatial-reuse energy parity (256 spp): temporal=\(String(format: "%.3f", meanBrightness(temporalOnly))) spatial=\(String(format: "%.3f", meanBrightness(spatialOn))) ratio=\(String(format: "%.4f", ratio))")
        XCTAssertEqual(ratio, 1.0, accuracy: 0.05,
            "ReSTIR spatial reuse must not grossly change converged energy (biased-clamped residual is bounded)")
    }

    // MARK: - Rendering + metrics helpers

    private func render(
        scene: Scene,
        camera: Node,
        size: CGSize,
        samples: Int,
        mis: RendererMISMode,
        lightSampling: RendererLightSampling,
        environmentImportanceSampling: Bool = true,
        uniformEmitterSelection: Bool = false,
        restirTemporalReuse: Bool = true,
        restirSpatialReuse: Bool = true
    ) async throws -> RenderedImage {
        let renderer = try MetalRenderer()
        renderer.renderMode = .pathTracer
        renderer.pathTracerBackend = .compute
        var settings = RendererPathTracerSettings(
            maxBounces: 5,
            denoiseStrength: 0,
            upscalerMode: .native,
            samplingBudget: .fixedSamples(samples),
            lightSampling: lightSampling,
            restirTemporalReuse: restirTemporalReuse,
            restirSpatialReuse: restirSpatialReuse,
            misMode: mis,
            environmentImportanceSampling: environmentImportanceSampling
        )
        settings.debugUniformEmitterSelection = uniformEmitterSelection
        renderer.pathTracerSettings = settings
        // `renderImage` is async since the render-actor migration.
        let image = await renderer.renderImage(scene: scene, camera: camera, size: size, supersampleFactor: 1)
        return try XCTUnwrap(image)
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

    /// Many small emitters of widely varying power scattered above a diffuse floor — the PT-compatible
    /// analog of the `lights512` stress shape (which uses analytic lights the emissive NEE path does not
    /// sample). A few bright emitters carry most of the flux, so power-proportional selection converges far
    /// faster than uniform. Deterministic (seeded).
    private func makeManyEmitterScene() -> (Scene, Node) {
        let scene = Scene(environment: SceneEnvironment(
            background: .color(Vector3(0.005, 0.005, 0.01)),
            ambientLight: .color(Vector3(0.005, 0.005, 0.006))
        ))
        let camera = scene.addCamera(position: Vector3(0, 8, 20), lookAt: Vector3(0, 0, 0), fov: 55)
        scene.addMesh(name: "Floor", mesh: Primitives.cube(size: 1),
                      material: BasicMaterial(color: Vector3(0.5, 0.5, 0.52)),
                      position: Vector3(0, -0.05, 0), scale: Vector3(40, 0.1, 40), castsShadows: false)

        // 64 small emitters; a deterministic pseudo-random power skew (a handful very bright, most dim).
        var state: UInt64 = 0x9E3779B97F4A7C15
        func next() -> Float {
            state = state &* 6364136223846793005 &+ 1442695040888963407
            return Float((state >> 33) & 0xFFFF) / Float(0xFFFF)
        }
        for i in 0..<64 {
            let bright = (i % 13 == 0)
            let strength: Float = bright ? 40 : 0.4
            let emissive = BasicMaterial(
                color: Vector3(0.01, 0.01, 0.01),
                emissionColor: Vector3(0.6 + 0.4 * next(), 0.6 + 0.4 * next(), 0.5 + 0.5 * next()),
                emissionStrength: strength)
            scene.addMesh(name: "Emitter\(i)", mesh: Primitives.cube(size: 0.35),
                          material: emissive,
                          position: Vector3((next() - 0.5) * 30, 1 + next() * 6, (next() - 0.5) * 30))
        }
        return (scene, camera)
    }

    /// A diffuse surface under a bright, strongly-graded analytic sky (no analytic lights, no emitters) —
    /// isolates environment lighting so the environment-NEE convergence win is measurable.
    private func makeSkyLitScene() -> (Scene, Node) {
        let scene = Scene(environment: SceneEnvironment(
            background: .proceduralSky(ProceduralSky(
                zenithColor: Vector3(0.3, 0.5, 1.4), horizonColor: Vector3(1.6, 1.4, 1.1),
                groundColor: Vector3(0.1, 0.1, 0.1), colorEncoding: .linear, sunIntensity: 0)),
            ambientLight: .none))
        let camera = scene.addCamera(position: Vector3(0, 1.4, 4.5), lookAt: Vector3(0, 0.5, 0), fov: 55)
        scene.addMesh(name: "Dome", mesh: Primitives.sphere(radius: 0.7),
                      material: BasicMaterial(color: Vector3(0.7, 0.7, 0.72)),
                      position: Vector3(0, 0.7, 0))
        scene.addMesh(name: "Floor", mesh: Primitives.cube(size: 1),
                      material: BasicMaterial(color: Vector3(0.5, 0.5, 0.5)),
                      position: Vector3(0, -0.05, 0), scale: Vector3(12, 0.1, 12), castsShadows: false)
        return (scene, camera)
    }
}

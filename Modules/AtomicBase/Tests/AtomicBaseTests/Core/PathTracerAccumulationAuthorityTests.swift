import Metal
import XCTest
@testable import AtomicBase

@MainActor
final class PathTracerAccumulationAuthorityTests: XCTestCase {
    private func makeScene() throws -> (Scene, CameraComponent) {
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 5), lookAt: .zero)
        scene.addMesh(name: "Cube", mesh: Primitives.cube(), material: BasicMaterial())
        scene.addLight(type: .directional, intensity: 2)
        return (scene, try XCTUnwrap(cameraNode.getComponent(CameraComponent.self)))
    }

    private var mediumEdits: [(String, (inout RendererVolumetricSettings) -> Void)] { [
        ("enabled", { $0.isEnabled = false }), ("scattering", { $0.scattering = 0.2 }),
        ("absorption", { $0.absorption = 0.1 }), ("anisotropy", { $0.anisotropy = 0.4 }),
        ("localLightAnisotropy", { $0.localLightAnisotropy = 0.8 }),
        ("ambientColor", { $0.ambientColor = Vector3(0.2, 0.4, 0.8) }),
        ("ambientIntensity", { $0.ambientIntensity = 0.8 }), ("distance", { $0.maxDistance = 30 }),
        ("samples", { $0.sampleCount = 16 }), ("heightFalloff", { $0.heightFalloff = 0.3 }),
        ("height", { $0.height = 2 }),
        ("bounds", { $0.worldBounds = AxisAlignedBoundingBox(min: .zero, max: Vector3(1, 2, 3)) })
    ] }

    func testAllVolumetricTransportInputsInvalidateFullAndTemporalKeys() throws {
        let (scene, camera) = try makeScene()
        let base = RendererVolumetricSettings(isEnabled: true)
        let original = PathTracerFrameKey(snapshot: SceneRenderSnapshot.make(scene: scene, camera: camera, volumetric: base))
        for (name, edit) in mediumEdits {
            var settings = base
            edit(&settings)
            let changed = PathTracerFrameKey(snapshot: SceneRenderSnapshot.make(scene: scene, camera: camera, volumetric: settings))
            XCTAssertNotEqual(original, changed, name)
            XCTAssertNotEqual(original.temporalContinuityKey, changed.temporalContinuityKey, name)
        }
    }

    func testFootprintEditInvalidatesAccumulationInsideTheSameBounds() throws {
        let (scene, camera) = try makeScene()
        var medium = RendererVolumetricSettings(isEnabled: true,
            worldBounds: AxisAlignedBoundingBox(min: .zero, max: Vector3(1, 2, 3)),
            footprintMask: SIMD32(repeating: 1))
        let first = PathTracerFrameKey(snapshot: SceneRenderSnapshot.make(scene: scene, camera: camera, volumetric: medium))
        medium.footprintMask?[14] = 3
        let next = PathTracerFrameKey(snapshot: SceneRenderSnapshot.make(scene: scene, camera: camera, volumetric: medium))
        XCTAssertNotEqual(first, next)
        XCTAssertNotEqual(first.temporalContinuityKey, next.temporalContinuityKey)
    }

    func testRasterOnlyVolumetricAndSanitizedEquivalentValuesKeepKeys() throws {
        let (scene, camera) = try makeScene()
        let base = RendererVolumetricSettings(isEnabled: true)
        let original = PathTracerFrameKey(snapshot: SceneRenderSnapshot.make(scene: scene, camera: camera, volumetric: base))
        var rasterOnly = base
        rasterOnly.resolutionScale = 1
        rasterOnly.jitterStrength = 0
        rasterOnly.upsampleFilter = .bilinear
        rasterOnly.absorption = -2 // sanitized to the same zero consumed by the shader
        let next = PathTracerFrameKey(snapshot: SceneRenderSnapshot.make(scene: scene, camera: camera, volumetric: rasterOnly))
        XCTAssertEqual(original, next)
        XCTAssertEqual(original.temporalContinuityKey, next.temporalContinuityKey)
    }

    private func makeAtomicBaseLibrary(device: MTLDevice) throws -> MTLLibrary {
        for bundle in [Bundle(for: Self.self), Bundle.main] {
            if let url = bundle.url(forResource: "Atomic_AtomicBase", withExtension: "bundle"),
               let resources = Bundle(url: url),
               let library = try? device.makeDefaultLibrary(bundle: resources) { return library }
            if let library = try? device.makeDefaultLibrary(bundle: bundle) { return library }
        }
        throw NSError(domain: "AtomicTestLibrary", code: 1,
                      userInfo: [NSLocalizedDescriptionKey: "AtomicBase Metal library unavailable"])
    }

    private struct Harness {
        let device: MTLDevice
        let queue: MTLCommandQueue
        let library: MTLLibrary
        let cache: MetalResourceCache
        let pass: MetalPathTracerPass
        let builder: MetalRTAccelerationStructureBuilder?
    }

    private func harness(settings: RendererPathTracerSettings = RendererPathTracerSettings(denoiseStrength: 0),
                         hardware: Bool = false) throws -> Harness {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal unavailable") }
        if hardware && !device.supportsRaytracing { throw XCTSkip("Hardware RT unavailable") }
        let library = try makeAtomicBaseLibrary(device: device)
        let pass = MetalPathTracerPass(device: device, maximumDimension: 32, frameSlotCount: 1,
                                       qualitySettings: settings, buildsMaterialTextureAtlasSynchronously: true)
        try pass.configure(library: library)
        return Harness(device: device, queue: try XCTUnwrap(device.makeCommandQueue()), library: library,
                       cache: MetalResourceCache(device: device), pass: pass,
                       builder: hardware ? MetalRTAccelerationStructureBuilder(device: device) : nil)
    }

    private func render(_ harness: Harness, _ snapshot: SceneRenderSnapshot,
                        exposure: Float = 0, toneMapping: RendererToneMappingMode = .none)
        throws -> (samples: Int, reset: Bool, reservoirState: Float, pixels: [UInt16]) {
        let command = try XCTUnwrap(harness.queue.makeCommandBuffer())
        var stats = RendererStats()
        let output: MetalPathTracerFrame?
        if let builder = harness.builder {
            let acceleration = try XCTUnwrap(builder.makeFrameResult(snapshot: snapshot, commandBuffer: command).frame)
            output = harness.pass.renderMetalRT(snapshot: snapshot, requestedWidth: 32, requestedHeight: 32,
                exposure: exposure, toneMappingMode: toneMapping, frameSlot: 0, commandBuffer: command,
                resourceCache: harness.cache, accelerationFrame: acceleration, stats: &stats)
        } else {
            output = harness.pass.render(snapshot: snapshot, requestedWidth: 32, requestedHeight: 32,
                exposure: exposure, toneMappingMode: toneMapping, frameSlot: 0, commandBuffer: command,
                resourceCache: harness.cache, stats: &stats)
        }
        let frame = try XCTUnwrap(output)
        let count = 32 * 32 * 4
        let readback = try XCTUnwrap(harness.device.makeBuffer(length: count * 2, options: .storageModeShared))
        let blit = try XCTUnwrap(command.makeBlitCommandEncoder())
        blit.copy(from: frame.texture, sourceSlice: 0, sourceLevel: 0, sourceOrigin: MTLOrigin(x: 0, y: 0, z: 0),
                  sourceSize: MTLSize(width: 32, height: 32, depth: 1), to: readback, destinationOffset: 0,
                  destinationBytesPerRow: 256, destinationBytesPerImage: count * 2)
        blit.endEncoding()
        command.commit()
        command.waitUntilCompleted()
        XCTAssertEqual(command.status, .completed)
        XCTAssertNil(command.error)
        let words = readback.contents().bindMemory(to: UInt16.self, capacity: count)
        return (stats.pathTracerSampleCount, frame.resetHistory, frame.uniforms.ambient.w,
                Array(UnsafeBufferPointer(start: words, count: count)))
    }

    private func checkVolumetricReset(hardware: Bool) throws {
        let (scene, camera) = try makeScene()
        let clear = SceneRenderSnapshot.make(scene: scene, camera: camera)
        let hazy = SceneRenderSnapshot.make(scene: scene, camera: camera,
            volumetric: RendererVolumetricSettings(isEnabled: true, scattering: 0.2, sampleCount: 5))
        let running = try harness(hardware: hardware)
        XCTAssertEqual(try render(running, clear).samples, 1)
        XCTAssertEqual(try render(running, clear).samples, 2)
        let changed = try render(running, hazy)
        XCTAssertEqual(changed.samples, 1)
        XCTAssertTrue(changed.reset)
        let fresh = try render(harness(hardware: hardware), hazy)
        XCTAssertEqual(changed.pixels, fresh.pixels, "The first new sample must match a fresh pass, not old radiance")
        XCTAssertEqual(try render(running, hazy).samples, 2)
    }

    func testVolumetricResetMatchesFreshComputePixels() throws { try checkVolumetricReset(hardware: false) }
    func testVolumetricResetMatchesFreshHardwarePixels() throws { try checkVolumetricReset(hardware: true) }

    func testSamplingPolicyEditsRestartSamplesAndHistory() throws {
        let (scene, camera) = try makeScene()
        let snapshot = SceneRenderSnapshot.make(scene: scene, camera: camera)
        let base = RendererPathTracerSettings(denoiseStrength: 0, lightSampling: .restir)
        let edits: [(String, (inout RendererPathTracerSettings) -> Void)] = [
            ("bounces", { $0.maxBounces = 6 }), ("roulette", { $0.russianRouletteStartBounce = 3 }),
            ("bindingLimit", { $0.materialTextureBindingLimit = 1024 }),
            ("atlasBudget", { $0.materialTextureAtlasByteBudget = 64 * 1024 * 1024 }),
            ("bakedLighting", { $0.bakedLightingMode = .emissive }),
            ("lightSampling", { $0.lightSampling = .nee }), ("candidates", { $0.restirCandidateCount = 4 }),
            ("temporalReuse", { $0.restirTemporalReuse = false }), ("spatialReuse", { $0.restirSpatialReuse = false }),
            ("MIS", { $0.misMode = .binaryLobeSplit }), ("environmentSampling", { $0.environmentImportanceSampling = false }),
            ("diagnosticSampler", { $0.debugUniformEmitterSelection = true })
        ]
        for (name, edit) in edits {
            let h = try harness(settings: base)
            _ = try render(h, snapshot)
            XCTAssertEqual(try render(h, snapshot).samples, 2)
            var settings = base
            edit(&settings)
            h.pass.setQualitySettings(settings)
            let next = try render(h, snapshot)
            XCTAssertEqual(next.samples, 1, name)
            XCTAssertTrue(next.reset, name)
            XCTAssertLessThanOrEqual(next.reservoirState, 1, name)
            let steady = try render(h, snapshot)
            XCTAssertEqual(steady.samples, 2, name)
            XCTAssertFalse(steady.reset, name)
        }
    }

    func testPresentationEditsKeepHDRSamplesAndResetPresentationHistory() throws {
        let (scene, camera) = try makeScene()
        let snapshot = SceneRenderSnapshot.make(scene: scene, camera: camera)
        let base = RendererPathTracerSettings(denoiseStrength: 0, lightSampling: .restir)
        for name in ["exposure", "toneMapping", "denoiseStrength", "denoiser", "upscaler"] {
            let h = try harness(settings: base)
            _ = try render(h, snapshot)
            _ = try render(h, snapshot)
            var settings = base
            if name == "denoiseStrength" { settings.denoiseStrength = 0.5 }
            if name == "denoiser" { settings.denoiser = .svgfFallback }
            if name == "upscaler" { settings.upscalerMode = .spatial }
            h.pass.setQualitySettings(settings)
            let next = try render(h, snapshot, exposure: name == "exposure" ? 1 : 0,
                                  toneMapping: name == "toneMapping" ? .acesApproximation : .none)
            XCTAssertEqual(next.samples, 3, name)
            XCTAssertTrue(next.reset, name)
            XCTAssertEqual(next.reservoirState, 2, "Presentation must preserve radiance reservoirs: \(name)")
        }
    }

    func testSchedulingChangesAndUnchangedInputsKeepAccumulating() throws {
        let (scene, camera) = try makeScene()
        let snapshot = SceneRenderSnapshot.make(scene: scene, camera: camera)
        let h = try harness()
        _ = try render(h, snapshot)
        _ = try render(h, snapshot)
        var settings = RendererPathTracerSettings(denoiseStrength: 0)
        settings.samplingBudget = .fixedSamples(10)
        settings.temporalSamplesPerFrame = 2 // ignored by native presentation
        h.pass.setQualitySettings(settings)
        let next = try render(h, snapshot)
        XCTAssertEqual(next.samples, 3)
        XCTAssertFalse(next.reset)
        h.pass.setQualitySettings(settings)
        XCTAssertEqual(try render(h, snapshot).samples, 4)
    }

    func testLensChangesResetHistoryWhileCameraTranslationReprojects() throws {
        let (scene, camera) = try makeScene()
        let h = try harness()
        _ = try render(h, SceneRenderSnapshot.make(scene: scene, camera: camera))
        camera.node?.position.x += 0.1
        let moved = try render(h, SceneRenderSnapshot.make(scene: scene, camera: camera))
        XCTAssertEqual(moved.samples, 1)
        XCTAssertFalse(moved.reset)
        camera.aperture = 0.1
        let lens = try render(h, SceneRenderSnapshot.make(scene: scene, camera: camera))
        XCTAssertEqual(lens.samples, 1)
        XCTAssertTrue(lens.reset)
        camera.focusDistance = 7
        XCTAssertTrue(try render(h, SceneRenderSnapshot.make(scene: scene, camera: camera)).reset)
    }
}

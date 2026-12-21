import XCTest
import MetalKit
import Synchronization
@testable import AtomicBase

@MainActor
final class RenderOutcomeRegressionTests: XCTestCase {
    func testMissingLiveTargetNeverReportsPresentation() throws {
        for mode in [RendererMode.realtime, .pathTracer] {
            for asyncWorker in [false, true] {
                let renderer = try MetalRenderer()
                renderer.renderMode = mode
                renderer.usesAsyncRenderWorker = asyncWorker
                // Configure the core pipelines without attaching a live drawable provider.
                XCTAssertNotNil(renderer.makeRenderViewSurface(size: CGSize(width: 32, height: 32)))
                let scene = Scene()
                scene.addCamera(position: Vector3(0, 0, 4), lookAt: .zero)
                let done = expectation(description: "missing target \(mode), worker=\(asyncWorker)")
                renderer.render(scene: scene, cameraOverride: nil) { outcome in
                    XCTAssertEqual(outcome, .skipped)
                    done.fulfill()
                }
                wait(for: [done], timeout: 10)
                renderer.teardown()
            }
        }
    }
    func testRasterExportRejectsFailedGPUCommandAndRecovers() async throws {
        let renderer = try MetalRenderer()
        let scene = Scene()
        let camera = scene.addCamera(position: Vector3(0, 0, 4), lookAt: .zero)
        scene.addMesh(name: "Red", mesh: Primitives.cube(),
            material: BasicMaterial(color: Vector3(1, 0, 0), isEmissive: true, lightingEnabled: false))
        let failure = RenderFailure(stage: "raster still", message: "Injected GPU failure", domain: "test.gpu", code: 7)
        renderer.commandCompletionPolicy.failureOverride = { _ in failure }
        let failedImage = await renderer.renderImage(scene: scene, camera: camera,
            size: CGSize(width: 32, height: 32), supersampleFactor: 1)
        XCTAssertNil(failedImage, "Failed GPU output is never a successful export")
        XCTAssertEqual(renderer.lastRenderFailure, failure)
        renderer.commandCompletionPolicy = .init()
        let image = await renderer.renderImage(scene: scene, camera: camera,
            size: CGSize(width: 32, height: 32), supersampleFactor: 1)
        let recovered = try XCTUnwrap(image)
        let center = (16 * recovered.width + 16) * 4
        XCTAssertGreaterThan(recovered.rgba8Pixels[center], 180)
        XCTAssertLessThan(recovered.rgba8Pixels[center + 1], 60)
        XCTAssertNil(renderer.lastRenderFailure)
        renderer.teardown()
    }

    func testPathTracerSessionRejectsFailedSampleAndDamagedAccumulation() async throws {
        let renderer = try MetalRenderer()
        renderer.renderMode = .pathTracer
        renderer.pathTracerBackend = .compute
        let scene = Scene()
        let camera = scene.addCamera(position: Vector3(0, 0, 4), lookAt: .zero)
        scene.addMesh(name: "Cube", mesh: Primitives.cube())
        let failure = RenderFailure(stage: "path tracer still sample", message: "Injected sample failure")
        renderer.commandCompletionPolicy.failureOverride = { _ in failure }
        let handleValue = await renderer.beginPathTracerStillRender(scene: scene, camera: camera,
            size: CGSize(width: 32, height: 32), options: RenderImageOptions(supersampleFactor: 1))
        let handle = try XCTUnwrap(handleValue)
        let accepted = await handle.accumulateSample()
        XCTAssertFalse(accepted)
        let cause = await handle.failure
        XCTAssertEqual(cause, failure)
        let image = await handle.makeImage()
        XCTAssertTrue(image == nil, "Failed accumulation must never escape through makeImage")
        let retry = await handle.accumulateSample()
        XCTAssertFalse(retry, "A failed session must be replaced, not silently reused")
        renderer.teardown()
    }

    func testMissingPathTracerPipelineCannotSucceedByClearingTheTarget() throws {
        let renderer = try MetalRenderer()
        let surface = try XCTUnwrap(renderer.makeRenderViewSurface(size: CGSize(width: 32, height: 32)))
        let cache = MetalResourceCache(device: renderer.device)
        let coordinator = MetalPathTracerCoordinator(device: renderer.device, maximumDimension: 32, frameSlotCount: 1)
        // Deliberately leave the tracing pipelines unconfigured, while the final copy pipeline is valid.
        let forwardPass = MetalForwardRenderPass(device: renderer.device,
            materialBinder: MetalMaterialBinder(resourceCache: cache), resourceCache: cache)
        let driver = MetalPathTracerPreviewDriver(device: renderer.device, coordinator: coordinator,
            temporalUpscaler: MetalTemporalUpscaler(device: renderer.device),
            temporalDenoisedUpscaler: MetalTemporalDenoisedUpscaler(device: renderer.device),
            spatialUpscaler: MetalSpatialUpscaler(device: renderer.device),
            forwardPass: forwardPass)
        let scene = Scene()
        let camera = try XCTUnwrap(scene.addCamera(position: Vector3(0, 0, 4), lookAt: .zero).getComponent(CameraComponent.self))
        let snapshot = SceneRenderSnapshot.make(scene: scene, camera: camera,
            collector: SceneRenderCollector(), volumetric: RendererVolumetricSettings())
        let command = try XCTUnwrap(surface.commandQueue.makeCommandBuffer())
        var stats = RendererStats()
        let encoded = driver.encode(snapshot: snapshot,
            input: .init(backend: .compute, pathTracerSettings: .init(), exposure: 0,
                toneMappingMode: .none, requestedWidth: 32, requestedHeight: 32, frameSlot: 0,
                clearColor: MTLClearColor(red: 0, green: 0, blue: 0, alpha: 1)),
            downsamplePipeline: surface.presentationPipeline, targetTexture: surface.colorTexture,
            resourceCache: cache, commandBuffer: command, stats: &stats)
        XCTAssertFalse(encoded, "A successful clear cannot substitute for a missing tracing pipeline")
        let rasterSnapshot = RenderFrameSnapshot(submission: SceneRenderCollector().collect(scene: scene, camera: camera),
            camera: camera, volumetric: .init(), settings: .init(), target: .init(), time: 0)
        let environment = MetalForwardRenderPass.EnvironmentBindings(
            equirectTexture: nil, environmentCubeTexture: nil, environmentIsCube: false,
            intensity: 1, irradianceTexture: nil, prefilteredTexture: nil, brdfLUTTexture: nil,
            hasDiffuseIBL: false, hasSpecularIBL: false, maxSpecularMip: 0,
            atmosphereTransmittanceLUT: nil)
        let shadows = MetalForwardRenderPass.ShadowBindings(
            directionalDepthTexture: nil, pointShadowCubeArray: nil, pointShadowSlices: [],
            spotShadowDepthArray: nil, spotShadowSlices: [], spotShadowViewProjections: [],
            spotShadowTexelSize: 0, spotShadowNormalOffset: 0)
        let options = MetalForwardRenderPass.RenderOptions(
            debugViewMode: .shaded, exposure: 0, toneMappingMode: .none,
            fog: RendererFogSettings(), volumetric: RendererVolumetricSettings(),
            specularAntialiasing: RendererSpecularAntialiasingSettings(),
            atmosphere: RendererAtmosphereSettings(),
            foregroundLayer: RendererForegroundLayerSettings(),
            shadowSettings: RendererShadowSettings(), viewportGrid: nil,
            isWireframeModeEnabled: false)
        var uniforms = forwardPass.makeFrameUniforms(snapshot: rasterSnapshot,
            viewProjection: rasterSnapshot.camera.viewProjectionMatrix.metalSIMD,
            cameraPosition: rasterSnapshot.camera.position, time: 0,
            shadowFrame: .disabled, environment: environment, shadows: shadows, options: options)
        let depth = driver.encodeChromeDepthPrelude(chromeSnapshot: rasterSnapshot, frameUniforms: &uniforms,
            viewportGrid: nil, depthOnlyPipeline: nil, drawableTexture: surface.colorTexture,
            drawableSize: CGSize(width: 32, height: 32), frameSlot: 0, commandBuffer: command, stats: &stats)
        XCTAssertNil(depth, "Missing depth encoding must not expose an uninitialized depth texture as valid")
        let descriptor = MTLRenderPassDescriptor()
        descriptor.colorAttachments[0].texture = surface.colorTexture
        descriptor.colorAttachments[0].loadAction = .clear
        descriptor.colorAttachments[0].storeAction = .store
        let encoder = try XCTUnwrap(command.makeRenderCommandEncoder(descriptor: descriptor))
        let particles = MetalParticlePass(device: renderer.device)
        let particlesEncoded = particles.encode(
            batches: [ParticleBatchSnapshot(instances: [ParticleInstance(worldPosition: .zero, size: 1)])],
            frameUniforms: uniforms, cameraRight: rasterSnapshot.camera.right, cameraUp: rasterSnapshot.camera.up,
            colorFormat: surface.colorTexture.pixelFormat, depthFormat: .invalid, sampleCount: 1,
            resourceCache: cache, stats: &stats, encoder: encoder)
        encoder.endEncoding()
        XCTAssertFalse(particlesEncoded, "Missing particle pipelines cannot be reported as a successful batch")
        XCTAssertEqual(stats.particleInstanceCount, 0)
        renderer.teardown()
    }

    func testLiveGPUFailuresNeverPresentAndRecoveryDoes() throws {
        for (mode, stage) in [(RendererMode.realtime, "live raster"), (.pathTracer, "path tracer image"), (.pathTracer, "path tracer chrome")] {
            for asyncWorker in [false, true] {
                let fixture = try liveFixture(mode: mode, asyncWorker: asyncWorker)
                defer { fixture.driver.onDraw = nil; fixture.renderer.teardown(); fixture.window.contentView = nil }
                let failure = RenderFailure(stage: stage, message: "Injected terminal GPU error", domain: "test.gpu", code: 9)
                fixture.renderer.commandCompletionPolicy.failureOverride = { commandStage in
                    commandStage == stage ? failure : nil
                }
                let failed = draw(fixture)
                XCTAssertEqual(failed, .failed(failure))
                XCTAssertEqual(fixture.renderer.stats.frameStatus, .failedGPUExecution)
                XCTAssertFalse(fixture.renderer.stats.didRenderFrame)
                XCTAssertFalse(fixture.renderer.stats.gpuCompletionPending)
                XCTAssertEqual(fixture.renderer.stats.pathTracerSampleCount, 0)
                XCTAssertEqual(fixture.renderer.lastRenderFailure, failure)
                fixture.renderer.commandCompletionPolicy = .init()
                XCTAssertEqual(draw(fixture), .presented, "A new successful frame recovers after invalidation")
                XCTAssertNil(fixture.renderer.lastRenderFailure)
                XCTAssertFalse(fixture.renderer.stats.gpuCompletionPending)
            }
        }
    }

    func testLiveEncodingFailuresNeverPresentAndReleaseTheirSlots() throws {
        #if DEBUG
        for mode in [RendererMode.realtime, .pathTracer] {
            let fixture = try liveFixture(mode: mode, asyncWorker: true)
            defer { fixture.driver.onDraw = nil; fixture.renderer.teardown(); fixture.window.contentView = nil }
            // A dynamic texture makes each frame prepare its revision; a failed frame must end that too.
            let asset = DynamicTextureAsset(width: 1, height: 1, mipmapped: false, initialBytes: [200, 40, 40, 255])
            fixture.scene.addMesh(name: "Screen", mesh: Primitives.cube(size: 0.5),
                                  material: TextureMaterial(diffuse: .dynamic(asset, colorEncoding: .linear)))
            fixture.renderer.debugFrameEncodingFailure = .failedRenderEncoding
            for _ in 0..<5 {
                guard case .failed(let cause) = draw(fixture) else { return XCTFail("Encoding failure reported success") }
                XCTAssertEqual(cause.stage, "frame encoding")
                XCTAssertEqual(fixture.renderer.stats.frameStatus, .failedRenderEncoding)
                XCTAssertEqual(fixture.renderer.preparedDynamicTextureScopeCount, 0)
            }
            fixture.renderer.debugFrameEncodingFailure = nil
            XCTAssertEqual(draw(fixture), .presented)
            XCTAssertEqual(fixture.renderer.preparedDynamicTextureScopeCount, 0)
        }
        #else
        throw XCTSkip("Frame-encoding failure injection is available only in Debug")
        #endif
    }

    func testPresentationCallbackWaitsForGPUAndResetCancelsPendingPublication() throws {
        for reset in [false, true] {
            let fixture = try liveFixture(mode: .realtime, asyncWorker: true)
            defer { fixture.driver.onDraw = nil; fixture.renderer.teardown(); fixture.window.contentView = nil }
            let surface = try XCTUnwrap(fixture.renderer.makeRenderViewSurface(size: CGSize(width: 32, height: 32)))
            let gate = try XCTUnwrap(fixture.renderer.device.makeSharedEvent())
            let blocker = try XCTUnwrap(surface.commandQueue.makeCommandBuffer())
            blocker.encodeWaitForEvent(gate, value: 1)
            blocker.commit()
            defer { gate.signaledValue = 1; blocker.waitUntilCompleted() }
            var outcomes: [RenderFrameOutcome] = []
            let complete = expectation(description: "GPU callback")
            fixture.driver.onDraw = {
                fixture.renderer.render(scene: fixture.scene, cameraOverride: nil) {
                    outcomes.append($0); complete.fulfill()
                }
            }
            fixture.view.draw()
            // The real configuration barrier drains the CPU worker without waiting for this
            // gated raster GPU command. Its main completion hop precedes our FIFO main-queue marker.
            fixture.renderer.pathTracerMaximumDimension = 64
            let cpuWindow = expectation(description: "CPU completion reached the main run loop")
            DispatchQueue.main.async { cpuWindow.fulfill() }
            wait(for: [cpuWindow], timeout: 10)
            XCTAssertEqual(outcomes, [], "CPU submission must not emit presented before GPU completion")
            if reset { fixture.renderer.clearResourceCache() }
            gate.signaledValue = 1
            wait(for: [complete], timeout: 10)
            XCTAssertEqual(outcomes, [reset ? .skipped : .presented])
            XCTAssertFalse(fixture.renderer.stats.gpuCompletionPending)
        }
    }

    func testAccumulatedExportRejectsAnyFailedContributorOrReadback() async throws {
        for stage in ["live raster", "accumulated readback"] {
            let renderer = try MetalRenderer()
            let scene = Scene()
            let camera = scene.addCamera(position: Vector3(0, 0, 4), lookAt: .zero)
            scene.addMesh(name: "Cube", mesh: Primitives.cube())
            let failure = RenderFailure(stage: stage, message: "Injected export failure")
            renderer.commandCompletionPolicy.failureOverride = { $0 == stage ? failure : nil }
            let rejected = await renderer.renderAccumulatedImage(scene: scene, camera: camera,
                size: CGSize(width: 32, height: 32), frames: 4)
            XCTAssertTrue(rejected == nil)
            XCTAssertEqual(renderer.lastRenderFailure, failure)
            renderer.commandCompletionPolicy = .init()
            let recovered = await renderer.renderAccumulatedImage(scene: scene, camera: camera,
                size: CGSize(width: 32, height: 32), frames: 4)
            XCTAssertNotNil(recovered)
            XCTAssertNil(renderer.lastRenderFailure)
            renderer.teardown()
        }
    }

    func testCancelledExportsNeverReturnAnImage() async throws {
        for kind in 0..<3 {
            let renderer = try MetalRenderer()
            if kind == 2 { renderer.renderMode = .pathTracer; renderer.pathTracerBackend = .compute }
            let scene = Scene()
            let camera = scene.addCamera(position: Vector3(0, 0, 4), lookAt: .zero)
            let task = Task { @MainActor in
                if kind == 1 {
                    return await renderer.renderAccumulatedImage(scene: scene, camera: camera,
                        size: CGSize(width: 32, height: 32), frames: 4)
                }
                return await renderer.renderImage(scene: scene, camera: camera,
                    size: CGSize(width: 32, height: 32), supersampleFactor: 1)
            }
            task.cancel()
            let image = await task.value
            XCTAssertTrue(image == nil)
            XCTAssertNotNil(renderer.lastRenderFailure)
            renderer.teardown()
        }
    }

    func testPathTracerReadbackFailureIsTerminal() async throws {
        let renderer = try MetalRenderer()
        renderer.renderMode = .pathTracer
        renderer.pathTracerBackend = .compute
        let scene = Scene()
        let camera = scene.addCamera(position: Vector3(0, 0, 4), lookAt: .zero)
        scene.addMesh(name: "Cube", mesh: Primitives.cube())
        let cause = RenderFailure(stage: "path tracer still readback", message: "Injected readback failure")
        renderer.commandCompletionPolicy.failureOverride = { $0 == cause.stage ? cause : nil }
        let handleValue = await renderer.beginPathTracerStillRender(scene: scene, camera: camera,
            size: CGSize(width: 32, height: 32), options: RenderImageOptions(supersampleFactor: 1))
        let handle = try XCTUnwrap(handleValue)
        let accumulated = await handle.accumulateSample()
        XCTAssertTrue(accumulated)
        let rejected = await handle.makeImage()
        XCTAssertTrue(rejected == nil)
        let failure = await handle.failure
        XCTAssertEqual(failure, cause)
        let canContinue = await handle.wantsMoreSamples
        let retry = await handle.accumulateSample()
        let retryImage = await handle.makeImage()
        XCTAssertFalse(canContinue)
        XCTAssertFalse(retry)
        XCTAssertTrue(retryImage == nil)
        renderer.teardown()
    }

    func testCommandStatusAndErrorAreBothRequiredForSuccess() {
        let error = NSError(domain: "test.gpu.driver", code: 23, userInfo: [NSLocalizedDescriptionKey: "Unavailable GPU memory"])
        for status in [MTLCommandBufferStatus.notEnqueued, .enqueued, .committed, .scheduled, .error] {
            XCTAssertNotNil(MetalCommandCompletionPolicy.failure(status: status, error: nil, stage: "test"))
        }
        let cause = MetalCommandCompletionPolicy.failure(status: .completed, error: error, stage: "test")
        XCTAssertEqual(cause, RenderFailure(stage: "test", message: "Unavailable GPU memory", domain: "test.gpu.driver", code: 23))
        XCTAssertNil(MetalCommandCompletionPolicy.failure(status: .completed, error: nil, stage: "test"))
    }

    func testPartialPathTracerExportPreservesReadbackFailureCause() async throws {
        let renderer = try MetalRenderer()
        renderer.renderMode = .pathTracer
        renderer.pathTracerBackend = .compute
        let scene = Scene()
        let camera = scene.addCamera(position: Vector3(0, 0, 4), lookAt: .zero)
        scene.addMesh(name: "Cube", mesh: Primitives.cube())
        let cause = RenderFailure(stage: "path tracer still readback", message: "Injected partial-image readback failure")
        renderer.commandCompletionPolicy.failureOverride = { $0 == cause.stage ? cause : nil }
        let image = await renderer.renderPathTracerImage(scene: scene, camera: camera,
            size: CGSize(width: 32, height: 32), options: RenderImageOptions(supersampleFactor: 1),
            onSampleProgress: { _ in false })
        XCTAssertTrue(image == nil)
        XCTAssertEqual(renderer.lastRenderFailure, cause)
        renderer.commandCompletionPolicy = .init()
        let recovered = await renderer.renderPathTracerImage(scene: scene, camera: camera,
            size: CGSize(width: 32, height: 32), options: RenderImageOptions(supersampleFactor: 1),
            onSampleProgress: { _ in false })
        XCTAssertEqual(recovered?.rgba8Pixels.count, 32 * 32 * 4)
        XCTAssertNil(renderer.lastRenderFailure)
        renderer.teardown()
    }

    func testExportPreparationFailureReportsItsOwnStage() async throws {
        for (kind, stage) in [(0, "raster preparation"), (1, "accumulated preparation"), (2, "path tracer still preparation")] {
            let renderer = try MetalRenderer()
            let scene = Scene()
            let invalidCamera = Node(name: "Missing camera component")
            let image: RenderedImage?
            if kind == 1 {
                image = await renderer.renderAccumulatedImage(scene: scene, camera: invalidCamera,
                    size: CGSize(width: 32, height: 32), frames: 4)
            } else {
                if kind == 2 { renderer.renderMode = .pathTracer }
                image = await renderer.renderImage(scene: scene, camera: invalidCamera,
                    size: CGSize(width: 32, height: 32), supersampleFactor: 1)
            }
            XCTAssertTrue(image == nil)
            XCTAssertEqual(renderer.lastRenderFailure?.stage, stage)
            renderer.teardown()
        }
    }

    func testMeshBatchAcceptsEmptyAndNonIndexedGeometry() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let cache = MetalResourceCache(device: device)
        var stats = RendererStats()
        XCTAssertTrue(cache.uploadBuffers(for: [], stats: &stats))
        let empty = Mesh(vertices: [], indices: [])
        XCTAssertTrue(cache.uploadBuffers(for: [MetalMeshBufferUploadRequest(mesh: empty)], stats: &stats))
        XCTAssertEqual(cache.meshBufferCacheCount, 0)
        let nonIndexed = Mesh(vertices: Array(Primitives.cube().vertices.prefix(3)), indices: [])
        XCTAssertTrue(cache.uploadBuffers(for: [MetalMeshBufferUploadRequest(mesh: nonIndexed)], stats: &stats))
        let buffers = try XCTUnwrap(cache.buffers(for: nonIndexed, stats: &stats))
        XCTAssertEqual(buffers.vertexCount, 3)
        XCTAssertEqual(buffers.indexCount, 0)
        XCTAssertNil(buffers.indexBuffer)
        XCTAssertEqual(cache.meshBufferCacheCount, 1)
    }

    func testRequiredMeshAllocationFailureRejectsLiveFramesAndReleasesSlots() throws {
        for mode in [RendererMode.realtime, .pathTracer] {
            for asyncWorker in [false, true] {
                let fault = MeshAllocationFault(device: try XCTUnwrap(MTLCreateSystemDefaultDevice()))
                let renderer = try MetalRenderer(meshBufferAllocator: fault.allocate)
                let fixture = try liveFixture(mode: mode, asyncWorker: asyncWorker, renderer: renderer)
                defer { fixture.driver.onDraw = nil; renderer.teardown(); fixture.window.contentView = nil }
                if mode == .pathTracer {
                    let mesh = try XCTUnwrap(fixture.scene.root.children.first { $0.getComponent(MeshComponent.self) != nil })
                    renderer.objectOutlines = .init(targetIDs: [RendererObjectID(node: mesh)], edgeStyle: nil)
                }
                for allocation in [1, 2] {
                    renderer.clearResourceCache()
                    // More failures than the three live slots: an abandoned slot must be reusable.
                    for _ in 0..<4 {
                        fault.arm(allocation)
                        let outcome = draw(fixture)
                        if case .failed = outcome {} else { XCTFail("Required mesh allocation must fail the entire frame: \(String(describing: outcome))") }
                        XCTAssertEqual(renderer.stats.frameStatus, .failedRenderEncoding)
                        XCTAssertFalse(renderer.stats.didRenderFrame)
                        XCTAssertFalse(renderer.stats.gpuCompletionPending)
                    }
                    fault.arm(nil)
                    XCTAssertEqual(draw(fixture), .presented)
                    XCTAssertNil(renderer.lastRenderFailure)
                }
            }
        }
    }

    func testRequiredMeshAllocationFailureRejectsExportsAndRecoversPixels() async throws {
        for accumulated in [false, true] {
            for allocation in [1, 2] {
                let fault = MeshAllocationFault(device: try XCTUnwrap(MTLCreateSystemDefaultDevice()))
                let renderer = try MetalRenderer(meshBufferAllocator: fault.allocate)
                defer { renderer.teardown() }
                let scene = Scene()
                let camera = scene.addCamera(position: Vector3(0, 0, 4), lookAt: .zero)
                scene.addMesh(name: "Red", mesh: Primitives.cube(),
                    material: BasicMaterial(color: Vector3(1, 0, 0), isEmissive: true, lightingEnabled: false))
                fault.arm(allocation)
                let failed = accumulated
                    ? await renderer.renderAccumulatedImage(scene: scene, camera: camera, size: CGSize(width: 32, height: 32), frames: 4)
                    : await renderer.renderImage(scene: scene, camera: camera, size: CGSize(width: 32, height: 32), supersampleFactor: 1)
                XCTAssertNil(failed, "Never export an image with missing required geometry")
                XCTAssertNotNil(renderer.lastRenderFailure)
                fault.arm(nil)
                let recovered = accumulated
                    ? await renderer.renderAccumulatedImage(scene: scene, camera: camera, size: CGSize(width: 32, height: 32), frames: 4)
                    : await renderer.renderImage(scene: scene, camera: camera, size: CGSize(width: 32, height: 32), supersampleFactor: 1)
                let image = try XCTUnwrap(recovered)
                let center = (16 * image.width + 16) * 4
                XCTAssertGreaterThan(image.rgba8Pixels[center], 180)
                XCTAssertLessThan(image.rgba8Pixels[center + 1], 60)
                XCTAssertNil(renderer.lastRenderFailure)
            }
        }
    }

    func testRequiredMeshAllocationFailurePreservesSurfaceRevisionAndAdmission() throws {
        let fault = MeshAllocationFault(device: try XCTUnwrap(MTLCreateSystemDefaultDevice()))
        let renderer = try MetalRenderer(meshBufferAllocator: fault.allocate)
        defer { renderer.teardown() }
        let scene = Scene()
        let camera = scene.addCamera(position: Vector3(0, 0, 4), lookAt: .zero)
        scene.addMesh(name: "Cube", mesh: Primitives.cube())
        let surface = try XCTUnwrap(renderer.makeRenderViewSurface(size: CGSize(width: 32, height: 32)))
        let revision = surface.revision
        for allocation in [1, 2, 1, 2] {
            renderer.clearResourceCache()
            fault.arm(allocation)
            XCTAssertFalse(renderer.renderView(scene: scene, camera: camera, to: surface))
            XCTAssertEqual(surface.revision, revision)
            // Drain only if the unfixed implementation submitted an incomplete image.
            let drain = try XCTUnwrap(surface.commandQueue.makeCommandBuffer())
            drain.commit(); drain.waitUntilCompleted()
        }
        fault.arm(nil)
        XCTAssertTrue(renderer.renderView(scene: scene, camera: camera, to: surface))
        XCTAssertEqual(surface.revision, revision + 1)
        let drain = try XCTUnwrap(surface.commandQueue.makeCommandBuffer())
        drain.commit(); drain.waitUntilCompleted()
    }

    private struct LiveFixture {
        let renderer: MetalRenderer
        let scene: Scene
        let view: MTKView
        let window: NSWindow
        let driver: OutcomeDrawDriver
    }

    private func liveFixture(mode: RendererMode, asyncWorker: Bool, renderer supplied: MetalRenderer? = nil) throws -> LiveFixture {
        let renderer = try supplied ?? MetalRenderer()
        renderer.renderMode = mode
        renderer.usesAsyncRenderWorker = asyncWorker
        renderer.pathTracerBackend = .compute
        renderer.pathTracerMaximumDimension = 32
        let view = MTKView(frame: NSRect(x: 0, y: 0, width: 32, height: 32), device: renderer.device)
        view.isPaused = true
        view.enableSetNeedsDisplay = false
        view.autoResizeDrawable = false
        view.drawableSize = CGSize(width: 32, height: 32)
        let window = NSWindow(contentRect: view.frame, styleMask: .borderless, backing: .buffered, defer: false)
        window.contentView = view
        try renderer.attachTo(view: view)
        let scene = Scene()
        scene.addCamera(position: Vector3(0, 0, 4), lookAt: .zero)
        scene.addMesh(name: "Cube", mesh: Primitives.cube())
        let driver = OutcomeDrawDriver()
        view.delegate = driver
        return LiveFixture(renderer: renderer, scene: scene, view: view, window: window, driver: driver)
    }

    private func draw(_ fixture: LiveFixture) -> RenderFrameOutcome? {
        defer { fixture.driver.onDraw = nil }
        let done = expectation(description: "live callback")
        var results: [RenderFrameOutcome] = []
        fixture.driver.onDraw = {
            fixture.renderer.render(scene: fixture.scene, cameraOverride: nil) {
                results.append($0); done.fulfill()
            }
        }
        fixture.view.draw()
        wait(for: [done], timeout: 10)
        XCTAssertEqual(results.count, 1)
        return results.first
    }

}


@MainActor
private final class OutcomeDrawDriver: NSObject, MTKViewDelegate {
    var onDraw: (() -> Void)?
    func draw(in view: MTKView) { onDraw?() }
    func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {}
}

private final class MeshAllocationFault: Sendable {
    let device: MTLDevice
    private let state = Mutex<(count: Int, failure: Int?)>((0, nil))
    init(device: MTLDevice) { self.device = device }
    func arm(_ allocation: Int?) { state.withLock { $0 = (0, allocation) } }
    func allocate(_ bytes: UnsafeRawPointer, _ count: Int) -> MTLBuffer? {
        let reject = state.withLock { value in
            value.count += 1
            return value.count == value.failure
        }
        return reject ? nil : device.makeBuffer(bytes: bytes, length: count, options: .storageModeShared)
    }
}

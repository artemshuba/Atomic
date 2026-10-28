import AppKit
import MetalKit
import XCTest
@testable import AtomicBase

/// Integrated ownership checks; native activation and process-memory acceptance are separate probes.
@MainActor
final class RendererLifecycleStressTests: XCTestCase {
    func testCancellationAfterSubmittedSamplesCannotPublishAcrossReplacementAndTeardown() async throws {
        for cycle in 0..<6 {
            let renderer = try MetalRenderer()
            let runtime = try SceneRuntime(renderer: renderer)
            let original = fixtureScene()
            runtime.setScene(original.scene)
            renderer.renderMode = .pathTracer
            renderer.pathTracerBackend = .compute
            renderer.pathTracerSettings.samplingBudget = .fixedSamples(8)
            var samples: [Int] = []
            let task = Task { @MainActor in
                await renderer.renderPathTracerImage(scene: original.scene, camera: original.camera,
                    size: CGSize(width: 32, height: 32), options: RenderImageOptions()) { progress in
                    samples.append(progress.sampleCount)
                    if progress.sampleCount == 2 {
                        renderer.clearResourceCache()
                        runtime.setScene(self.fixtureScene().scene)
                        if cycle.isMultiple(of: 2) { runtime.teardown() }
                        withUnsafeCurrentTask { $0?.cancel() }
                    }
                    return true
                }
            }
            let image = await task.value
            XCTAssertNil(image, "Cancellation after real GPU work must never publish a partial success")
            XCTAssertEqual(samples, [1, 2])
            XCTAssertNotNil(renderer.lastRenderFailure)
            runtime.teardown()
            XCTAssertNil(runtime.renderLoop.scene)
            XCTAssertNil(renderer.makeRenderViewSurface(size: CGSize(width: 8, height: 8)))
        }
    }

    func testRepeatedLoadRegenerateResizeSurfaceRetirementAndTeardown() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal unavailable") }
        let backends: [(RendererMode, RayTracingBackend)] = device.supportsRaytracing
            ? [(.realtime, .compute), (.pathTracer, .compute), (.pathTracer, .hardware)]
            : [(.realtime, .compute), (.pathTracer, .compute)]
        for cycle in 0..<12 {
            let (mode, backend) = backends[cycle % backends.count]
            var owners: [RetiredLifecycleOwner] = []
            try autoreleasepool {
                let renderer = try MetalRenderer()
                renderer.renderMode = mode
                renderer.pathTracerBackend = backend
                renderer.pathTracerMaximumDimension = 64
                renderer.usesAsyncRenderWorker = cycle.isMultiple(of: 2)
                renderer.qualityPreset = cycle.isMultiple(of: 2) ? .performance : .balanced
                renderer.shadowSettings.mapSize = 64
                let runtime = try SceneRuntime(renderer: renderer)
                owners.append(RetiredLifecycleOwner("runtime", runtime))
                owners.append(RetiredLifecycleOwner("renderer", renderer))
                let first = fixtureScene()
                owners.append(RetiredLifecycleOwner("original scene", first.scene))
                owners.append(RetiredLifecycleOwner("original node", first.mesh))
                runtime.setScene(first.scene)
                let driver = LifecycleDrawDriver()
                var host = try hostedView(renderer: renderer, size: CGSize(width: 64, height: 48), driver: driver)
                defer { host.window.contentView = nil; host.window.close(); runtime.teardown() }
                XCTAssertEqual(draw(renderer: renderer, scene: first.scene, view: host.view, driver: driver), .presented)
                if mode == .pathTracer { XCTAssertEqual(renderer.stats.pathTracerResolvedBackend, backend) }

                // Regeneration/material edits exercise invalidation while the renderer remains alive.
                let mesh = try XCTUnwrap(first.mesh.getComponent(MeshComponent.self))
                mesh.mesh = Primitives.cube(size: 0.7)
                mesh.material = BasicMaterial(color: Vector3(0.2, 0.7, 0.4), roughness: 0.8)
                first.mesh.position.x = 0.2
                XCTAssertEqual(draw(renderer: renderer, scene: first.scene, view: host.view, driver: driver), .presented)

                let colors = [Vector3(1, 0, 0), Vector3(0, 1, 0), Vector3(0, 0, 1)]
                let surfaces = try colors.map { _ in
                    try XCTUnwrap(renderer.makeRenderViewSurface(size: CGSize(width: 32, height: 32)))
                }
                let gate = try XCTUnwrap(device.makeSharedEvent())
                let blocker = try XCTUnwrap(surfaces[0].commandQueue.makeCommandBuffer())
                blocker.encodeWaitForEvent(gate, value: 1)
                blocker.commit()
                defer { gate.signaledValue = 1; blocker.waitUntilCompleted() }
                for (index, surface) in surfaces.enumerated() {
                    owners.append(RetiredLifecycleOwner("surface \(index)", surface))
                    owners.append(RetiredLifecycleOwner("surface color \(index)", surface.colorTexture))
                    owners.append(RetiredLifecycleOwner("surface depth \(index)", surface.depthTexture))
                    first.scene.environment.background = .color(colors[index])
                    XCTAssertTrue(renderer.renderView(scene: first.scene, camera: first.camera, to: surface))
                    XCTAssertEqual(surface.revision, 1)
                }

                // Cache reclamation and scene replacement must not corrupt any admitted GPU reader.
                renderer.clearResourceCache()
                let replacement = fixtureScene()
                owners.append(RetiredLifecycleOwner("replacement scene", replacement.scene))
                runtime.setScene(replacement.scene)
                gate.signaledValue = 1
                for (index, surface) in surfaces.enumerated() {
                    let pixel = try cornerPixel(surface)
                    let expected: [UInt8] = index == 0 ? [0, 0, 255, 255]
                        : index == 1 ? [0, 255, 0, 255] : [255, 0, 0, 255]
                    XCTAssertEqual(pixel, expected, "Pending surface \(index) survived cache/scene replacement")
                    XCTAssertFalse(surface.isRenderInFlight)
                }

                // Replace the native host and its drawable size, then render the new scene through PT/raster.
                host.view.delegate = nil
                host.window.contentView = nil
                host.window.close()
                host = try hostedView(renderer: renderer, size: CGSize(width: 48, height: 64), driver: driver)
                renderer.qualityPreset = cycle.isMultiple(of: 2) ? .balanced : .performance
                renderer.shadowSettings.mapSize = 64
                XCTAssertEqual(draw(renderer: renderer, scene: replacement.scene, view: host.view, driver: driver), .presented)
                if mode == .pathTracer { XCTAssertEqual(renderer.stats.pathTracerResolvedBackend, backend) }
                runtime.teardown()
                runtime.teardown()
                XCTAssertNil(runtime.renderLoop.scene)
                XCTAssertNil(renderer.makeRenderViewSurface(size: CGSize(width: 8, height: 8)))
                XCTAssertFalse(renderer.renderView(scene: replacement.scene, camera: replacement.camera, to: surfaces[0]))
                XCTAssertEqual(surfaces.map(\.revision), [1, 1, 1])
                driver.onDraw = nil
                host.view.delegate = nil
            }
            let deadline = Date().addingTimeInterval(2)
            while owners.contains(where: { $0.object != nil }), Date() < deadline {
                RunLoop.current.run(until: Date().addingTimeInterval(0.01))
                autoreleasepool { }
            }
            XCTAssertEqual(owners.filter { $0.object != nil }.map(\.name), [], "Cycle \(cycle) retained retired owners")
        }
    }

    private func fixtureScene() -> (scene: Scene, camera: Node, mesh: Node) {
        let scene = Scene(environment: SceneEnvironment(background: .color(.zero), ambientLight: .none))
        let camera = scene.addCamera(position: Vector3(0, 0, 4), lookAt: .zero)
        let mesh = scene.addMesh(name: "Regenerated", mesh: Primitives.cube(size: 0.8),
            material: BasicMaterial(color: Vector3(0.7, 0.2, 0.1)))
        scene.addLight(type: .directional, intensity: 1, rotation: Vector3(-0.5, 0.4, 0))
        return (scene, camera, mesh)
    }

    private func hostedView(renderer: MetalRenderer, size: CGSize, driver: LifecycleDrawDriver) throws -> (window: NSWindow, view: MTKView) {
        let view = MTKView(frame: NSRect(origin: .zero, size: size), device: renderer.device)
        view.isPaused = true
        view.enableSetNeedsDisplay = false
        view.autoResizeDrawable = false
        view.drawableSize = size
        let window = NSWindow(contentRect: view.frame, styleMask: .borderless, backing: .buffered, defer: false)
        window.isReleasedWhenClosed = false
        window.contentView = view
        view.delegate = driver
        try renderer.attachTo(view: view)
        renderer.updateDrawableSize(to: size)
        return (window, view)
    }

    private func draw(renderer: MetalRenderer, scene: Scene, view: MTKView, driver: LifecycleDrawDriver) -> RenderFrameOutcome? {
        let done = expectation(description: "integrated lifecycle frame")
        var outcomes: [RenderFrameOutcome] = []
        driver.onDraw = {
            renderer.render(scene: scene, cameraOverride: nil) { outcomes.append($0); done.fulfill() }
        }
        view.draw()
        wait(for: [done], timeout: 15)
        driver.onDraw = nil
        XCTAssertEqual(outcomes.count, 1)
        return outcomes.first
    }

    private func cornerPixel(_ surface: RenderViewSurface) throws -> [UInt8] {
        let destination = try XCTUnwrap(surface.device.makeBuffer(length: 256, options: .storageModeShared))
        let command = try XCTUnwrap(surface.commandQueue.makeCommandBuffer())
        let blit = try XCTUnwrap(command.makeBlitCommandEncoder())
        blit.copy(from: surface.colorTexture, sourceSlice: 0, sourceLevel: 0,
                  sourceOrigin: MTLOrigin(x: 0, y: 0, z: 0), sourceSize: MTLSize(width: 1, height: 1, depth: 1),
                  to: destination, destinationOffset: 0, destinationBytesPerRow: 256, destinationBytesPerImage: 256)
        blit.endEncoding()
        command.commit()
        command.waitUntilCompleted()
        XCTAssertEqual(command.status, .completed)
        XCTAssertNil(command.error)
        return Array(UnsafeBufferPointer(start: destination.contents().assumingMemoryBound(to: UInt8.self), count: 4))
    }
}

private final class RetiredLifecycleOwner {
    let name: String
    weak var object: AnyObject?
    init(_ name: String, _ object: AnyObject) { self.name = name; self.object = object }
}

@MainActor
private final class LifecycleDrawDriver: NSObject, MTKViewDelegate {
    var onDraw: (() -> Void)?
    func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {}
    func draw(in view: MTKView) { onDraw?() }
}

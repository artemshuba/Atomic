import MetalKit
import XCTest
@testable import AtomicBase

@MainActor
final class RendererOwnershipRegressionTests: XCTestCase {
    func testDelayedRenderSurfacesKeepTheirOwnLightAndTileSnapshots() throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Metal unavailable") }
        let renderer = try MetalRenderer()
        let scene = Scene(environment: SceneEnvironment(background: .color(.zero), ambientLight: .none))
        let camera = scene.addCamera(position: Vector3(0, 0, 4), lookAt: .zero)
        scene.addMesh(name: "Receiver", mesh: Primitives.quad(size: 3),
                      material: BasicMaterial(color: Vector3(1, 1, 1), roughness: 1))
        let lightNode = scene.addLight(type: .point, color: Vector3(1, 0, 0), intensity: 5,
                                       range: 8, position: Vector3(-1, 0, 2))
        let light = try XCTUnwrap(lightNode.getComponent(LightComponent.self))
        let reference = try XCTUnwrap(renderer.makeRenderViewSurface(size: CGSize(width: 48, height: 48)))
        let first = try XCTUnwrap(renderer.makeRenderViewSurface(size: CGSize(width: 48, height: 48)))
        let second = try XCTUnwrap(renderer.makeRenderViewSurface(size: CGSize(width: 48, height: 48)))
        XCTAssertTrue(renderer.renderView(scene: scene, camera: camera, to: reference))
        let expectedRed = try readBGRA8(surface: reference)
        light.color = Vector3(0, 1, 0)
        lightNode.position.x = 1
        XCTAssertTrue(renderer.renderView(scene: scene, camera: camera, to: reference))
        let expectedGreen = try readBGRA8(surface: reference)
        let center = (24 * 48 + 24) * 4
        XCTAssertGreaterThan(expectedRed[center + 2], 80)
        XCTAssertEqual(expectedRed[center + 1], 0)
        XCTAssertGreaterThan(expectedGreen[center + 1], 80)
        XCTAssertEqual(expectedGreen[center + 2], 0)

        let gate = try XCTUnwrap(renderer.device.makeSharedEvent())
        let blocker = try XCTUnwrap(first.commandQueue.makeCommandBuffer())
        blocker.encodeWaitForEvent(gate, value: 1)
        blocker.commit()
        defer {
            gate.signaledValue = 1
            blocker.waitUntilCompleted()
        }
        light.color = Vector3(1, 0, 0)
        lightNode.position.x = -1
        XCTAssertTrue(renderer.renderView(scene: scene, camera: camera, to: first))
        light.color = Vector3(0, 1, 0)
        lightNode.position.x = 1
        XCTAssertTrue(renderer.renderView(scene: scene, camera: camera, to: second))
        XCTAssertTrue(first.isRenderInFlight)
        XCTAssertTrue(second.isRenderInFlight)
        gate.signaledValue = 1
        XCTAssertEqual(try readBGRA8(surface: first), expectedRed,
                       "A later surface must not overwrite the first pending surface's CPU light/tile buffers")
        XCTAssertEqual(try readBGRA8(surface: second), expectedGreen)
    }

    #if DEBUG
    func testResourceMutationsDrainAdmittedEncodingBeforeReturning() throws {
        let operations: [(String, (MetalRenderer) -> Void)] = [
            ("PT dimension", { $0.pathTracerMaximumDimension = 64 }),
            ("drawable resize", { $0.updateDrawableSize(to: CGSize(width: 64, height: 48)) }),
            ("shadow dimensions", { $0.shadowSettings.mapSize = 512 }),
            ("cache reset", { $0.clearResourceCache() }),
            ("teardown", { $0.teardown() })
        ]
        for (name, mutate) in operations {
            let renderer = try MetalRenderer()
            let scene = Scene()
            let cameraNode = scene.addCamera(position: Vector3(0, 0, 4), lookAt: .zero)
            let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
            let snapshot = RenderFrameSnapshot.make(scene: scene, camera: camera)
            let entered = DispatchSemaphore(value: 0)
            let release = DispatchSemaphore(value: 0)
            let state = OwnershipProbeState()
            let completion = expectation(description: "\(name) worker completion")
            XCTAssertTrue(renderer.debugSubmitOwnershipProbe(snapshot: snapshot, body: {
                entered.signal()
                release.wait()
                state.markFinished()
            }, completion: { completion.fulfill() }))
            XCTAssertEqual(entered.wait(timeout: .now() + 2), .success)
            // A separate queue releases the worker, so a correct MainActor barrier can block here
            // without needing a MainActor callback. Always release even if the assertion fails.
            defer { release.signal() }
            DispatchQueue.global().asyncAfter(deadline: .now() + 0.05) { release.signal() }
            mutate(renderer)
            XCTAssertTrue(state.finished, "\(name) returned before the admitted worker finished")
            wait(for: [completion], timeout: 2)
        }
    }
    #endif

    func testLateLiveCompletionCannotRepublishAfterResourceReset() throws {
        for mode in [RendererMode.realtime, .pathTracer] {
            let renderer = try MetalRenderer()
            renderer.renderMode = mode
            renderer.pathTracerBackend = .compute
            renderer.pathTracerMaximumDimension = 32
            let view = MTKView(frame: NSRect(x: 0, y: 0, width: 64, height: 64), device: renderer.device)
            view.isPaused = true
            view.enableSetNeedsDisplay = false
            view.autoResizeDrawable = false
            view.drawableSize = CGSize(width: 64, height: 64)
            let window = NSWindow(contentRect: view.frame, styleMask: .borderless, backing: .buffered, defer: false)
            window.contentView = view
            defer { window.contentView = nil }
            try renderer.attachTo(view: view)
            let scene = Scene()
            scene.addCamera(position: Vector3(0, 0, 4), lookAt: .zero)
            scene.addMesh(name: "Pending", mesh: Primitives.cube())
            let driver = OwnershipDrawDriver()
            view.delegate = driver
            let done = expectation(description: "\(mode) live completion")
            driver.onDraw = { renderer.render(scene: scene, cameraOverride: nil) { _ in done.fulfill() } }
            view.draw()
            renderer.clearResourceCache()
            let resetFrameIndex = renderer.stats.frameIndex
            XCTAssertEqual(renderer.stats.pathTracerSampleCount, 0)
            wait(for: [done], timeout: 10)
            XCTAssertEqual(renderer.stats.frameIndex, resetFrameIndex, "A pre-reset frame cannot republish its stats")
            XCTAssertEqual(renderer.stats.pathTracerSampleCount, 0)
            renderer.teardown()
        }
    }

    func testTeardownIsTerminalForSurfaceAllocationAndSubmission() throws {
        let renderer = try MetalRenderer()
        let surface = try XCTUnwrap(renderer.makeRenderViewSurface(size: CGSize(width: 32, height: 32)))
        let scene = Scene()
        let camera = scene.addCamera(position: Vector3(0, 0, 4), lookAt: .zero)
        scene.addMesh(name: "Cube", mesh: Primitives.cube())
        renderer.teardown()
        renderer.teardown()
        XCTAssertNil(renderer.makeRenderViewSurface(size: CGSize(width: 32, height: 32)))
        XCTAssertFalse(renderer.renderView(scene: scene, camera: camera, to: surface))
        XCTAssertEqual(surface.revision, 0)
    }

    func testSurfaceAdmissionIsBoundedAndReleasedAfterGPUCompletionOrAbandonment() throws {
        let renderer = try MetalRenderer()
        let scene = Scene()
        let camera = scene.addCamera(position: Vector3(0, 0, 4), lookAt: .zero)
        scene.addMesh(name: "Cube", mesh: Primitives.cube())
        let surfaces = try (0..<4).map { _ in
            try XCTUnwrap(renderer.makeRenderViewSurface(size: CGSize(width: 32, height: 32)))
        }
        // Missing camera rejects before submission and must not consume shared capacity.
        for _ in 0..<8 { XCTAssertFalse(renderer.renderView(scene: scene, camera: Node(), to: surfaces[0])) }
        let gate = try XCTUnwrap(renderer.device.makeSharedEvent())
        let blocker = try XCTUnwrap(surfaces[0].commandQueue.makeCommandBuffer())
        blocker.encodeWaitForEvent(gate, value: 1)
        blocker.commit()
        defer { gate.signaledValue = 1; blocker.waitUntilCompleted() }
        for index in 0..<3 { XCTAssertTrue(renderer.renderView(scene: scene, camera: camera, to: surfaces[index])) }
        XCTAssertFalse(renderer.renderView(scene: scene, camera: camera, to: surfaces[0]), "Same-surface admission is exclusive")
        XCTAssertFalse(renderer.renderView(scene: scene, camera: camera, to: surfaces[3]), "Three pending surface slots are bounded")
        XCTAssertEqual(surfaces.map(\.revision), [1, 1, 1, 0])
        gate.signaledValue = 1
        _ = try readBGRA8(surface: surfaces[2])
        for surface in surfaces {
            XCTAssertTrue(renderer.renderView(scene: scene, camera: camera, to: surface))
            _ = try readBGRA8(surface: surface)
        }
        XCTAssertEqual(surfaces.map(\.revision), [2, 2, 2, 1])
    }

    func testPendingSurfaceSurvivesLiveEncodingAndTeardown() throws {
        for mode in [RendererMode.realtime, .pathTracer] {
            let renderer = try MetalRenderer()
            renderer.renderMode = mode
            renderer.pathTracerBackend = .compute
            renderer.pathTracerMaximumDimension = 32
            let scene = Scene(environment: SceneEnvironment(background: .color(.zero), ambientLight: .none))
            let camera = scene.addCamera(position: Vector3(0, 0, 4), lookAt: .zero)
            scene.addMesh(name: "Receiver", mesh: Primitives.quad(size: 3), material: BasicMaterial(color: Vector3(1, 1, 1)))
            let light = try XCTUnwrap(scene.addLight(type: .point, color: Vector3(1, 0, 0), intensity: 5,
                range: 8, position: Vector3(0, 0, 2)).getComponent(LightComponent.self))
            let surface = try XCTUnwrap(renderer.makeRenderViewSurface(size: CGSize(width: 32, height: 32)))
            XCTAssertTrue(renderer.renderView(scene: scene, camera: camera, to: surface))
            let expected = try readBGRA8(surface: surface)
            let view = MTKView(frame: NSRect(x: 0, y: 0, width: 32, height: 32), device: renderer.device)
            view.isPaused = true
            view.enableSetNeedsDisplay = false
            view.autoResizeDrawable = false
            view.drawableSize = CGSize(width: 32, height: 32)
            let window = NSWindow(contentRect: view.frame, styleMask: .borderless, backing: .buffered, defer: false)
            window.contentView = view
            defer { window.contentView = nil }
            try renderer.attachTo(view: view)
            let gate = try XCTUnwrap(renderer.device.makeSharedEvent())
            let blocker = try XCTUnwrap(surface.commandQueue.makeCommandBuffer())
            blocker.encodeWaitForEvent(gate, value: 1)
            blocker.commit()
            defer { gate.signaledValue = 1; blocker.waitUntilCompleted() }
            XCTAssertTrue(renderer.renderView(scene: scene, camera: camera, to: surface))
            light.color = Vector3(0, 1, 0)
            let done = expectation(description: "Interleaved \(mode) callback")
            let driver = OwnershipDrawDriver()
            view.delegate = driver
            driver.onDraw = { renderer.render(scene: scene, cameraOverride: nil) { _ in done.fulfill() } }
            view.draw()
            renderer.teardown()
            gate.signaledValue = 1
            wait(for: [done], timeout: 10)
            XCTAssertEqual(try readBGRA8(surface: surface), expected)
            XCTAssertFalse(surface.isRenderInFlight)
            XCTAssertEqual(renderer.stats.pathTracerSampleCount, 0)
        }
    }

    private func readBGRA8(surface: RenderViewSurface) throws -> [UInt8] {
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: surface.colorTexture.pixelFormat,
            width: surface.width,
            height: surface.height,
            mipmapped: false
        )
        descriptor.storageMode = .shared
        descriptor.usage = [.shaderRead]
        let readback = try XCTUnwrap(surface.device.makeTexture(descriptor: descriptor))
        let commandBuffer = try XCTUnwrap(surface.commandQueue.makeCommandBuffer())
        let blit = try XCTUnwrap(commandBuffer.makeBlitCommandEncoder())
        blit.copy(
            from: surface.colorTexture,
            sourceSlice: 0,
            sourceLevel: 0,
            sourceOrigin: MTLOrigin(x: 0, y: 0, z: 0),
            sourceSize: MTLSize(width: surface.width, height: surface.height, depth: 1),
            to: readback,
            destinationSlice: 0,
            destinationLevel: 0,
            destinationOrigin: MTLOrigin(x: 0, y: 0, z: 0)
        )
        blit.endEncoding()
        commandBuffer.commit()
        commandBuffer.waitUntilCompleted()

        let bytesPerRow = surface.width * 4
        var pixels = [UInt8](repeating: 0, count: bytesPerRow * surface.height)
        pixels.withUnsafeMutableBytes { bytes in
            guard let baseAddress = bytes.baseAddress else { return }
            readback.getBytes(
                baseAddress,
                bytesPerRow: bytesPerRow,
                from: MTLRegionMake2D(0, 0, surface.width, surface.height),
                mipmapLevel: 0
            )
        }
        return pixels
    }
}

private final class OwnershipProbeState: @unchecked Sendable {
    private let lock = NSLock()
    private var value = false
    func markFinished() { lock.lock(); value = true; lock.unlock() }
    var finished: Bool { lock.lock(); defer { lock.unlock() }; return value }
}

@MainActor
private final class OwnershipDrawDriver: NSObject, MTKViewDelegate {
    var onDraw: (() -> Void)?
    func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {}
    func draw(in view: MTKView) { onDraw?() }
}

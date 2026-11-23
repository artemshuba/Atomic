import Metal
import XCTest
@testable import AtomicBase

/// A raster still lets the main actor go while the GPU renders it, and nothing that happens meanwhile
/// reaches its pixels.
@MainActor
final class OffscreenStillSuspensionTests: XCTestCase {
    private static let size = CGSize(width: 32, height: 32)

    /// Holds a renderer's GPU work back: what is committed after it waits for ``open()``.
    @MainActor
    private final class GPUGate {
        private let event: MTLSharedEvent
        private let blocker: MTLCommandBuffer

        init(_ renderer: MetalRenderer) throws {
            let surface = try XCTUnwrap(renderer.makeRenderViewSurface(size: OffscreenStillSuspensionTests.size))
            event = try XCTUnwrap(renderer.device.makeSharedEvent())
            blocker = try XCTUnwrap(surface.commandQueue.makeCommandBuffer())
            blocker.encodeWaitForEvent(event, value: 1)
            blocker.commit()
        }

        isolated deinit {
            event.signaledValue = 1
        }

        func open() {
            event.signaledValue = 1
        }
    }

    /// An unlit cube of `color`.
    private static func scene(_ color: Vector3) -> (scene: Scene, camera: Node) {
        let scene = Scene()
        let camera = scene.addCamera(position: Vector3(0, 0, 4), lookAt: .zero)
        scene.activeCamera = camera
        scene.addMesh(name: "Cube", mesh: Primitives.cube(),
                      material: BasicMaterial(color: color, isEmissive: true, lightingEnabled: false))
        return (scene, camera)
    }

    /// A white cube under `count` point lights of `color`: the lights live in the stills' buffer slot.
    private static func litScene(_ color: Vector3, count: Int) -> (scene: Scene, camera: Node) {
        let scene = Scene()
        let camera = scene.addCamera(position: Vector3(0, 0, 4), lookAt: .zero)
        scene.activeCamera = camera
        scene.addMesh(name: "Cube", mesh: Primitives.cube(), material: BasicMaterial(color: Vector3(1, 1, 1)))
        for index in 0..<count {
            scene.addLight(name: "Light \(index)", type: .point, color: color, intensity: 0.5, range: 10,
                           position: Vector3(Float(index) * 0.2, 0.5, 2))
        }
        return (scene, camera)
    }

    private static func center(_ image: RenderedImage) -> [UInt8] {
        let offset = (image.height / 2 * image.width + image.width / 2) * 4
        return Array(image.rgba8Pixels[offset..<offset + 3])
    }

    private static func still(_ subject: (scene: Scene, camera: Node), on renderer: MetalRenderer) async -> RenderedImage? {
        await renderer.renderImage(scene: subject.scene, camera: subject.camera, size: size, supersampleFactor: 2)
    }

    /// Lets every task that can run without the GPU run.
    private static func settle() async throws {
        for _ in 0..<20 { await Task.yield() }
        try await Task.sleep(for: .milliseconds(50))
    }

    func testTheMainActorIsFreeWhileTheGPUWorks() async throws {
        let renderer = try MetalRenderer()
        defer { renderer.teardown() }
        let subject = Self.scene(Vector3(1, 0, 0))
        let gate = try GPUGate(renderer)
        var finished = false
        let task = Task { @MainActor in
            let image = await Self.still(subject, on: renderer)
            finished = true
            return image
        }

        try await Self.settle()
        XCTAssertFalse(finished, "the GPU has not run yet")

        gate.open()
        let image = await task.value
        XCTAssertEqual(Self.center(try XCTUnwrap(image)), [255, 0, 0])
        XCTAssertTrue(renderer.lastOffscreenRasterStats.didRenderFrame)
        XCTAssertEqual(renderer.lastOffscreenRasterStats.frameStatus, .rendered)
    }

    /// Stills asked for at once share one buffer slot; each still gets its own scene's pixels.
    func testStillsAskedForAtOnceDoNotMix() async throws {
        let renderer = try MetalRenderer()
        defer { renderer.teardown() }
        let colors = [Vector3(1, 0, 0), Vector3(0, 1, 0), Vector3(0, 0, 1), Vector3(1, 1, 0)]
        let subjects = colors.enumerated().map { Self.litScene($1, count: 1 + $0) }
        var alone: [[UInt8]] = []
        for subject in subjects {
            let image = await Self.still(subject, on: renderer)
            alone.append(try XCTUnwrap(image).rgba8Pixels)
        }
        XCTAssertEqual(Set(alone).count, alone.count, "each scene looks its own way")

        let gate = try GPUGate(renderer)
        let tasks = (0..<12).map { index in
            Task { @MainActor in await Self.still(subjects[index % subjects.count], on: renderer) }
        }
        try await Self.settle()
        gate.open()

        for (index, task) in tasks.enumerated() {
            let image = await task.value
            XCTAssertEqual(try XCTUnwrap(image).rgba8Pixels, alone[index % alone.count], "still \(index)")
        }
    }

    /// The still holds what it encoded: the scene, the camera and the settings may change under it.
    func testChangesWhileTheGPUWorksDoNotReachTheStill() async throws {
        let renderer = try MetalRenderer()
        defer { renderer.teardown() }
        let subject = Self.scene(Vector3(1, 0, 0))
        let unchanged = await Self.still(subject, on: renderer)
        let gate = try GPUGate(renderer)
        let task = Task { @MainActor in await Self.still(subject, on: renderer) }
        try await Self.settle()

        subject.camera.position = Vector3(50, 0, 4)
        renderer.exposure = 4
        renderer.clearResourceCache()
        gate.open()

        let image = await task.value
        XCTAssertEqual(try XCTUnwrap(image).rgba8Pixels, try XCTUnwrap(unchanged).rgba8Pixels)
    }

    /// Render views and live frames go on while a still is on the GPU, and neither spoils the other.
    func testViewsRenderWhileAStillIsOnTheGPU() async throws {
        let renderer = try MetalRenderer()
        defer { renderer.teardown() }
        let red = Self.litScene(Vector3(1, 0, 0), count: 4)
        let green = Self.litScene(Vector3(0, 1, 0), count: 2)
        let redAlone = await Self.still(red, on: renderer)
        let greenAlone = await renderer.renderAccumulatedImage(scene: green.scene, camera: green.camera, size: Self.size, frames: 3)
        let surface = try XCTUnwrap(renderer.makeRenderViewSurface(size: Self.size))

        let gate = try GPUGate(renderer)
        let still = Task { @MainActor in await Self.still(red, on: renderer) }
        try await Self.settle()
        XCTAssertTrue(renderer.renderView(scene: green.scene, camera: green.camera, to: surface))
        let live = Task { @MainActor in
            await renderer.renderAccumulatedImage(scene: green.scene, camera: green.camera, size: Self.size, frames: 3)
        }
        try await Self.settle()
        gate.open()

        let stillImage = await still.value
        let liveImage = await live.value
        XCTAssertEqual(try XCTUnwrap(stillImage).rgba8Pixels, try XCTUnwrap(redAlone).rgba8Pixels)
        XCTAssertEqual(Self.center(try XCTUnwrap(liveImage)), Self.center(try XCTUnwrap(greenAlone)))
    }

    /// Cancelling a still drops its image and nothing else: the renderer keeps its caches and goes on.
    func testCancellingDropsOnlyTheImage() async throws {
        let renderer = try MetalRenderer()
        defer { renderer.teardown() }
        let subject = Self.scene(Vector3(1, 0, 0))
        _ = await Self.still(subject, on: renderer)
        let cached = renderer.resourceCacheEntryCounts.meshGenerations
        XCTAssertGreaterThan(cached, 0)

        let gate = try GPUGate(renderer)
        let onGPU = Task { @MainActor in await Self.still(subject, on: renderer) }
        let waiting = Task { @MainActor in await Self.still(subject, on: renderer) }
        try await Self.settle()
        onGPU.cancel()
        waiting.cancel()
        gate.open()

        let cancelled = [await onGPU.value, await waiting.value]
        XCTAssertTrue(cancelled.allSatisfy { $0 == nil })
        XCTAssertEqual(renderer.lastRenderFailure?.stage, "raster still cancellation")
        XCTAssertEqual(renderer.resourceCacheEntryCounts.meshGenerations, cached, "no cache is dropped")

        let next = await Self.still(subject, on: renderer)
        XCTAssertEqual(Self.center(try XCTUnwrap(next)), [255, 0, 0])
        XCTAssertNil(renderer.lastRenderFailure)
    }

    /// A failed still passes the turn on, and one waiting when the renderer is torn down ends empty-handed.
    func testAFailedOrTornDownStillPassesTheTurnOn() async throws {
        let renderer = try MetalRenderer()
        let subject = Self.scene(Vector3(1, 0, 0))
        let failure = RenderFailure(stage: "raster still", message: "Injected GPU failure")
        let gate = try GPUGate(renderer)
        renderer.commandCompletionPolicy.failureOverride = { _ in failure }
        let failing = Task { @MainActor in await Self.still(subject, on: renderer) }
        try await Self.settle()
        renderer.commandCompletionPolicy = .init()
        let next = Task { @MainActor in await Self.still(subject, on: renderer) }
        try await Self.settle()
        gate.open()
        let failed = await failing.value
        XCTAssertNil(failed)
        let recovered = await next.value
        XCTAssertEqual(Self.center(try XCTUnwrap(recovered)), [255, 0, 0])

        let secondGate = try GPUGate(renderer)
        let committed = Task { @MainActor in await Self.still(subject, on: renderer) }
        let waiting = Task { @MainActor in await Self.still(subject, on: renderer) }
        try await Self.settle()
        renderer.teardown()
        secondGate.open()
        let finished = await committed.value
        XCTAssertNotNil(finished, "its commands were already on the GPU")
        let refused = await waiting.value
        XCTAssertNil(refused, "a torn-down renderer encodes nothing")
    }
}

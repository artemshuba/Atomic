import Metal
import Synchronization
import XCTest
@testable import AtomicBase

/// A direct view's frames from its source to the GPU (Photon P1b), step by step with stand-in drawables:
/// the stock picture, nonblocking admission, and what happens to a frame when the surface, the pipelines or
/// the view itself change while it is being encoded.
@MainActor
final class DirectFrameDriverTests: XCTestCase {
    private static let width = 64
    private static let height = 48
    private static let timeout: TimeInterval = 20

    /// A drawable that is a texture. It can hold its frame on the GPU until `gate` reaches `gateValue`.
    private struct TestDrawable: DirectDrawable {
        let texture: MTLTexture
        var gate: MTLSharedEvent?
        var gateValue: UInt64 = 0

        func present(with commandBuffer: MTLCommandBuffer, frameID: UInt64,
                     observer: @escaping @Sendable (RenderPresentationSample) -> Void) {
            if let gate { commandBuffer.encodeWaitForEvent(gate, value: gateValue) }
        }
    }

    /// What a test's source answers with, and the ticks it was asked for.
    private final class Script: Sendable {
        private struct State {
            var frame: DirectRenderFrame?
            var isAnimating = false
            var ticks: [DirectFrameTick] = []
        }

        private let state = Mutex(State())

        var ticks: [DirectFrameTick] { state.withLock { $0.ticks } }

        func show(_ frame: DirectRenderFrame?, isAnimating: Bool = false) {
            state.withLock {
                $0.frame = frame
                $0.isAnimating = isAnimating
            }
        }

        func step(_ tick: DirectFrameTick) -> DirectFrameStep? {
            state.withLock { state in
                state.ticks.append(tick)
                return state.frame.map { DirectFrameStep(frame: $0, isAnimating: state.isAnimating) }
            }
        }
    }

    /// A driver with its renderer, script and log.
    private struct Rig {
        let renderer: MetalRenderer
        let driver: DirectFrameDriver
        let script: Script
        let log: DirectFrameEventLog
        let frame: DirectRenderFrame
        let ticket: ResourcePreparationTicket
    }

    // MARK: Helpers

    /// A triangle facing the camera before a floor, under a sun that casts shadows.
    private func makeFrame(_ meshes: [Mesh]) -> DirectRenderFrame {
        let material = RasterMaterialSnapshot.basic(
            RenderBasicMaterialSnapshot(surface: SurfaceProperties(baseColor: Vector3(0.9, 0.4, 0.2))))
        let matrices = [Matrix4x4.translation(Vector3(0, 0, -3)), Matrix4x4.translation(Vector3(0, -1, -3))]
        return DirectRenderFrame(
            camera: DirectRenderCamera(worldMatrix: .identity(), projection: CameraProjection(fieldOfViewYDegrees: 60)),
            items: zip(meshes, matrices).enumerated().map { index, pair in
                DirectRenderItem(id: UInt64(index + 1), mesh: DirectRenderMesh(pair.0), material: material,
                                 worldMatrix: pair.1)
            },
            lights: [RenderLight(type: .directional, position: .zero,
                                 direction: Vector3(-0.3, -1, -0.4).normalized(), color: Vector3(1, 1, 1),
                                 intensity: 2, range: 0, castsShadows: true)],
            environment: SceneEnvironment(background: .color(Vector3(0.1, 0.2, 0.3), colorEncoding: .linear),
                                          ambientLight: .color(Vector3(0.3, 0.3, 0.3))))
    }

    private static func triangle() -> Mesh {
        let normal = Vector3(0, 0, 1)
        let white = Vector3(1, 1, 1)
        return Mesh(vertices: [
            Vertex(position: Vector3(-1, -1, 0), color: white, normal: normal),
            Vertex(position: Vector3(1, -1, 0), color: white, normal: normal),
            Vertex(position: Vector3(0, 1, 0), color: white, normal: normal),
        ])
    }

    /// A visible view with its first pipelines and its meshes ready, and a frame requested.
    private func makeRig(sampleCount: Int = 1, passes: DirectPassGraph = DirectPassGraph(),
                         admission: DirectFrameAdmission? = nil,
                         renderer: MetalRenderer? = nil) async throws -> Rig {
        let renderer = try renderer ?? MetalRenderer()
        let meshes = [Self.triangle(), Primitives.cube(size: 1)]
        let ticket = renderer.prepareResources(for: ResourcePreparationRequest(meshes: meshes), priority: .high)
        try await ticket.value
        let script = Script()
        let log = DirectFrameEventLog()
        let frame = makeFrame(meshes)
        script.show(frame)
        let driver = try renderer.makeDirectFrameDriver(
            setup: DirectRenderSetup(sampleCount: sampleCount, passes: passes), admission: admission,
            source: { script.step($0) },
            eventHandler: { log.record($0) })
        addTeardownBlock { @MainActor in
            driver.retire()
            renderer.teardown()
        }

        driver.updateSurface(width: Self.width, height: Self.height, isVisible: true)
        try await wait("the first pipelines") { driver.passGeneration == 1 }
        return Rig(renderer: renderer, driver: driver, script: script, log: log, frame: frame, ticket: ticket)
    }

    /// A host shader material of one flat colour.
    private func makeShaderMaterial(on device: MTLDevice) async throws -> MetalShaderMaterialDefinition {
        let source = try ShaderMaterialABISource.vertexHeader() + """

            fragment float4 f_test_flat(ShaderMaterialVertex in [[stage_in]],
                                        constant ShaderMaterialParameters& params [[buffer(5)]]) {
                return float4(0.2, 0.4, 0.6, 1.0);
            }
            """
        let library = try await device.makeLibrary(source: source, options: nil)
        return MetalShaderMaterialDefinition(shaderID: "p1b", fragmentFunctionName: "f_test_flat", library: library)
    }

    private func makeTexture(_ rig: Rig, width: Int = width, height: Int = height) throws -> MTLTexture {
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: rig.driver.resources.colorPixelFormat, width: width, height: height, mipmapped: false)
        descriptor.usage = .renderTarget
        descriptor.storageMode = .shared
        return try XCTUnwrap(rig.renderer.device.makeTexture(descriptor: descriptor))
    }

    /// Waits without holding the main actor until `condition` is true.
    private func wait(_ what: String, until condition: () -> Bool) async throws {
        let deadline = Date(timeIntervalSinceNow: Self.timeout)
        while !condition() {
            guard Date() < deadline else { return XCTFail("timed out waiting for \(what)") }
            try await Task.sleep(for: .milliseconds(2))
        }
    }

    /// The drawable's pixels as RGBA.
    private func pixels(of texture: MTLTexture) -> [UInt8] {
        var bytes = [UInt8](repeating: 0, count: texture.width * texture.height * 4)
        texture.getBytes(&bytes, bytesPerRow: texture.width * 4,
                         from: MTLRegionMake2D(0, 0, texture.width, texture.height), mipmapLevel: 0)
        for index in stride(from: 0, to: bytes.count, by: 4) { bytes.swapAt(index, index + 2) }
        return bytes
    }

    // MARK: The picture

    func testALiveFrameIsTheStockStillOfTheSameValues() async throws {
        let rig = try await makeRig()
        let texture = try makeTexture(rig)
        let still = await rig.renderer.renderImage(
            rig.frame, size: CGSize(width: Self.width, height: Self.height),
            options: RenderImageOptions(supersampleFactor: 1, includesPostProcessing: false))
        let expected = try XCTUnwrap(still, "\(String(describing: rig.renderer.lastRenderFailure))").rgba8Pixels

        XCTAssertFalse(rig.driver.step(into: TestDrawable(texture: texture), presentationTime: 1))
        try await wait("the GPU") { rig.log.completed.count == 1 }

        let actual = pixels(of: texture)
        let differing = zip(actual, expected).filter { $0 != $1 }.count
        XCTAssertEqual(actual.count, expected.count)
        XCTAssertEqual(differing, 0, "the live frame and the still differ")
        XCTAssertGreaterThan(Set(expected).count, 8, "the picture shows something")
        XCTAssertNil(rig.log.completed[0].failure)
        XCTAssertEqual(rig.driver.leaseCount, 0)
    }

    func testAMultisampledFrameDrawsIntoTheDrawable() async throws {
        let rig = try await makeRig(sampleCount: 4)
        let texture = try makeTexture(rig)

        _ = rig.driver.step(into: TestDrawable(texture: texture), presentationTime: 1)
        try await wait("the GPU") { rig.log.completed.count == 1 }

        XCTAssertNil(rig.log.completed[0].failure)
        XCTAssertGreaterThan(Set(pixels(of: texture)).count, 8)
    }

    func testAnAtmosphereTheViewCannotDrawDoesNotDarkenIt() async throws {
        let renderer = try MetalRenderer()
        let rig = try await makeRig(renderer: renderer)
        let plain = try makeTexture(rig)
        let underAtmosphere = try makeTexture(rig)

        _ = rig.driver.step(into: TestDrawable(texture: plain), presentationTime: 1)
        renderer.atmosphere.isEnabled = true
        rig.driver.updateLook(renderer.directViewLook)
        _ = rig.driver.step(into: TestDrawable(texture: underAtmosphere), presentationTime: 2)
        try await wait("the GPU") { rig.log.completed.count == 2 }

        XCTAssertEqual(pixels(of: plain), pixels(of: underAtmosphere))
    }

    // MARK: Pacing

    func testMotionIsMeasuredByPresentationAndStartsAnewAfterARest() async throws {
        let rig = try await makeRig()
        let drawable = TestDrawable(texture: try makeTexture(rig))
        rig.script.show(rig.frame, isAnimating: true)

        XCTAssertTrue(rig.driver.step(into: drawable, presentationTime: 10), "it moves: come back")
        try await wait("the GPU") { rig.driver.leaseCount == 0 }
        XCTAssertTrue(rig.driver.step(into: drawable, presentationTime: 10.02))
        try await wait("the GPU") { rig.driver.leaseCount == 0 }
        rig.script.show(rig.frame)
        XCTAssertFalse(rig.driver.step(into: drawable, presentationTime: 15), "it rests")
        try await wait("the GPU") { rig.driver.leaseCount == 0 }
        XCTAssertFalse(rig.driver.step(into: drawable, presentationTime: 15.01), "nothing is due")
        rig.driver.setNeedsFrame()
        _ = rig.driver.step(into: drawable, presentationTime: 15.02)

        let elapsed = rig.script.ticks.map(\.elapsedTime)
        XCTAssertEqual(elapsed.count, 4, "a rest asks for nothing")
        for (actual, expected) in zip(elapsed, [0, 0.02, DirectFrameTick.maximumElapsedTime, 0]) {
            XCTAssertEqual(actual, expected, accuracy: 1e-9)
        }
    }

    func testARequestMadeWhileAFrameIsEncodedAsksForAnother() async throws {
        let rig = try await makeRig()
        let drawable = TestDrawable(texture: try makeTexture(rig))
        rig.driver.encodedFrameHook = { [driver = rig.driver] in driver.setNeedsFrame() }

        XCTAssertTrue(rig.driver.step(into: drawable, presentationTime: 1))
    }

    // MARK: Admission

    func testABusyViewReturnsAtOnceAndGoesOnWhenTheGPUIsDone() async throws {
        let rig = try await makeRig()
        let gate = try XCTUnwrap(rig.renderer.device.makeSharedEvent())
        rig.script.show(rig.frame, isAnimating: true)
        for value in 1...2 as ClosedRange<UInt64> {
            let drawable = TestDrawable(texture: try makeTexture(rig), gate: gate, gateValue: value)
            XCTAssertTrue(rig.driver.step(into: drawable, presentationTime: Double(value)))
        }
        XCTAssertEqual(rig.driver.leaseCount, 2)

        let free = TestDrawable(texture: try makeTexture(rig))
        let start = ProcessInfo.processInfo.systemUptime
        XCTAssertTrue(rig.driver.step(into: free, presentationTime: 3), "the request stays")
        XCTAssertLessThan(ProcessInfo.processInfo.systemUptime - start, 0.05, "nothing waits for the GPU")
        XCTAssertEqual(rig.log.postponements, [.busy])
        XCTAssertEqual(rig.script.ticks.count, 2, "no frame is made that cannot be drawn")

        gate.signaledValue = 1
        try await wait("a slot") { rig.driver.leaseCount == 1 }
        XCTAssertTrue(rig.driver.step(into: free, presentationTime: 4))
        gate.signaledValue = 2
        try await wait("every slot") { rig.driver.leaseCount == 0 }
        XCTAssertEqual(rig.log.submitted.map(\.frameID), [1, 2, 3])
        XCTAssertEqual(rig.log.completed.map(\.frameID).sorted(), [1, 2, 3], "one completion each")
    }

    func testTwoBusyViewsAndAStillAllGoOn() async throws {
        let admission = DirectFrameAdmission(viewLimit: 2, capacity: 2)
        let a = try await makeRig(admission: admission)
        let b = try await makeRig(admission: admission, renderer: a.renderer)
        let gate = try XCTUnwrap(a.renderer.device.makeSharedEvent())
        a.script.show(a.frame, isAnimating: true)
        b.script.show(b.frame, isAnimating: true)
        for value in 1...2 as ClosedRange<UInt64> {
            _ = a.driver.step(into: TestDrawable(texture: try makeTexture(a), gate: gate, gateValue: value),
                              presentationTime: Double(value))
        }
        XCTAssertEqual(admission.leaseCount, 2)

        let still = await a.renderer.renderImage(a.frame, size: CGSize(width: 32, height: 32))
        XCTAssertNotNil(still, "a still does not wait for the views")
        XCTAssertTrue(b.driver.step(into: TestDrawable(texture: try makeTexture(b)), presentationTime: 3))
        XCTAssertEqual(b.log.postponements, [.busy])

        gate.signaledValue = 1
        try await wait("one slot") { admission.leaseCount == 1 }
        _ = a.driver.step(into: TestDrawable(texture: try makeTexture(a)), presentationTime: 4)
        XCTAssertEqual(a.log.postponements, [.busy], "the freed slot is the other view's turn")
        _ = b.driver.step(into: TestDrawable(texture: try makeTexture(b)), presentationTime: 4)
        XCTAssertEqual(b.log.submitted.count, 1)

        gate.signaledValue = 2
        try await wait("every slot") { admission.leaseCount == 0 }
        _ = a.driver.step(into: TestDrawable(texture: try makeTexture(a)), presentationTime: 5)
        XCTAssertEqual(a.log.submitted.count, 3)
    }

    // MARK: Changes while a frame is encoded

    func testAFrameOfAResizedSurfaceIsNotSubmitted() async throws {
        let rig = try await makeRig()
        rig.driver.encodedFrameHook = { [driver = rig.driver] in
            driver.updateSurface(width: 80, height: 60, isVisible: true)
        }

        XCTAssertTrue(rig.driver.step(into: TestDrawable(texture: try makeTexture(rig)), presentationTime: 1))
        XCTAssertEqual(rig.log.postponements, [.surfaceChanged])
        XCTAssertTrue(rig.log.submitted.isEmpty)
        XCTAssertEqual(rig.driver.leaseCount, 0, "the slot of the abandoned frame is free")

        rig.driver.encodedFrameHook = nil
        let stale = TestDrawable(texture: try makeTexture(rig))
        XCTAssertTrue(rig.driver.step(into: stale, presentationTime: 2), "a drawable of the old size is passed over")
        XCTAssertEqual(rig.script.ticks.count, 1)
        let resized = TestDrawable(texture: try makeTexture(rig, width: 80, height: 60))
        XCTAssertFalse(rig.driver.step(into: resized, presentationTime: 3))
        let record = try XCTUnwrap(rig.log.submitted.first)
        XCTAssertEqual([record.width, record.height], [80, 60])
        XCTAssertEqual(record.surfaceGeneration, 2)
    }

    func testAnEmptyOrHiddenSurfaceAsksForNothingAndItsRequestWaits() async throws {
        let rig = try await makeRig()
        let drawable = TestDrawable(texture: try makeTexture(rig))
        for (width, isVisible) in [(0, true), (Self.width, false)] {
            rig.driver.updateSurface(width: width, height: Self.height, isVisible: isVisible)
            XCTAssertFalse(rig.driver.wantsFrame)
            XCTAssertFalse(rig.driver.step(into: drawable, presentationTime: 1))
        }
        XCTAssertTrue(rig.script.ticks.isEmpty)

        rig.driver.updateSurface(width: Self.width, height: Self.height, isVisible: true)
        XCTAssertTrue(rig.driver.wantsFrame)
        _ = rig.driver.step(into: drawable, presentationTime: 2)
        XCTAssertEqual(rig.log.submitted.count, 1)
    }

    func testReplacedPipelinesComeIntoUseBetweenFramesAndTheOldOnesGo() async throws {
        let rig = try await makeRig()
        let shader = try await makeShaderMaterial(on: rig.renderer.device)
        let drawable = TestDrawable(texture: try makeTexture(rig))
        weak let first = rig.driver.passes
        XCTAssertNotNil(first)
        rig.script.show(rig.frame, isAnimating: true)
        rig.driver.encodedFrameHook = { [driver = rig.driver] in
            // While this frame is encoded: other samples, then a shader, which supersedes them.
            driver.replacePasses { $0.sampleCount = 4 }
            driver.replacePasses { $0.shaderMaterials = [shader] }
        }

        _ = rig.driver.step(into: drawable, presentationTime: 1)
        rig.driver.encodedFrameHook = nil
        XCTAssertEqual(rig.log.submitted.map(\.passGeneration), [1], "the frame keeps the pipelines it began with")
        try await wait("the new pipelines") { rig.driver.passGeneration == 3 }
        _ = rig.driver.step(into: drawable, presentationTime: 2)
        try await wait("the GPU") { rig.driver.leaseCount == 0 }

        XCTAssertEqual(rig.log.submitted.map(\.passGeneration), [1, 3], "the superseded build is never drawn with")
        XCTAssertEqual(rig.driver.passes?.sampleCount, 4, "replacements add up")
        XCTAssertEqual(rig.driver.passes?.hasShaderMaterial("p1b"), true)
        XCTAssertTrue(rig.log.completed.allSatisfy { $0.failure == nil })
        try await wait("the old pipelines' release") { first == nil }
    }

    func testPipelinesThatCannotBeBuiltLeaveThePresentOnes() async throws {
        let rig = try await makeRig()
        rig.driver.replacePasses {
            $0.shaderMaterials = [MetalShaderMaterialDefinition(shaderID: "p1b", fragmentFunctionName: "missing")]
        }
        try await wait("the failure") { !rig.log.failures.isEmpty }

        XCTAssertEqual(rig.log.failures.map(\.stage), ["direct view pipelines"])
        _ = rig.driver.step(into: TestDrawable(texture: try makeTexture(rig)), presentationTime: 1)
        XCTAssertEqual(rig.log.submitted.map(\.passGeneration), [1])
    }

    func testAViewWithoutPipelinesRestsUntilOthersAreBuilt() async throws {
        let rig = try await makeRig()
        let missing = MetalShaderMaterialDefinition(shaderID: "p1b", fragmentFunctionName: "missing")
        let log = DirectFrameEventLog()
        let driver = DirectFrameDriver(
            resources: rig.driver.resources, admission: DirectFrameAdmission(), look: rig.renderer.directViewLook,
            passKey: DirectViewPassKey(sampleCount: 1, shaderMaterials: [missing]),
            source: { rig.script.step($0) }, eventHandler: { log.record($0) })
        defer { driver.retire() }
        driver.updateSurface(width: Self.width, height: Self.height, isVisible: true)
        try await wait("the failure") { !log.failures.isEmpty }

        let drawable = TestDrawable(texture: try makeTexture(rig))
        XCTAssertFalse(driver.wantsFrame, "there is nothing to ask the display for")
        XCTAssertFalse(driver.step(into: drawable, presentationTime: 1))
        driver.replacePasses { $0.shaderMaterials = [] }
        try await wait("the pipelines") { driver.wantsFrame }
        _ = driver.step(into: drawable, presentationTime: 2)
        XCTAssertEqual(log.submitted.map(\.passGeneration), [2], "the request waited")
    }

    // MARK: The end

    func testRetiringWhileAFrameIsEncodedSubmitsNothingAndSaysNothing() async throws {
        let rig = try await makeRig()
        rig.script.show(rig.frame, isAnimating: true)
        rig.driver.encodedFrameHook = { [driver = rig.driver] in driver.retire() }

        XCTAssertFalse(rig.driver.step(into: TestDrawable(texture: try makeTexture(rig)), presentationTime: 1))
        rig.driver.setNeedsFrame()
        rig.driver.updateSurface(width: 80, height: 60, isVisible: true)
        rig.driver.replacePasses { $0.sampleCount = 4 }

        XCTAssertFalse(rig.driver.wantsFrame)
        XCTAssertTrue(rig.log.entries.isEmpty)
        XCTAssertEqual(rig.driver.leaseCount, 0)
        XCTAssertNil(rig.driver.passes)
    }

    func testAFrameWithTheGPUOutlivesItsViewAndGivesItsSlotBack() async throws {
        let rig = try await makeRig()
        let gate = try XCTUnwrap(rig.renderer.device.makeSharedEvent())
        _ = rig.driver.step(into: TestDrawable(texture: try makeTexture(rig), gate: gate, gateValue: 1),
                            presentationTime: 1)
        weak let passes = rig.driver.passes

        rig.driver.retire()
        XCTAssertEqual(rig.driver.leaseCount, 1)
        XCTAssertNotNil(passes, "kept for the GPU")
        gate.signaledValue = 1
        try await wait("the slot") { rig.driver.leaseCount == 0 }
        try await wait("the pipelines' release") { passes == nil }
        XCTAssertTrue(rig.log.completed.isEmpty, "no event after the end")
    }

    func testRendererTeardownEndsItsViews() async throws {
        let rig = try await makeRig()
        let gate = try XCTUnwrap(rig.renderer.device.makeSharedEvent())
        rig.script.show(rig.frame, isAnimating: true)
        let drawable = TestDrawable(texture: try makeTexture(rig), gate: gate, gateValue: 1)
        XCTAssertTrue(rig.driver.step(into: drawable, presentationTime: 1))

        rig.renderer.teardown()
        XCTAssertFalse(rig.driver.wantsFrame, "with a frame still on the GPU")
        XCTAssertEqual(rig.driver.leaseCount, 1)
        gate.signaledValue = 1
        try await wait("the slot") { rig.driver.leaseCount == 0 }
        XCTAssertThrowsError(try rig.renderer.makeDirectFrameDriver(
            setup: DirectRenderSetup(), source: { _ in nil }, eventHandler: nil))
    }

    // MARK: Failures

    func testAGPUFailureIsReportedAndFreesItsSlotOnce() async throws {
        let renderer = try MetalRenderer()
        let failure = RenderFailure(stage: "test", message: "injected")
        renderer.commandCompletionPolicy.failureOverride = { _ in failure }
        let rig = try await makeRig(renderer: renderer)
        let drawable = TestDrawable(texture: try makeTexture(rig))

        for frame in 1...3 {
            rig.driver.setNeedsFrame()
            _ = rig.driver.step(into: drawable, presentationTime: Double(frame))
            try await wait("the GPU") { rig.log.completed.count == frame }
        }

        XCTAssertEqual(rig.log.completed.map(\.failure), [failure, failure, failure])
        XCTAssertEqual(rig.driver.leaseCount, 0)
    }

    func testAMeshGoneWhileTheFrameWasEncodedFailsItBeforeTheCommit() async throws {
        let rig = try await makeRig()
        let drawable = TestDrawable(texture: try makeTexture(rig))
        rig.driver.encodedFrameHook = { [renderer = rig.renderer] in
            MainActor.assumeIsolated { renderer.clearResourceCache() }
        }

        XCTAssertFalse(rig.driver.step(into: drawable, presentationTime: 1), "the view rests")
        rig.driver.encodedFrameHook = nil
        rig.driver.setNeedsFrame()
        XCTAssertFalse(rig.driver.step(into: drawable, presentationTime: 2))

        XCTAssertEqual(rig.log.failures.map(\.stage), ["direct frame residency", "direct frame residency"])
        XCTAssertTrue(rig.log.submitted.isEmpty)
        XCTAssertEqual(rig.driver.leaseCount, 0)
    }
}

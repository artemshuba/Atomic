import Metal
import Synchronization
import XCTest
@testable import AtomicBase

/// The host's passes in pictures (Photon P1c): a consumed output, versions, an unused pass, no lights, the
/// same setup in a view and a still, and textures of their own for views that overlap.
@MainActor
final class DirectPassRenderTests: XCTestCase {
    private static let width = 64
    private static let height = 48
    private static let size = CGSize(width: width, height: height)
    private static let timeout: TimeInterval = 20

    /// Fragments that copy with a blue patch, fill with a colour, and put two pictures side by side.
    private static let shaderSource = """
        #include <metal_stdlib>
        using namespace metal;

        vertex float4 v_screen(uint id [[vertex_id]]) {
            return float4(id == 1 ? 3 : -1, id == 2 ? 3 : -1, 0, 1);
        }
        fragment float4 f_patch(float4 p [[position]], texture2d<float> scene [[texture(0)]]) {
            bool isInPatch = all(p.xy >= float2(8, 4)) && all(p.xy < float2(24, 14));
            return isInPatch ? float4(0, 0, 1, 1) : scene.read(uint2(p.xy));
        }
        fragment float4 f_fill(constant float4& color [[buffer(0)]]) {
            return color;
        }
        fragment float4 f_sides(float4 p [[position]], texture2d<float> left [[texture(0)]],
                                texture2d<float> right [[texture(1)]], constant float& middle [[buffer(0)]]) {
            return p.x < middle ? left.read(uint2(p.xy)) : right.read(uint2(p.xy));
        }
        """

    /// A drawable that is a texture.
    private struct TestDrawable: DirectDrawable {
        let texture: MTLTexture

        func present(with commandBuffer: MTLCommandBuffer, frameID: UInt64,
                     observer: @escaping @Sendable (RenderPresentationSample) -> Void) {}
    }

    /// Pipelines of the shaders above for the renderer's output.
    private struct Pipelines: Sendable {
        let patch: MTLRenderPipelineState
        let fill: MTLRenderPipelineState
        let sides: MTLRenderPipelineState
    }

    private struct InjectedError: Error {}

    /// The textures a pass was given. It keeps them, so that none takes the identity of one that is gone.
    private final class TextureLog: @unchecked Sendable {
        private let lock = NSLock()
        private var textures: [any MTLTexture] = []

        var identities: [ObjectIdentifier] { lock.withLock { textures.map { ObjectIdentifier($0) } } }

        func record(_ texture: any MTLTexture) {
            lock.withLock { textures.append(texture) }
        }
    }

    private var renderer: MetalRenderer!
    private var pipelines: Pipelines!
    private var frame: DirectRenderFrame!
    private var ticket: ResourcePreparationTicket!

    override func setUp() async throws {
        renderer = try MetalRenderer()
        pipelines = try await makePipelines()
        let mesh = Primitives.cube(size: 1.5)
        ticket = renderer.prepareResources(for: ResourcePreparationRequest(meshes: [mesh]), priority: .high)
        try await ticket.value
        frame = makeFrame(mesh, lights: [RenderLight(
            type: .directional, position: .zero, direction: Vector3(-0.3, -1, -0.6).normalized(),
            color: Vector3(1, 1, 1), intensity: 2, range: 0, castsShadows: true)])
    }

    override func tearDown() async throws {
        renderer.teardown()
        renderer = nil
    }

    // MARK: Helpers

    private func makePipelines() async throws -> Pipelines {
        let library = try await renderer.device.makeLibrary(source: Self.shaderSource, options: nil)
        func pipeline(_ fragment: String) throws -> MTLRenderPipelineState {
            let descriptor = MTLRenderPipelineDescriptor()
            descriptor.vertexFunction = library.makeFunction(name: "v_screen")
            descriptor.fragmentFunction = library.makeFunction(name: fragment)
            descriptor.colorAttachments[0].pixelFormat = renderer.directOutputPixelFormat
            return try renderer.device.makeRenderPipelineState(descriptor: descriptor)
        }
        return Pipelines(patch: try pipeline("f_patch"), fill: try pipeline("f_fill"), sides: try pipeline("f_sides"))
    }

    private func makeFrame(_ mesh: Mesh, lights: [RenderLight]) -> DirectRenderFrame {
        let material = RasterMaterialSnapshot.basic(
            RenderBasicMaterialSnapshot(surface: SurfaceProperties(baseColor: Vector3(0.9, 0.4, 0.2))))
        return DirectRenderFrame(
            camera: DirectRenderCamera(worldMatrix: .identity(), projection: CameraProjection(fieldOfViewYDegrees: 60)),
            items: [DirectRenderItem(id: 1, mesh: DirectRenderMesh(mesh), material: material,
                                     worldMatrix: .translation(Vector3(0, 0, -3)) * .rotationY(0.6))],
            lights: lights,
            environment: SceneEnvironment(background: .color(Vector3(0.1, 0.2, 0.3), colorEncoding: .linear),
                                          ambientLight: .color(Vector3(0.3, 0.3, 0.3))))
    }

    /// A pass that covers its target with `pipeline`, which samples all the reads in order.
    ///
    /// - Parameter constant: What the fragment has in its buffer; nil for one that has none.
    private func screenPass(_ name: String, _ pipeline: MTLRenderPipelineState, reads: [DirectPassResource],
                            writes: [DirectPassResource], constant: SIMD4<Float>? = nil,
                            onEncode: (@Sendable () -> Void)? = nil) -> DirectFramePass {
        DirectFramePass(name, reads: reads, writes: writes) { context in
            onEncode?()

            context.encoder.setRenderPipelineState(pipeline)
            for (index, resource) in reads.enumerated() {
                context.encoder.setFragmentTexture(try context.texture(resource), index: index)
            }
            if var constant {
                context.encoder.setFragmentBytes(&constant, length: MemoryLayout<SIMD4<Float>>.stride, index: 0)
            }
            context.encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
        }
    }

    /// A pass that fills its target with `color`. Its reads only place it in the order.
    private func fillPass(_ name: String, reads: [DirectPassResource] = [], writes: [DirectPassResource],
                          color: SIMD4<Float> = .zero,
                          onEncode: (@Sendable () -> Void)? = nil) -> DirectFramePass {
        let fill = pipelines.fill
        return DirectFramePass(name, reads: reads, writes: writes) { context in
            onEncode?()

            var color = color
            context.encoder.setRenderPipelineState(fill)
            context.encoder.setFragmentBytes(&color, length: MemoryLayout<SIMD4<Float>>.stride, index: 0)
            context.encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
        }
    }

    private func still(_ frame: DirectRenderFrame? = nil, sampleCount: Int = 1,
                       passes: DirectPassGraph = DirectPassGraph()) async throws -> RenderedImage {
        try await renderer.renderImage(frame ?? self.frame, size: Self.size,
                                       setup: DirectRenderSetup(sampleCount: sampleCount, passes: passes))
    }

    /// A graph of the patch pass alone, between the stock picture and the output.
    private func patchGraph() -> DirectPassGraph {
        var graph = DirectPassGraph()
        graph.addPass(screenPass("patch", pipelines.patch, reads: [.sceneColor], writes: [.output]))
        return graph
    }

    private func pixel(_ image: RenderedImage, _ x: Int, _ y: Int) -> [UInt8] {
        let index = (y * image.width + x) * 4
        return Array(image.rgba8Pixels[index..<index + 4])
    }

    private func assertOnlyPatchDiffers(_ patched: RenderedImage, from plain: RenderedImage,
                                        file: StaticString = #filePath, line: UInt = #line) {
        var strays = 0
        for y in 0..<plain.height {
            for x in 0..<plain.width {
                let expected = (8..<24).contains(x) && (4..<14).contains(y) ? [0, 0, 255, 255] : pixel(plain, x, y)
                if pixel(patched, x, y) != expected { strays += 1 }
            }
        }
        XCTAssertEqual(strays, 0, "pixels that are not as expected", file: file, line: line)
        XCTAssertNotEqual(pixel(plain, plain.width / 2, plain.height / 2), pixel(plain, 0, 0),
                          "the picture shows something", file: file, line: line)
    }

    private func makeDriver(_ passes: DirectPassGraph, frame: DirectRenderFrame, log: DirectFrameEventLog,
                            width: Int = width, height: Int = height) async throws -> DirectFrameDriver {
        let driver = try renderer.makeDirectFrameDriver(
            setup: DirectRenderSetup(sampleCount: 1, passes: passes), source: { _ in DirectFrameStep(frame: frame) },
            eventHandler: { log.record($0) })
        addTeardownBlock { @MainActor in driver.retire() }
        driver.updateSurface(width: width, height: height, isVisible: true)
        try await wait("the pipelines") { driver.wantsFrame }
        return driver
    }

    private func makeDrawable(width: Int = width, height: Int = height) throws -> TestDrawable {
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: renderer.directOutputPixelFormat, width: width, height: height, mipmapped: false)
        descriptor.usage = .renderTarget
        descriptor.storageMode = .shared
        return TestDrawable(texture: try XCTUnwrap(renderer.device.makeTexture(descriptor: descriptor)))
    }

    private func pixels(of drawable: TestDrawable) -> [UInt8] {
        let (width, height) = (drawable.texture.width, drawable.texture.height)
        var bytes = [UInt8](repeating: 0, count: width * height * 4)
        drawable.texture.getBytes(&bytes, bytesPerRow: width * 4, from: MTLRegionMake2D(0, 0, width, height),
                                  mipmapLevel: 0)
        BGRAReadback.swapRedAndBlue(&bytes, width: width, height: height)
        return bytes
    }

    private func wait(_ what: String, until condition: () -> Bool) async throws {
        let deadline = Date(timeIntervalSinceNow: Self.timeout)
        while !condition() {
            guard Date() < deadline else { return XCTFail("timed out waiting for \(what)") }
            try await Task.sleep(for: .milliseconds(2))
        }
    }

    // MARK: A consumed output

    func testAStillWithoutPassesIsTheStockStill() async throws {
        let stock = await renderer.renderImage(
            frame, size: Self.size, options: RenderImageOptions(supersampleFactor: 1, includesPostProcessing: false))

        let direct = try await still()
        XCTAssertEqual(direct.rgba8Pixels, try XCTUnwrap(stock).rgba8Pixels)
    }

    func testAPassBetweenTheStockPictureAndTheOutputChangesItsPatchOnly() async throws {
        for sampleCount in [1, 4] {
            assertOnlyPatchDiffers(try await still(sampleCount: sampleCount, passes: patchGraph()),
                                   from: try await still(sampleCount: sampleCount))
        }
    }

    func testAViewAndAStillOfOneSetupShowTheSame() async throws {
        let log = DirectFrameEventLog()
        let driver = try await makeDriver(patchGraph(), frame: frame, log: log)
        let drawable = try makeDrawable()

        _ = driver.step(into: drawable, presentationTime: 1)
        try await wait("the GPU") { log.completed.count == 1 }

        XCTAssertNil(log.completed[0].failure)
        let expected = try await still(passes: patchGraph())
        XCTAssertEqual(pixels(of: drawable), expected.rgba8Pixels)
    }

    func testAFrameWithoutLightsHasValidDefaults() async throws {
        let mesh = Primitives.cube(size: 1.5)
        let preparation = renderer.prepareResources(for: ResourcePreparationRequest(meshes: [mesh]), priority: .high)
        try await preparation.value
        let dark = makeFrame(mesh, lights: [])

        assertOnlyPatchDiffers(try await still(dark, passes: patchGraph()), from: try await still(dark))
        preparation.cancel()
    }

    // MARK: Versions and unused passes

    func testAnEarlierVersionIsStillThereForAPassAfterTheNextWrite() async throws {
        var graph = DirectPassGraph()
        let picture = graph.makeTexture("picture")
        graph.addPass(screenPass("sides", pipelines.sides, reads: [picture.version(1), picture.version(2)],
                                 writes: [.output], constant: SIMD4(32, 0, 0, 0)))
        // The second version reads the first, so it is drawn after it.
        graph.addPass(fillPass("green", reads: [picture.version(1)], writes: [picture.version(2)],
                               color: SIMD4(0, 1, 0, 1)))
        graph.addPass(fillPass("red", writes: [picture.version(1)], color: SIMD4(1, 0, 0, 1)))

        let image = try await still(passes: graph)

        XCTAssertEqual(pixel(image, 4, 24), [255, 0, 0, 255])
        XCTAssertEqual(pixel(image, 60, 24), [0, 255, 0, 255])
    }

    func testAnUnusedPassIsNeverEncodedAndLeavesThePictureAlone() async throws {
        let count = Mutex(0)
        var graph = DirectPassGraph()
        let texture = graph.makeTexture("unused")
        graph.addPass(fillPass("optional", reads: [.sceneColor], writes: [texture.version(1)],
                               onEncode: { count.withLock { $0 += 1 } }))

        let image = try await still(passes: graph)

        let plain = try await still()
        XCTAssertEqual(image.rgba8Pixels, plain.rgba8Pixels)
        XCTAssertEqual(count.withLock { $0 }, 0)
    }

    // MARK: Faults

    func testAGraphThatCannotRunIsRejectedBeforeAnythingIsEncoded() async throws {
        var graph = DirectPassGraph()
        let texture = graph.makeTexture("bloom")
        graph.addPass(screenPass("mix", pipelines.patch, reads: [texture.version(1)], writes: [.output],
                                 onEncode: { XCTFail("encoded") }))
        let expected = DirectPassError.missingProducer(pass: "mix", resource: "bloom version 1")
        let setup = DirectRenderSetup(passes: graph)

        do {
            _ = try await renderer.renderImage(frame, size: Self.size, setup: setup)
            XCTFail("a still was drawn")
        } catch {
            XCTAssertEqual(error as? DirectPassError, expected)
        }
        XCTAssertThrowsError(try renderer.makeDirectRenderView(setup: setup, source: { _ in nil })) {
            XCTAssertEqual($0 as? DirectPassError, expected)
        }
        // A view that runs keeps what it has.
        let view = try renderer.makeDirectRenderView(source: { _ in nil })
        defer { view.retire() }
        XCTAssertThrowsError(try view.use(setup, of: renderer)) {
            XCTAssertEqual($0 as? DirectPassError, expected)
        }
    }

    func testAPassThatFailsFailsItsFrameAloneAndGivesTheSlotBack() async throws {
        let fails = Mutex(true)
        let patch = pipelines.patch
        var graph = DirectPassGraph()
        graph.addPass(DirectFramePass("patch", reads: [.sceneColor], writes: [.output]) { context in
            if fails.withLock({ $0 }) { throw InjectedError() }

            context.encoder.setRenderPipelineState(patch)
            context.encoder.setFragmentTexture(try context.texture(.sceneColor), index: 0)
            context.encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
        })
        let log = DirectFrameEventLog()
        let driver = try await makeDriver(graph, frame: frame, log: log)
        let drawable = try makeDrawable()

        XCTAssertFalse(driver.step(into: drawable, presentationTime: 1), "the view rests")
        XCTAssertEqual(log.failures.map(\.stage), ["direct pass"])
        XCTAssertTrue(log.submitted.isEmpty)
        XCTAssertEqual(driver.leaseCount, 0)

        fails.withLock { $0 = false }
        driver.setNeedsFrame()
        _ = driver.step(into: drawable, presentationTime: 2)
        try await wait("the GPU") { log.completed.count == 1 }
        XCTAssertNil(log.completed[0].failure, "the next request succeeds")
    }

    func testAPassGetsOnlyWhatItDeclares() async throws {
        var graph = DirectPassGraph()
        let hidden = graph.makeTexture("hidden")
        graph.addPass(fillPass("hidden", writes: [hidden.version(1)]))
        graph.addPass(screenPass("use", pipelines.patch, reads: [hidden.version(1)], writes: [hidden.version(2)]))
        graph.addPass(DirectFramePass("sneak", reads: [hidden.version(2)], writes: [.output]) { context in
            _ = try context.texture(hidden.version(1))
        })

        do {
            _ = try await still(passes: graph)
            XCTFail("a still was drawn")
        } catch {
            let failure = try XCTUnwrap(error as? RenderFailure)
            XCTAssertEqual(failure.stage, "direct pass")
            XCTAssertTrue(failure.message.contains("'sneak'") && failure.message.contains("hidden version 1"),
                          failure.message)
        }
    }

    func testAPassThatDrawsNothingLeavesItsTargetTransparentBlack() async throws {
        var graph = DirectPassGraph()
        graph.addPass(DirectFramePass("nothing", reads: [.sceneColor], writes: [.output]) { _ in })

        let image = try await still(passes: graph)

        XCTAssertEqual(Set(image.rgba8Pixels), [0])
    }

    func testAStillOfAnImpossibleSizeIsRefused() async throws {
        let sizes = [CGSize.zero, CGSize(width: -4, height: 8), CGSize(width: 20000, height: 8),
                     CGSize(width: CGFloat.infinity, height: 8), CGSize(width: CGFloat.nan, height: 8)]
        for size in sizes {
            do {
                _ = try await renderer.renderImage(frame, size: size, setup: DirectRenderSetup())
                XCTFail("a still of \(size) was drawn")
            } catch {
                XCTAssertEqual((error as? RenderFailure)?.stage, "direct still")
            }
        }
    }

    // MARK: Views that overlap

    func testOverlappingViewsOfOneGraphDrawIntoTexturesOfTheirOwn() async throws {
        let seen = TextureLog()
        let patch = pipelines.patch
        var graph = DirectPassGraph()
        graph.addPass(DirectFramePass("patch", reads: [.sceneColor], writes: [.output]) { context in
            let texture = try context.texture(.sceneColor)
            seen.record(texture)
            context.encoder.setRenderPipelineState(patch)
            context.encoder.setFragmentTexture(texture, index: 0)
            context.encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
        })
        var other = frame!
        other.environment.background = .color(Vector3(0.6, 0.1, 0.1), colorEncoding: .linear)
        let logs = [DirectFrameEventLog(), DirectFrameEventLog()]
        let a = try await makeDriver(graph, frame: frame, log: logs[0])
        let b = try await makeDriver(graph, frame: other, log: logs[1])
        let drawables = [try makeDrawable(), try makeDrawable()]

        // Each frame of the one is encoded but not yet submitted while the other's is drawn.
        for index in 0..<4 {
            b.setNeedsFrame()
            a.setNeedsFrame()
            nonisolated(unsafe) let drawable = drawables[1]
            a.encodedFrameHook = { _ = b.step(into: drawable, presentationTime: Double(index)) }
            _ = a.step(into: drawables[0], presentationTime: Double(index))
            try await wait("both views") { logs.allSatisfy { $0.completed.count == index + 1 } }
        }

        // a encodes first, then b, every round.
        let identities = seen.identities
        let (ofA, ofB) = (Set(stride(from: 0, to: 8, by: 2).map { identities[$0] }),
                          Set(stride(from: 1, to: 8, by: 2).map { identities[$0] }))
        XCTAssertEqual([ofA.count, ofB.count], [1, 1], "a steady view allocates nothing new")
        XCTAssertTrue(ofA.isDisjoint(with: ofB), "alike as they are, the views' textures are not one")
        assertOnlyPatchDiffers(
            RenderedImage(width: Self.width, height: Self.height, rgba8Pixels: pixels(of: drawables[0])),
            from: try await still())
        assertOnlyPatchDiffers(
            RenderedImage(width: Self.width, height: Self.height, rgba8Pixels: pixels(of: drawables[1])),
            from: try await still(other))
    }

    func testAResizedViewMakesTexturesOfTheNewSize() async throws {
        let sizes = Mutex<[[Int]]>([])
        let fill = pipelines.fill
        var graph = DirectPassGraph()
        let half = graph.makeTexture("half", scale: 0.5)
        graph.addPass(DirectFramePass("half", writes: [half.version(1)]) { context in
            let size = [context.width, context.height]
            sizes.withLock { $0.append(size) }
            context.encoder.setRenderPipelineState(fill)
            var color = SIMD4<Float>(1, 0, 0, 1)
            context.encoder.setFragmentBytes(&color, length: MemoryLayout<SIMD4<Float>>.stride, index: 0)
            context.encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
        })
        graph.addPass(fillPass("show", reads: [half.version(1)], writes: [.output]))
        let log = DirectFrameEventLog()
        let driver = try await makeDriver(graph, frame: frame, log: log)

        _ = driver.step(into: try makeDrawable(), presentationTime: 1)
        driver.updateSurface(width: 80, height: 60, isVisible: true)
        _ = driver.step(into: try makeDrawable(width: 80, height: 60), presentationTime: 2)
        try await wait("the GPU") { log.completed.count == 2 }

        XCTAssertEqual(sizes.withLock { $0 }, [[32, 24], [40, 30]])
        XCTAssertTrue(log.completed.allSatisfy { $0.failure == nil })
    }
}

import Metal
import XCTest
@testable import AtomicBase

/// A point light's shadow cube answers to the casters within the light's range and to nothing else
/// (``PointShadowCubeContent``): what moves in another room costs no cube, and what is left as it was is what drawing
/// it again would give.
@MainActor
final class PointShadowReachTests: XCTestCase {
    private static let range: Float = 3
    private static let cubeSize = 64

    private var device: MTLDevice!
    private var queue: MTLCommandQueue!
    private var resourceCache: MetalResourceCache!
    private var library: MTLLibrary!
    private var pass: MetalPointShadowPass!
    private var generation: UInt64 = 0

    override func setUp() async throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal device unavailable") }
        self.device = device
        queue = try XCTUnwrap(device.makeCommandQueue())
        resourceCache = MetalResourceCache(device: device)
        library = try makeAtomicBaseLibrary(device: device)
        pass = try makePass()
    }

    func testOnlyTheLightACasterIsNearIsDrawnAgain() throws {
        let room = Room()
        XCTAssertEqual(try draw(room), 2, "both cubes are drawn at first")
        for slice in 0..<2 {
            XCTAssertLessThan(try texels(of: pass, slice: slice).min() ?? 1, 1, "slice \(slice) shows its caster")
        }

        room.nearFirst.position.x += 0.2
        XCTAssertEqual(try draw(room), 1, "only the light over the moved caster")
        try assertCubesAreAsDrawnAnew(room)

        room.farAway.position.x += 0.2
        XCTAssertEqual(try draw(room), 0, "a caster no light reaches")
        try assertCubesAreAsDrawnAnew(room)
    }

    /// A caster that leaves takes its shadow with it, and one that arrives brings it.
    func testACasterCarriedFromOneLightToTheOtherRedrawsBoth() throws {
        let room = Room()
        _ = try draw(room)

        room.nearFirst.position = Vector3(10.5, 0.5, 0.5)
        XCTAssertEqual(try draw(room), 2)
        try assertCubesAreAsDrawnAnew(room)

        // Nothing is left near the first light, and its cube must not keep the last shadow.
        room.nearFirst.position = Vector3(30, 0.5, 0)
        XCTAssertEqual(try draw(room), 1)
        XCTAssertTrue(try texels(of: pass, slice: 0).allSatisfy { $0 == 1 }, "the cube is empty")
    }

    /// A caster with one corner within the range is drawn.
    func testACasterAtTheEdgeOfTheRangeIsDrawn() throws {
        let room = Room()
        room.nearFirst.position = Vector3(Self.range + 0.4, 1, 0)
        _ = try draw(room)

        XCTAssertLessThan(try texels(of: pass, slice: 0).min() ?? 1, 1)
        room.nearFirst.position.y += 0.1
        XCTAssertEqual(try draw(room), 1)
    }

    /// Glass casts no shadow, so moving it changes none.
    func testGlassIsNoCaster() throws {
        let room = Room()
        let glass = room.scene.addMesh(name: "Glass", mesh: Primitives.cube(size: 0.5),
                                       material: BasicMaterial(color: Vector3(1, 1, 1), transmission: 0.9),
                                       position: Vector3(-1, 1, 0))
        _ = try draw(room)

        glass.position.x += 0.2
        XCTAssertEqual(try draw(room), 0)
    }

    /// The same model under new nodes, as an editor builds it after an edit, is no change.
    func testASceneBuiltAgainKeepsItsCubes() throws {
        let mesh = Primitives.cube(size: 1)
        _ = try draw(Room(mesh: mesh))

        XCTAssertEqual(try draw(Room(mesh: mesh)), 0)
    }

    func testABulbOfAnotherSizeIsDrawnAgain() throws {
        let room = Room()
        _ = try draw(room)

        XCTAssertEqual(try draw(room, bulb: 0.1), 2)
    }

    func testASectionCutIsDrawnAgain() throws {
        let room = Room()
        _ = try draw(room)
        room.scene.clipPlane = ClipPlane(normal: Vector3(0, -1, 0), distance: -0.7)

        XCTAssertEqual(try draw(room), 2)
        try assertCubesAreAsDrawnAnew(room)
    }

    func testAfterAFailedFrameEveryCubeIsDrawnAgain() throws {
        let room = Room()
        _ = try draw(room)
        pass.invalidateCachedContents()

        XCTAssertEqual(try draw(room), 2)
    }

    // MARK: - Drawing

    /// Two lights 10 m apart with a caster under each, and one that neither reaches.
    @MainActor
    private final class Room {
        let scene = Scene()
        let nearFirst: Node
        let farAway: Node
        let camera: CameraComponent

        init(mesh: Mesh = Primitives.cube(size: 1)) {
            let camera = scene.addCamera(position: Vector3(0, 4, 12), lookAt: Vector3(0, 0, 0), fov: 60, far: 100)
            self.camera = camera.getComponent(CameraComponent.self)!
            nearFirst = scene.addMesh(name: "Near First", mesh: mesh, position: Vector3(0.5, 0.5, 0))
            _ = scene.addMesh(name: "Near Second", mesh: mesh, position: Vector3(10, 0.5, 0))
            farAway = scene.addMesh(name: "Far Away", mesh: mesh, position: Vector3(-20, 0.5, 0))
        }
    }

    private func lights(bulb: Float) -> [MetalPointShadowPass.Light] {
        [0, 10].enumerated().map { slice, x in
            MetalPointShadowPass.Light(position: Vector3(x, 2, 0), range: Self.range, slice: slice, sourceRadius: bulb)
        }
    }

    /// Draws `room` as the next frame does. How many cubes were drawn.
    private func draw(_ room: Room, bulb: Float = 0, with other: MetalPointShadowPass? = nil) throws -> Int {
        let submission = SceneRenderCollector().collect(scene: room.scene, camera: room.camera)
        let snapshot = RenderFrameSnapshot(submission: submission, camera: room.camera)
        var stats = RendererStats()
        for item in submission.shadowItems { _ = resourceCache.buffers(for: item.mesh, stats: &stats) }
        // Every frame tells of a change somewhere in the scene.
        generation += 1

        let commands = try XCTUnwrap(queue.makeCommandBuffer())
        (other ?? pass).render(snapshot: snapshot, lights: lights(bulb: bulb), casterGeneration: generation,
                               commandBuffer: commands, resourceCache: resourceCache, stats: &stats)
        commands.commit()
        commands.waitUntilCompleted()
        XCTAssertEqual(commands.status, .completed)
        return stats.pointShadowRerenderCount
    }

    private func assertCubesAreAsDrawnAnew(_ room: Room, line: UInt = #line) throws {
        let anew = try makePass()
        _ = try draw(room, with: anew)
        for slice in 0..<2 {
            XCTAssertEqual(try texels(of: pass, slice: slice), try texels(of: anew, slice: slice), "slice \(slice)",
                           line: line)
        }
    }

    private func makePass() throws -> MetalPointShadowPass {
        let pass = MetalPointShadowPass(device: device, cubeSize: Self.cubeSize, maxLights: 2)
        try pass.configure(library: library)
        pass.cacheStaticShadows = true
        return pass
    }

    /// The distances a slice's six faces hold, 1 where nothing is in the way.
    private func texels(of pass: MetalPointShadowPass, slice: Int) throws -> [Float] {
        let size = Self.cubeSize
        let row = size * MemoryLayout<Float>.stride
        let face = row * size
        let faces = MetalPointShadowPass.faceCount
        let buffer = try XCTUnwrap(device.makeBuffer(length: face * faces, options: .storageModeShared))
        let commands = try XCTUnwrap(queue.makeCommandBuffer())
        let blit = try XCTUnwrap(commands.makeBlitCommandEncoder())
        for index in 0..<faces {
            blit.copy(from: try XCTUnwrap(pass.cubeArray), sourceSlice: slice * faces + index, sourceLevel: 0,
                      sourceOrigin: MTLOrigin(), sourceSize: MTLSize(width: size, height: size, depth: 1),
                      to: buffer, destinationOffset: index * face, destinationBytesPerRow: row,
                      destinationBytesPerImage: face)
        }
        blit.endEncoding()
        commands.commit()
        commands.waitUntilCompleted()
        let values = buffer.contents().bindMemory(to: Float.self, capacity: size * size * faces)
        return Array(UnsafeBufferPointer(start: values, count: size * size * faces))
    }

    private func makeAtomicBaseLibrary(device: MTLDevice) throws -> MTLLibrary {
        for bundle in [Bundle(for: Self.self), Bundle.main] {
            if let url = bundle.url(forResource: "Atomic_AtomicBase", withExtension: "bundle"),
               let resources = Bundle(url: url), let library = try? device.makeDefaultLibrary(bundle: resources) {
                return library
            }
            if let library = try? device.makeDefaultLibrary(bundle: bundle) { return library }
        }
        throw XCTSkip("AtomicBase Metal library unavailable")
    }
}

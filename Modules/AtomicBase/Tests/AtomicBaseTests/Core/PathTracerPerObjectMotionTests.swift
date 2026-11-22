import Metal
import XCTest
import simd
@testable import AtomicBase

/// Per-object motion vectors. The PT motion-vector AOV must reproject a *moving* object to its
/// previous-frame screen location (so MetalFX reprojects it instead of smearing), while keeping the
/// static / camera-only path bit-identical to before (motion == 0 for a still scene under a still camera).
///
/// These tests drive two consecutive frames through one `MetalPathTracerPass` (the pass tracks each
/// object's previous-frame world transform by stable `RendererObjectID`, so the second frame's AOV
/// depends on the first frame's transform). They read back the `rg16Float` motion AOV directly.
final class PathTracerPerObjectMotionTests: XCTestCase {
    /// A rigid mover translated between two frames produces a non-zero, directionally correct motion
    /// vector on its pixels — pointing toward where the surface sat in the PREVIOUS frame
    /// (MetalFX convention: `prevPixel - curPixel`).
    @MainActor
    func testMovingObjectProducesReprojectingMotionVector() throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal device unavailable")
        }
        let library = try makeAtomicBaseLibrary(device: device)
        let width = 32
        let height = 32

        // Camera looks straight down -Z at the origin; +X in world maps to +X (right) in screen space.
        let scene = Scene(environment: SceneEnvironment(
            background: .color(Vector3(0, 0, 0), colorEncoding: .linear),
            ambientLight: .none
        ))
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 6), lookAt: .zero, fov: 45, far: 50)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        scene.addLight(type: .point, color: Vector3(1, 1, 1), intensity: 12, range: 40, position: Vector3(0, 2, 6))
        let material = BasicMaterial(color: Vector3(0.8, 0.8, 0.8), colorEncoding: .linear)
        // A quad small enough to leave background around it, centered on the axis.
        let mover = scene.addMesh(name: "Mover", mesh: Primitives.plane(width: 2, depth: 2), material: material)
        // Face the plane toward the camera so it fills screen center (plane is XZ by default → rotate).
        mover.rotation = Vector3(Float.pi / 2, 0, 0) // faces the camera on +z

        let pass = MetalPathTracerPass(device: device, maximumDimension: max(width, height), frameSlotCount: 1)
        try pass.configure(library: library)
        let queue = try XCTUnwrap(device.makeCommandQueue())
        let resourceCache = MetalResourceCache(device: device)

        // Frame 1: establishes the previous-frame transform (motion is zero here — nothing to reproject to).
        let firstSnapshot = SceneRenderSnapshot.make(scene: scene, camera: camera)
        let firstMotion = try renderMotionAOV(
            pass: pass, snapshot: firstSnapshot, width: width, height: height,
            device: device, queue: queue, resourceCache: resourceCache)
        for value in firstMotion {
            XCTAssertEqual(value, 0, accuracy: 1e-3, "first frame reprojects onto itself → zero motion")
        }

        // Frame 2: translate the mover +X in world. Same node identity → the pass reprojects.
        mover.position = Vector3(0.5, 0, 0)
        let secondSnapshot = SceneRenderSnapshot.make(scene: scene, camera: camera)
        let secondMotion = try renderMotionAOV(
            pass: pass, snapshot: secondSnapshot, width: width, height: height,
            device: device, queue: queue, resourceCache: resourceCache)

        // The center pixel is on the mover. Its motion X must be non-zero and negative: the object moved
        // +X on screen, so its previous location was to the LEFT of the current pixel (prevPixel.x <
        // curPixel.x → motion.x < 0). Motion Y stays ~0 (pure horizontal move).
        let center = motionAt(secondMotion, x: width / 2, y: height / 2, width: width)
        XCTAssertLessThan(center.x, -0.25, "a +X screen move must reproject to a negative motion.x")
        XCTAssertEqual(center.y, 0, accuracy: 0.25, "a pure horizontal move keeps motion.y near zero")

        // A background pixel (corner) has no geometry motion and a static camera → still zero.
        let corner = motionAt(secondMotion, x: 1, y: 1, width: width)
        XCTAssertEqual(corner.x, 0, accuracy: 1e-2, "background under a static camera has zero motion")
        XCTAssertEqual(corner.y, 0, accuracy: 1e-2, "background under a static camera has zero motion")
    }

    /// Ghosting/reprojection-error probe: with a moving
    /// object, the motion AOV's reprojected previous position must land within the geometry's previous
    /// footprint. We measure the mean absolute motion magnitude on the mover and confirm it matches the
    /// analytic screen displacement — a smearing (camera-only) AOV would report ~0 here.
    @MainActor
    func testMoverMotionMagnitudeMatchesAnalyticScreenDisplacement() throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal device unavailable")
        }
        let library = try makeAtomicBaseLibrary(device: device)
        let width = 64
        let height = 64

        let scene = Scene(environment: SceneEnvironment(
            background: .color(Vector3(0, 0, 0), colorEncoding: .linear),
            ambientLight: .none
        ))
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 6), lookAt: .zero, fov: 45, far: 50)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        scene.addLight(type: .point, color: Vector3(1, 1, 1), intensity: 12, range: 40, position: Vector3(0, 2, 6))
        let material = BasicMaterial(color: Vector3(0.8, 0.8, 0.8), colorEncoding: .linear)
        let mover = scene.addMesh(name: "Mover", mesh: Primitives.plane(width: 2, depth: 2), material: material)
        mover.rotation = Vector3(Float.pi / 2, 0, 0) // faces the camera on +z

        let pass = MetalPathTracerPass(device: device, maximumDimension: max(width, height), frameSlotCount: 1)
        try pass.configure(library: library)
        let queue = try XCTUnwrap(device.makeCommandQueue())
        let resourceCache = MetalResourceCache(device: device)

        let firstSnapshot = SceneRenderSnapshot.make(scene: scene, camera: camera)
        _ = try renderMotionAOV(
            pass: pass, snapshot: firstSnapshot, width: width, height: height,
            device: device, queue: queue, resourceCache: resourceCache)

        let deltaWorldX: Float = 0.4
        mover.position = Vector3(deltaWorldX, 0, 0)
        let secondSnapshot = SceneRenderSnapshot.make(scene: scene, camera: camera)
        let secondMotion = try renderMotionAOV(
            pass: pass, snapshot: secondSnapshot, width: width, height: height,
            device: device, queue: queue, resourceCache: resourceCache)

        // Analytic expected pixel displacement of a point at world Z=0, distance 6 from a 45° fovY camera:
        //   pixel.x = (ndc.x*0.5 + 0.5) * width;  ndc.x = (worldX / (tan(fovY/2) * aspect)) / distance.
        // aspect = width/height = 1. distance along forward = 6.
        let fovY: Float = 45 * .pi / 180
        let tanHalf = tan(fovY / 2)
        let distance: Float = 6
        let ndcPerWorldX = 1.0 / (tanHalf * distance) // aspect == 1
        let expectedPixelDX = deltaWorldX * ndcPerWorldX * 0.5 * Float(width)

        // Mean |motion.x| over pixels that actually moved (the mover's footprint), the ghosting metric.
        var sum: Float = 0
        var count = 0
        for index in stride(from: 0, to: secondMotion.count, by: 2) {
            let mx = secondMotion[index]
            if abs(mx) > 0.05 {
                sum += abs(mx)
                count += 1
            }
        }
        XCTAssertGreaterThan(count, 0, "the mover must produce a non-empty motion footprint")
        let meanAbsMotionX = sum / Float(count)
        // The reprojected displacement must match the analytic screen displacement within a pixel.
        // A camera-only (smearing) AOV would report meanAbsMotionX ≈ 0 and fail this hard.
        XCTAssertEqual(meanAbsMotionX, expectedPixelDX, accuracy: 1.0,
                       "per-object reprojection must match analytic screen displacement (ghosting metric)")
    }

    /// Every inner sample must use the preceding displayed frame's camera matrix. The last sample
    /// owns the motion AOV; advancing the matrix inside the sample loop erased camera motion at N > 1.
    @MainActor
    func testMultisampleCameraMotionMatchesPreviousDisplayedFrame() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let library = try makeAtomicBaseLibrary(device: device)
        let queue = try XCTUnwrap(device.makeCommandQueue())
        let width = 32
        let variants = (device.supportsRaytracing ? [false, true] : [false]).flatMap { hardware in
            [1, 2, 4].map { (samples: $0, hardware: hardware) }
        }
        for (samples, hardware) in variants {
            let scene = Scene()
            let cameraNode = scene.addCamera(position: Vector3(0, 0, 6), lookAt: .zero, fov: 45, far: 50)
            let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
            let plane = scene.addMesh(name: "Surface", mesh: Primitives.plane(width: 8, depth: 8),
                                      material: BasicMaterial(color: Vector3(0.8, 0.8, 0.8)))
            plane.rotation = Vector3(Float.pi / 2, 0, 0) // faces the camera on +z
            var settings = RendererPathTracerSettings()
            settings.upscalerMode = .temporal
            settings.temporalSamplesPerFrame = samples
            let pass = MetalPathTracerPass(device: device, maximumDimension: width, frameSlotCount: 1,
                                           qualitySettings: settings)
            try pass.configure(library: library)
            let cache = MetalResourceCache(device: device)
            let builder = hardware ? MetalRTAccelerationStructureBuilder(device: device) : nil
            let expectedDX = Float(0.4) / (tan(Float.pi / 8) * 6) * Float(width) / 2
            for frameIndex in 0..<3 {
                cameraNode.position = Vector3(Float(frameIndex) * 0.4, 0, 6)
                let snapshot = SceneRenderSnapshot.make(scene: scene, camera: camera)
                let motion = try renderMotionAOV(pass: pass, snapshot: snapshot, width: width, height: width,
                                                device: device, queue: queue, resourceCache: cache, builder: builder)
                let center = motionAt(motion, x: width / 2, y: width / 2, width: width)
                XCTAssertEqual(center.x, frameIndex == 0 ? 0 : expectedDX, accuracy: 0.02,
                               "hardware=\(hardware), N=\(samples): camera moving right reprojects the surface to the right")
                XCTAssertEqual(center.y, 0, accuracy: 0.02)
            }
        }
    }

    // MARK: - Helpers

    private func motionAt(_ motion: [Float], x: Int, y: Int, width: Int) -> SIMD2<Float> {
        let base = (y * width + x) * 2
        return SIMD2<Float>(motion[base], motion[base + 1])
    }

    /// Renders one PT frame through `pass` and reads back the `rg16Float` motion AOV as interleaved
    /// `[x0, y0, x1, y1, ...]` floats (row-major).
    @MainActor
    private func renderMotionAOV(
        pass: MetalPathTracerPass,
        snapshot: SceneRenderSnapshot,
        width: Int,
        height: Int,
        device: MTLDevice,
        queue: MTLCommandQueue,
        resourceCache: MetalResourceCache,
        builder: MetalRTAccelerationStructureBuilder? = nil
    ) throws -> [Float] {
        let commandBuffer = try XCTUnwrap(queue.makeCommandBuffer())
        var stats = RendererStats()
        let frame: MetalPathTracerFrame
        if let builder {
            let acceleration = try XCTUnwrap(builder.makeFrame(snapshot: snapshot, commandBuffer: commandBuffer))
            frame = try XCTUnwrap(pass.renderMetalRT(
                snapshot: snapshot, requestedWidth: width, requestedHeight: height,
                exposure: 0, toneMappingMode: .none, frameSlot: 0,
                commandBuffer: commandBuffer, resourceCache: resourceCache,
                accelerationFrame: acceleration, stats: &stats))
        } else {
            frame = try XCTUnwrap(pass.render(
                snapshot: snapshot, requestedWidth: width, requestedHeight: height,
                exposure: 0, toneMappingMode: .none, frameSlot: 0,
                commandBuffer: commandBuffer, resourceCache: resourceCache, stats: &stats))
        }
        let motion = try XCTUnwrap(frame.motionTexture)
        XCTAssertEqual(motion.pixelFormat, .rg16Float)

        let componentCount = width * height * 2
        let bytesPerRow = width * 2 * MemoryLayout<Float16>.stride
        let readback = try XCTUnwrap(device.makeBuffer(
            length: componentCount * MemoryLayout<Float16>.stride, options: .storageModeShared))
        let blit = try XCTUnwrap(commandBuffer.makeBlitCommandEncoder())
        blit.copy(
            from: motion, sourceSlice: 0, sourceLevel: 0,
            sourceOrigin: MTLOrigin(x: 0, y: 0, z: 0),
            sourceSize: MTLSize(width: width, height: height, depth: 1),
            to: readback, destinationOffset: 0,
            destinationBytesPerRow: bytesPerRow,
            destinationBytesPerImage: componentCount * MemoryLayout<Float16>.stride)
        blit.endEncoding()
        commandBuffer.commit()
        commandBuffer.waitUntilCompleted()
        XCTAssertNil(commandBuffer.error)

        let raw = readback.contents().bindMemory(to: Float16.self, capacity: componentCount)
        return (0..<componentCount).map { Float(raw[$0]) }
    }

    private func makeAtomicBaseLibrary(device: MTLDevice) throws -> MTLLibrary {
        let testBundle = Bundle(for: PathTracerPerObjectMotionTests.self)
        let candidateBundles = [testBundle, Bundle.main]
        for bundle in candidateBundles {
            if let resourceURL = bundle.url(forResource: "Atomic_AtomicBase", withExtension: "bundle"),
               let resourceBundle = Bundle(url: resourceURL),
               let library = try? device.makeDefaultLibrary(bundle: resourceBundle) {
                return library
            }
            if let library = try? device.makeDefaultLibrary(bundle: bundle) {
                return library
            }
        }
        throw XCTSkip("AtomicBase Metal library unavailable")
    }
}

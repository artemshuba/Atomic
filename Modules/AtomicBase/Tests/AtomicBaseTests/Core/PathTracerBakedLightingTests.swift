import Metal
import XCTest
@testable import AtomicBase

/// Path-tracer shading of baked-lighting layers.
///
/// A host that authored its lighting as a bake used to *lose* it on switching to the path tracer: the
/// layers were carried through the frame key for invalidation purposes but never sampled, so the traced
/// image showed only whatever analytic lights and emissive surfaces happened to exist — for baked content,
/// close to nothing. The two modes were therefore non-comparable in the one situation where comparison
/// matters most: checking a bake against a traced reference.
final class PathTracerBakedLightingTests: XCTestCase {

    // MARK: - Packing

    @MainActor
    func testBakedLayersEnterTheAtlasAndReachThePackedTriangle() throws {
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 4), lookAt: .zero, fov: 60, far: 50)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        let material = TextureMaterial(diffuse: makeReference(seed: 0))
        material.lightmapTexture = makeReference(seed: 1)
        material.lightmapLayerTextures = [makeReference(seed: 2)]
        material.lightLayerWeights = [0.75, 0.25]
        scene.addMesh(name: "Baked", mesh: Primitives.quad(size: 2), material: material)

        let snapshot = SceneRenderSnapshot.make(scene: scene, camera: camera)
        let acceleration = MetalPathTracerPass.packAccelerationStructure(from: snapshot)

        XCTAssertEqual(
            acceleration.textureReferences.count, 3,
            "diffuse plus both baked-lighting layers must be packed into the path-tracer atlas"
        )
        let triangle = try XCTUnwrap(acceleration.triangles.first)
        XCTAssertEqual(triangle.lightmapUV2AndCount.z, 2, "two active layers")
        XCTAssertGreaterThanOrEqual(triangle.lightmapSlots.x, 0, "layer 0 resolved to an atlas slot")
        XCTAssertGreaterThanOrEqual(triangle.lightmapSlots.y, 0, "layer 1 resolved to an atlas slot")
        XCTAssertEqual(triangle.lightmapSlots.z, -1, "absent layers stay unbound")
        XCTAssertEqual(triangle.lightLayerWeights.x, 0.75, accuracy: 1e-6)
        XCTAssertEqual(triangle.lightLayerWeights.y, 0.25, accuracy: 1e-6)
    }

    @MainActor
    func testSecondUVSetReachesThePackedTriangle() throws {
        let white = Vector3(1, 1, 1)
        let mesh = Mesh(
            vertices: [
                Vertex(position: Vector3(-1, -1, 0), color: white, uv: Vector2(0, 0), uv1: Vector2(0.1, 0.2)),
                Vertex(position: Vector3(1, -1, 0), color: white, uv: Vector2(1, 0), uv1: Vector2(0.3, 0.4)),
                Vertex(position: Vector3(0, 1, 0), color: white, uv: Vector2(0.5, 1), uv1: Vector2(0.5, 0.6))
            ],
            indices: []
        )
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 4), lookAt: .zero, fov: 60, far: 50)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        let material = TextureMaterial()
        material.lightmapTexture = makeReference(seed: 1)
        scene.addMesh(name: "Baked", mesh: mesh, material: material)

        let snapshot = SceneRenderSnapshot.make(scene: scene, camera: camera)
        let triangle = try XCTUnwrap(
            MetalPathTracerPass.packAccelerationStructure(from: snapshot).triangles.first
        )

        // Corner order is the mesh's own; the packed corners must be the mesh's uv1 values verbatim —
        // the material UV transform belongs to the primary set only.
        XCTAssertEqual(triangle.lightmapUV01.x, 0.1, accuracy: 1e-6)
        XCTAssertEqual(triangle.lightmapUV01.y, 0.2, accuracy: 1e-6)
        XCTAssertEqual(triangle.lightmapUV01.z, 0.3, accuracy: 1e-6)
        XCTAssertEqual(triangle.lightmapUV01.w, 0.4, accuracy: 1e-6)
        XCTAssertEqual(triangle.lightmapUV2AndCount.x, 0.5, accuracy: 1e-6)
        XCTAssertEqual(triangle.lightmapUV2AndCount.y, 0.6, accuracy: 1e-6)
    }

    @MainActor
    func testNilLayerZeroDisablesTheWholeStack() throws {
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 4), lookAt: .zero, fov: 60, far: 50)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        let material = TextureMaterial()
        // Extra layers without layer 0 — the raster contract disables the stack; the PT must match.
        material.lightmapLayerTextures = [makeReference(seed: 2)]
        scene.addMesh(name: "NoBake", mesh: Primitives.quad(size: 2), material: material)

        let snapshot = SceneRenderSnapshot.make(scene: scene, camera: camera)
        let acceleration = MetalPathTracerPass.packAccelerationStructure(from: snapshot)
        let triangle = try XCTUnwrap(acceleration.triangles.first)

        XCTAssertEqual(triangle.lightmapUV2AndCount.z, 0)
        XCTAssertEqual(triangle.lightmapSlots, SIMD4<Float>(repeating: -1))
        XCTAssertTrue(acceleration.textureReferences.isEmpty)
    }

    // MARK: - Policy

    func testBakedLightingModeRidesTheUniformsAndDefaultsToTheRasterComposition() {
        XCTAssertEqual(RendererPathTracerSettings().bakedLightingMode, .albedoModulation)
        XCTAssertEqual(PathTracerBakedLightingMode.ignored.rawValue, 0)
        XCTAssertEqual(PathTracerBakedLightingMode.albedoModulation.rawValue, 1)
        XCTAssertEqual(PathTracerBakedLightingMode.emissive.rawValue, 2)
    }

    /// A weight mutation must stay a bounded, one-shot accumulation reset — the delivered
    /// baked-lighting-layer contract — now that the tracer also *shades* the layers.
    @MainActor
    func testWeightMutationChangesTheFrameKeyExactlyOnce() throws {
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 4), lookAt: .zero, fov: 60, far: 50)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        let material = TextureMaterial()
        material.lightmapTexture = makeReference(seed: 1)
        material.lightLayerWeights = [1]
        scene.addMesh(name: "Baked", mesh: Primitives.quad(size: 2), material: material)

        let before = PathTracerAccelerationKey(snapshot: SceneRenderSnapshot.make(scene: scene, camera: camera))
        material.lightLayerWeights = [0.5]
        let after = PathTracerAccelerationKey(snapshot: SceneRenderSnapshot.make(scene: scene, camera: camera))
        let again = PathTracerAccelerationKey(snapshot: SceneRenderSnapshot.make(scene: scene, camera: camera))

        XCTAssertNotEqual(before, after, "a weight change invalidates accumulation once")
        XCTAssertEqual(after, again, "an unchanged weight must not reset every frame")
    }

    // MARK: - Rendering

    /// The acceptance criterion: a scene whose only lighting is a baked layer must render recognisably in
    /// path-traced mode instead of losing it, and `.ignored` must reproduce the historical behavior so the
    /// treatment is genuinely selectable.
    ///
    /// The surface is unlit grey (`baseColor` 0.5) under a uniform half-intensity bake, so the expected
    /// radiance is analytic: `0.5 × 0.5 = 0.25` with the bake applied and `0.5` without it. Asserting the
    /// values — not just "brighter/darker" — pins the composition, not merely that something changed.
    @MainActor
    func testBakedOnlySceneComposesTheBakeExactlyAndIgnoredDropsIt() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal device unavailable") }
        let library = try makeAtomicBaseLibrary(device: device)
        let queue = try XCTUnwrap(device.makeCommandQueue())
        let cache = MetalResourceCache(device: device)

        let modulated = try renderBakedScene(
            mode: .albedoModulation, device: device, library: library, queue: queue, cache: cache)
        let ignored = try renderBakedScene(
            mode: .ignored, device: device, library: library, queue: queue, cache: cache)
        let emissive = try renderBakedScene(
            mode: .emissive, device: device, library: library, queue: queue, cache: cache)

        XCTAssertEqual(
            modulated, 0.25, accuracy: 0.02,
            "the path tracer must compose albedo × Σ(weight × layer), the raster composition"
        )
        XCTAssertEqual(
            ignored, 0.5, accuracy: 0.02,
            "`.ignored` keeps the historical behavior — the bake is not sampled at all"
        )
        XCTAssertEqual(
            emissive, modulated, accuracy: 0.02,
            "on an unlit surface the two active treatments coincide: outgoing radiance is albedo × bake"
        )
    }

    // MARK: - Helpers

    /// Mean luminance of a path-traced frame of a scene whose only light is a baked layer.
    @MainActor
    private func renderBakedScene(
        mode: PathTracerBakedLightingMode,
        device: MTLDevice,
        library: MTLLibrary,
        queue: MTLCommandQueue,
        cache: MetalResourceCache
    ) throws -> Float {
        let pass = MetalPathTracerPass(
            device: device,
            maximumDimension: 32,
            frameSlotCount: 1,
            qualitySettings: RendererPathTracerSettings(
                maxBounces: 2,
                denoiseStrength: 0,
                bakedLightingMode: mode
            ),
            // Baked layers only shade once their textures are resident; build the atlas up front so this
            // measures the shading, not the asynchronous atlas warm-up.
            buildsMaterialTextureAtlasSynchronously: true
        )
        try pass.configure(library: library)

        // No analytic lights, no emissive surfaces, black background and no ambient: the *only* possible
        // source of light in this scene is the baked layer.
        let scene = Scene(environment: SceneEnvironment(
            background: .color(Vector3(0, 0, 0), colorEncoding: .linear),
            ambientLight: .none
        ))
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 3), lookAt: .zero, fov: 60, far: 50)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        // Baked content is authored unlit: the bake *is* the lighting, so the surface bypasses the PBR
        // path and its resolved color is what reaches the film. This is the configuration that used to
        // render black in path-traced mode.
        let material = TextureMaterial()
        material.lightingEnabled = false
        material.surface.baseColor = Vector3(0.5, 0.5, 0.5)
        material.colorEncoding = .linear
        material.lightmapTexture = makeReference(seed: 9, value: 128)
        material.lightLayerWeights = [1]
        let quad = scene.addMesh(name: "Baked", mesh: Primitives.plane(width: 4, depth: 4), material: material)
        quad.rotation = Vector3(Float.pi / 2, 0, 0) // faces the camera on +z

        let snapshot = SceneRenderSnapshot.make(scene: scene, camera: camera)
        let commandBuffer = try XCTUnwrap(queue.makeCommandBuffer())
        var stats = RendererStats()
        let frame = try XCTUnwrap(pass.render(
            snapshot: snapshot,
            requestedWidth: 32,
            requestedHeight: 32,
            exposure: 0,
            toneMappingMode: .none,
            frameSlot: 0,
            commandBuffer: commandBuffer,
            resourceCache: cache,
            stats: &stats
        ))
        commandBuffer.commit()
        commandBuffer.waitUntilCompleted()
        XCTAssertNil(commandBuffer.error)
        return try meanLuminance(of: frame.texture, device: device, queue: queue)
    }

    private func meanLuminance(of texture: MTLTexture, device: MTLDevice, queue: MTLCommandQueue) throws -> Float {
        let componentCount = texture.width * texture.height * 4
        let bytesPerRow = texture.width * 4 * MemoryLayout<Float16>.stride
        // PT output is private GPU storage. Read it through an explicit completed blit.
        let staging = try XCTUnwrap(device.makeBuffer(length: bytesPerRow * texture.height, options: .storageModeShared))
        let commandBuffer = try XCTUnwrap(queue.makeCommandBuffer())
        let blit = try XCTUnwrap(commandBuffer.makeBlitCommandEncoder())
        blit.copy(from: texture, sourceSlice: 0, sourceLevel: 0, sourceOrigin: MTLOrigin(),
                  sourceSize: MTLSize(width: texture.width, height: texture.height, depth: 1),
                  to: staging, destinationOffset: 0, destinationBytesPerRow: bytesPerRow,
                  destinationBytesPerImage: bytesPerRow * texture.height)
        blit.endEncoding()
        commandBuffer.commit()
        commandBuffer.waitUntilCompleted()
        XCTAssertEqual(commandBuffer.status, .completed)
        XCTAssertNil(commandBuffer.error)
        let storage = staging.contents().bindMemory(to: Float16.self, capacity: componentCount)
        var total: Float = 0
        for index in stride(from: 0, to: componentCount, by: 4) {
            let r = Float(storage[index])
            let g = Float(storage[index + 1])
            let b = Float(storage[index + 2])
            total += 0.2126 * r + 0.7152 * g + 0.0722 * b
        }
        return total / Float(texture.width * texture.height)
    }

    /// A uniformly `value`-coloured texture. Each call allocates its own asset, so distinct layers resolve
    /// to distinct atlas slots; the pixels stay uniform so a sampled luminance is exactly predictable
    /// (`seed` only documents which layer a reference belongs to).
    private func makeReference(seed: UInt8, value: UInt8 = 200) -> TextureReference {
        let size = 4
        var bytes: [UInt8] = []
        bytes.reserveCapacity(size * size * 4)
        for _ in 0..<(size * size) {
            bytes.append(contentsOf: [value, value, value, 255])
        }
        let asset = DynamicTextureAsset(width: size, height: size, mipmapped: false, initialBytes: bytes)
        return TextureReference.dynamic(asset, colorEncoding: .linear).pinDynamicTextureForRenderFrame()
    }

    private func makeAtomicBaseLibrary(device: MTLDevice) throws -> MTLLibrary {
        let testBundle = Bundle(for: PathTracerBakedLightingTests.self)
        for bundle in [testBundle, Bundle.main] {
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

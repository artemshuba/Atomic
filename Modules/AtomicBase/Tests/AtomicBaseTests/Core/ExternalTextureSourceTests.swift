import Metal
import XCTest
@testable import AtomicBase

/// Contract tests for the runtime-only external GPU texture source (`TextureReference.external`):
/// identity is the handle object, the resource cache binds the host's texture as-is without caching,
/// a material can sample a `RenderViewSurface` colour texture with no CPU readback, the path-tracer
/// atlas skips it, and serialization drops it like every other non-file source.
@MainActor
final class ExternalTextureSourceTests: XCTestCase {
    private func makeDevice() throws -> MTLDevice {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal device unavailable")
        }
        return device
    }

    private func makeTexture(device: MTLDevice, label: String) throws -> MTLTexture {
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .rgba8Unorm, width: 4, height: 4, mipmapped: false)
        descriptor.storageMode = .shared
        descriptor.usage = [.shaderRead]
        let texture = try XCTUnwrap(device.makeTexture(descriptor: descriptor))
        texture.label = label
        return texture
    }

    private func pixel(in image: RenderedImage, x: Int, y: Int) -> (r: Int, g: Int, b: Int) {
        let index = (y * image.width + x) * 4
        return (
            Int(image.rgba8Pixels[index]),
            Int(image.rgba8Pixels[index + 1]),
            Int(image.rgba8Pixels[index + 2])
        )
    }

    // MARK: - Identity

    func testExternalReferenceIdentityIsTheHandleObjectNotTheTexture() throws {
        let device = try makeDevice()
        let texture = try makeTexture(device: device, label: "shared")
        let handleA = ExternalTextureHandle(texture: texture, sourceLabel: "A")
        let handleB = ExternalTextureHandle(texture: texture, sourceLabel: "B")

        let sameHandleOnce = TextureReference.external(handleA)
        let sameHandleTwice = TextureReference.external(handleA)
        let otherHandleSameTexture = TextureReference.external(handleB)

        XCTAssertEqual(sameHandleOnce, sameHandleTwice)
        XCTAssertEqual(sameHandleOnce.hashValue, sameHandleTwice.hashValue)
        XCTAssertNotEqual(
            sameHandleOnce, otherHandleSameTexture,
            "two handles around one texture are two references: identity is the handle, not the pixels")
        XCTAssertNotEqual(
            sameHandleOnce, TextureReference.external(handleA, colorEncoding: .linear),
            "colour encoding stays part of the reference identity like every other source")
        XCTAssertEqual(Set([sameHandleOnce, sameHandleTwice, otherHandleSameTexture]).count, 2)

        XCTAssertTrue(sameHandleOnce.externalTexture === handleA)
        XCTAssertNil(sameHandleOnce.fileURL)
        XCTAssertNil(sameHandleOnce.textureAsset)
        XCTAssertNil(sameHandleOnce.dynamicTextureAsset)
        XCTAssertNil(sameHandleOnce.animatedTextureAsset)
        XCTAssertEqual(sameHandleOnce.url.scheme, "atomic-external-texture")
        XCTAssertEqual(sameHandleOnce.resolvedFrame, sameHandleOnce)
        XCTAssertEqual(sameHandleOnce.residentFrames, [sameHandleOnce])
        XCTAssertEqual(sameHandleOnce.pinDynamicTextureForRenderFrame(), sameHandleOnce)
        XCTAssertEqual(sameHandleOnce.contentKey, sameHandleTwice.contentKey)

        // Both material families accept the source in their texture slots.
        let textured = TextureMaterial(diffuse: sameHandleOnce, normal: .external(handleB, colorEncoding: .linear))
        XCTAssertTrue(textured.diffuseTexture?.externalTexture === handleA)
        XCTAssertTrue(textured.normalTexture?.externalTexture === handleB)
        let shader = ShaderMaterial(shaderID: "test.external", textures: [sameHandleOnce, otherHandleSameTexture])
        XCTAssertEqual(shader.textures.count, 2)
        XCTAssertTrue(shader.textures[1].externalTexture === handleB)
    }

    // MARK: - Resource cache

    func testResourceCacheResolvesExternalReferenceToTheSameTextureWithoutCaching() throws {
        let device = try makeDevice()
        let texture = try makeTexture(device: device, label: "external")
        let handle = ExternalTextureHandle(texture: texture, sourceLabel: "cache test")
        let reference = TextureReference.external(handle)
        let cache = MetalResourceCache(device: device)
        var stats = RendererStats()

        let first = try XCTUnwrap(cache.resolveTexture(reference, stats: &stats))
        let second = try XCTUnwrap(cache.resolveTexture(reference, stats: &stats))

        XCTAssertTrue(first === texture, "the host's texture object itself is bound, not a copy")
        XCTAssertTrue(second === texture)
        XCTAssertEqual(cache.textureResourceCacheCount, 0, "an external texture never enters the cache")
        XCTAssertEqual(cache.textureResourceMemoryByteCount(), 0, "its bytes are the host's, not the renderer's")
        XCTAssertEqual(stats.textureUploadCount, 0)
        XCTAssertEqual(stats.textureCacheMissCount, 0)
        XCTAssertEqual(stats.textureCacheHitCount, 0)

        // Pruning against an active set without it has nothing to drop.
        cache.pruneTextureResourceCache(retaining: [], stats: &stats)
        XCTAssertEqual(stats.texturePruneCount, 0)
        XCTAssertTrue(try XCTUnwrap(cache.resolveTexture(reference, stats: &stats)) === texture)

        // The public loader agrees: loading an external reference is the texture itself.
        XCTAssertTrue(try TextureLoader(device: device).loadTexture(reference) === texture)
    }

    // MARK: - Rendering

    func testMaterialSamplesRenderViewColorTextureWithoutReadback() async throws {
        _ = try makeDevice()
        let renderer = try MetalRenderer()
        renderer.collectsDetailedStats = true

        // Source view: an unlit red quad that fills the frame.
        let redScene = Scene(environment: SceneEnvironment(
            background: .color(Vector3(0, 0, 1), colorEncoding: .linear)))
        let redCamera = redScene.addCamera(position: Vector3(0, 0, 2), lookAt: .zero, fov: 60)
        redScene.addMesh(
            name: "Red",
            mesh: Primitives.quad(size: 10),
            material: BasicMaterial(color: Vector3(1, 0, 0), isEmissive: true, lightingEnabled: false))

        let surface = try XCTUnwrap(renderer.makeRenderViewSurface(size: CGSize(width: 32, height: 32)))
        XCTAssertTrue(renderer.renderView(scene: redScene, camera: redCamera, to: surface))
        XCTAssertEqual(surface.revision, 1)

        // Consumer scene: an unlit white quad whose base colour is the render view's colour texture.
        let handle = ExternalTextureHandle(texture: surface.colorTexture, sourceLabel: "render view")
        let mirrorScene = Scene(environment: SceneEnvironment(
            background: .color(.zero, colorEncoding: .linear)))
        let mirrorCamera = mirrorScene.addCamera(position: Vector3(0, 0, 3), lookAt: .zero, fov: 60)
        mirrorScene.addMesh(
            name: "Mirror",
            mesh: Primitives.quad(size: 2),
            material: TextureMaterial(diffuse: .external(handle), lightingEnabled: false))

        let renderedRed = await renderer.renderImage(
            scene: mirrorScene, camera: mirrorCamera,
            size: CGSize(width: 48, height: 48), supersampleFactor: 1)
        let redImage = try XCTUnwrap(renderedRed)
        let redCenter = pixel(in: redImage, x: 24, y: 24)
        XCTAssertGreaterThan(redCenter.r, 150, "the quad must carry the render view's red")
        XCTAssertGreaterThan(redCenter.r, redCenter.g + 80, "white base x sampled red must zero green")
        XCTAssertGreaterThan(redCenter.r, redCenter.b + 80, "white base x sampled red must zero blue")
        let corner = pixel(in: redImage, x: 2, y: 2)
        XCTAssertLessThan(corner.r + corner.g + corner.b, 60, "background stays black")
        XCTAssertEqual(renderer.lastOffscreenRasterStats.textureUploadCount, 0, "sampling a GPU texture uploads nothing")
        XCTAssertEqual(renderer.lastOffscreenRasterStats.textureResourceCacheCount, 0, "and caches nothing")

        // Re-render the source view green: the same handle now samples green with no material change,
        // because identity is the handle, not its content.
        let greenScene = Scene(environment: SceneEnvironment(
            background: .color(Vector3(0, 0, 1), colorEncoding: .linear)))
        let greenCamera = greenScene.addCamera(position: Vector3(0, 0, 2), lookAt: .zero, fov: 60)
        greenScene.addMesh(
            name: "Green",
            mesh: Primitives.quad(size: 10),
            material: BasicMaterial(color: Vector3(0, 1, 0), isEmissive: true, lightingEnabled: false))
        XCTAssertTrue(renderer.renderView(scene: greenScene, camera: greenCamera, to: surface))
        XCTAssertEqual(surface.revision, 2)
        XCTAssertTrue(handle.texture === surface.colorTexture, "the surface keeps its texture object across renders")

        let renderedGreen = await renderer.renderImage(
            scene: mirrorScene, camera: mirrorCamera,
            size: CGSize(width: 48, height: 48), supersampleFactor: 1)
        let greenImage = try XCTUnwrap(renderedGreen)
        let greenCenter = pixel(in: greenImage, x: 24, y: 24)
        XCTAssertGreaterThan(greenCenter.g, 150, "the quad must follow the render view's new content")
        XCTAssertGreaterThan(greenCenter.g, greenCenter.r + 80)
        XCTAssertGreaterThan(greenCenter.g, greenCenter.b + 80)
    }

    // MARK: - Path tracer

    func testPathTracerAtlasCandidatesExcludeExternalTextures() throws {
        let device = try makeDevice()
        let handle = ExternalTextureHandle(texture: try makeTexture(device: device, label: "external"))
        let externalReference = TextureReference.external(handle)
        let fileReference = TextureReference(url: URL(fileURLWithPath: "/tmp/atomic-external-texture-tests/roughness.png"),
                                             colorEncoding: .linear)

        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 3), lookAt: .zero, fov: 60)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        scene.addMesh(
            name: "Mirror",
            mesh: Primitives.quad(size: 2),
            material: TextureMaterial(diffuse: externalReference, roughnessTexture: fileReference))

        let snapshot = SceneRenderSnapshot.make(scene: scene, camera: camera)
        let references = MetalPathTracerPass.materialTextureReferences(from: snapshot)

        XCTAssertEqual(references, [fileReference], "only CPU-backed references reach the atlas")
        let slots = MetalPathTracerPass.textureSlotsByReferenceForTesting(references)
        XCTAssertNil(slots[externalReference], "an external slot resolves to no atlas region (scalar-factor fallback)")
        XCTAssertEqual(slots[fileReference], 0)
    }

    // MARK: - Serialization

    func testExternalTextureIsDroppedByMaterialDocumentSerialization() throws {
        let device = try makeDevice()
        let handle = ExternalTextureHandle(texture: try makeTexture(device: device, label: "external"))
        let directoryURL = URL(fileURLWithPath: "/tmp/atomic-external-texture-tests/Materials", isDirectory: true)
        let material = TextureMaterial(
            diffuse: .external(handle),
            normal: .external(handle, colorEncoding: .linear),
            surface: SurfaceProperties(baseColor: Vector3(0.2, 0.4, 0.6), roughness: 0.3))

        let document = AtomicMaterialAssetDocument(material: material, targetDirectoryURL: directoryURL)

        XCTAssertEqual(document.type, "textured")
        XCTAssertNil(document.diffuseTexture, "an external texture has no file and must not serialize a path")
        XCTAssertNil(document.normalTexture)
        XCTAssertEqual(document.roughness, 0.3, "the scalar surface still round-trips")

        // The `.ascene` writer keys texture paths on `fileURL`, which an external reference never has.
        XCTAssertNil(TextureReference.external(handle).fileURL)

        let restored = try XCTUnwrap(try document.makeMaterial(baseURL: directoryURL) as? TextureMaterial)
        XCTAssertNil(restored.diffuseTexture)
        XCTAssertNil(restored.normalTexture)
        XCTAssertEqual(restored.surface.roughness, 0.3)
    }
}

import MetalKit
import XCTest
@testable import AtomicBase

@MainActor
final class LightmapTests: XCTestCase {
    private func redLightmap() -> TextureReference {
        solidLightmap(255, 0, 0)
    }

    private func solidLightmap(_ r: UInt8, _ g: UInt8, _ b: UInt8) -> TextureReference {
        TextureReference.generated(
            TextureAsset.rgba8Unorm(id: UUID(), revision: 0, width: 1, height: 1, bytes: [r, g, b, 255]),
            colorEncoding: .linear)
    }

    private func centerPixel(_ image: RenderedImage) -> (Int, Int, Int) {
        let index = ((image.height / 2) * image.width + image.width / 2) * 4
        return (Int(image.rgba8Pixels[index]),
                Int(image.rgba8Pixels[index + 1]),
                Int(image.rgba8Pixels[index + 2]))
    }

    /// A lightmap multiplies the surface albedo: an unlit white surface with a solid red lightmap
    /// renders red. This is the baked-lit path (e.g. Quake BSP) using the secondary UV.
    func testLightmapMultipliesAlbedoIntoOutput() async throws {
        let renderer = try MetalRenderer()
        let scene = Scene(environment: SceneEnvironment(
            background: .color(Vector3(0, 0, 0), colorEncoding: .linear)))
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 3), lookAt: .zero, fov: 60)
        scene.addMesh(
            name: "Wall",
            mesh: Primitives.cube(size: 2),
            material: TextureMaterial(lightmapTexture: redLightmap(), lightingEnabled: false))

        let __pt24 = await renderer.renderImage(
            scene: scene, camera: cameraNode,
            size: CGSize(width: 48, height: 48), supersampleFactor: 1)
        let image = try XCTUnwrap(__pt24)

        let index = (24 * 48 + 24) * 4
        let r = Int(image.rgba8Pixels[index])
        let g = Int(image.rgba8Pixels[index + 1])
        let b = Int(image.rgba8Pixels[index + 2])
        XCTAssertGreaterThan(r, 120, "lit-white x red-lightmap should be bright red")
        XCTAssertGreaterThan(r, g + 60, "lightmap must zero the green channel")
        XCTAssertGreaterThan(r, b + 60, "lightmap must zero the blue channel")
    }

    /// A textured material document round-trips its lightmap path into the live material (the
    /// .amaterial / .ascene save-load path the editor uses).
    func testTexturedMaterialDocumentRoundTripsLightmap() throws {
        let document = AtomicMaterialAssetDocument(
            type: "textured",
            diffuseTexture: "albedo.png",
            lightmapTexture: "lightmap.png")
        let material = try document.makeMaterial(
            baseURL: URL(fileURLWithPath: NSTemporaryDirectory(), isDirectory: true))
        let textured = try XCTUnwrap(material as? TextureMaterial)
        XCTAssertNotNil(textured.lightmapTexture, "lightmap path must round-trip into the material")
    }

    /// The collector keeps the lightmap texture resident by gathering its reference.
    func testLightmapTextureIsGatheredByCollector() throws {
        let lightmap = redLightmap()
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 3), lookAt: .zero, fov: 60)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        scene.addMesh(
            name: "Wall",
            mesh: Primitives.cube(size: 1),
            material: TextureMaterial(lightmapTexture: lightmap))

        let submission = SceneRenderCollector().collect(scene: scene, camera: camera)
        XCTAssertTrue(submission.activeTextureReferences.contains(lightmap))
    }

    // MARK: - Weighted baked-lighting layers

    /// A single layer with default weight 1 resolves to exactly one active layer with all weights 1 —
    /// the byte-identical parity guarantee with the pre-layers path.
    func testSingleLayerDefaultsResolveToLegacyBehavior() {
        let material = TextureMaterial(lightmapTexture: redLightmap())
        let resolved = material.resolvedLightLayers()
        XCTAssertEqual(resolved.count, 1)
        XCTAssertTrue(resolved.extraTextures.isEmpty)
        XCTAssertEqual(resolved.weights, SIMD4<Float>(1, 1, 1, 1))
    }

    /// Two layers scaled 0.5 each and summed equal one full layer: 0.5*red + 0.5*red == red. Proves the
    /// weighted composition sums layers (rather than picking one), on a lit-disabled white surface.
    func testTwoLayersSumByWeight() async throws {
        let renderer = try MetalRenderer()
        let scene = Scene(environment: SceneEnvironment(
            background: .color(Vector3(0, 0, 0), colorEncoding: .linear)))
        let camera = scene.addCamera(position: Vector3(0, 0, 3), lookAt: .zero, fov: 60)
        scene.addMesh(
            name: "Wall",
            mesh: Primitives.cube(size: 2),
            material: TextureMaterial(
                lightmapTexture: redLightmap(),
                lightmapLayerTextures: [redLightmap()],
                lightLayerWeights: [0.5, 0.5],
                lightingEnabled: false))

        let rendered = await renderer.renderImage(
            scene: scene, camera: camera, size: CGSize(width: 48, height: 48), supersampleFactor: 1)
        let image = try XCTUnwrap(rendered)
        let (r, g, b) = centerPixel(image)
        XCTAssertGreaterThan(r, 120, "0.5*red + 0.5*red should reconstruct full red")
        XCTAssertLessThan(g, 40, "green stays zero")
        XCTAssertLessThan(b, 40, "blue stays zero")
    }

    /// A layer weighted to 0 contributes nothing: red layer0 (weight 1) + green layer1 (weight 0)
    /// renders red, not yellow. Proves per-layer weighting actually gates each layer.
    func testZeroWeightSuppressesLayer() async throws {
        let renderer = try MetalRenderer()
        let scene = Scene(environment: SceneEnvironment(
            background: .color(Vector3(0, 0, 0), colorEncoding: .linear)))
        let camera = scene.addCamera(position: Vector3(0, 0, 3), lookAt: .zero, fov: 60)
        scene.addMesh(
            name: "Wall",
            mesh: Primitives.cube(size: 2),
            material: TextureMaterial(
                lightmapTexture: solidLightmap(255, 0, 0),
                lightmapLayerTextures: [solidLightmap(0, 255, 0)],
                lightLayerWeights: [1.0, 0.0],
                lightingEnabled: false))

        let rendered = await renderer.renderImage(
            scene: scene, camera: camera, size: CGSize(width: 48, height: 48), supersampleFactor: 1)
        let image = try XCTUnwrap(rendered)
        let (r, g, b) = centerPixel(image)
        XCTAssertGreaterThan(r, 120, "layer0 (red, weight 1) contributes")
        XCTAssertLessThan(g, 40, "layer1 (green, weight 0) must be suppressed")
        XCTAssertLessThan(b, 40, "blue stays zero")
    }

    /// Extra layers beyond the fixed maximum are ignored (clamped), and missing weights default to 1.
    func testResolutionClampsToMaximumLayers() {
        let extras = (0..<8).map { _ in redLightmap() }
        let material = TextureMaterial(
            lightmapTexture: redLightmap(),
            lightmapLayerTextures: extras,
            lightLayerWeights: [0.2])
        let resolved = material.resolvedLightLayers()
        XCTAssertEqual(resolved.count, MaterialUniforms.maximumLightLayerCount)
        XCTAssertEqual(resolved.extraTextures.count, MaterialUniforms.maximumLightLayerCount - 1)
        XCTAssertEqual(resolved.weights.x, 0.2, accuracy: 1e-6, "explicit weight kept")
        XCTAssertEqual(resolved.weights.y, 1.0, accuracy: 1e-6, "missing weight defaults to 1")
    }

    /// A `nil` layer 0 disables the whole stack even if extra layers are present.
    func testNilLayerZeroDisablesStack() {
        let material = TextureMaterial(
            lightmapTexture: nil,
            lightmapLayerTextures: [redLightmap()],
            lightLayerWeights: [1, 1])
        XCTAssertEqual(material.resolvedLightLayers().count, 0)
    }

    // MARK: - Identity stability

    /// Mutating `lightLayerWeights` in place on a live material does NOT bump the scene content
    /// revision — so it triggers no render-index rebuild — yet the next collected frame snapshot
    /// carries the new weights. This is the "cheap per-frame weight, no identity change" guarantee.
    func testWeightMutationDoesNotBumpContentRevision() throws {
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 3), lookAt: .zero, fov: 60)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        let material = TextureMaterial(
            lightmapTexture: redLightmap(),
            lightmapLayerTextures: [redLightmap()],
            lightLayerWeights: [1, 1])
        scene.addMesh(name: "Wall", mesh: Primitives.cube(size: 1), material: material)

        let collector = SceneRenderCollector()
        _ = collector.collect(scene: scene, camera: camera)
        let revisionAfterFirstCollect = scene.revisions.contentRevision

        // Animate the weight as a host would per frame.
        material.lightLayerWeights = [0.25, 0.75]
        XCTAssertEqual(scene.revisions.contentRevision, revisionAfterFirstCollect,
                       "weight mutation must not bump content revision (no render-index rebuild)")

        // The new weights still reach the render snapshot captured from the live material.
        let submission = collector.collect(scene: scene, camera: camera)
        let item = try XCTUnwrap(submission.renderItems.first)
        let liveMaterial = try XCTUnwrap(item.material as? TextureMaterial)
        let textureSnapshot = RenderTextureMaterialSnapshot(material: liveMaterial)
        XCTAssertEqual(textureSnapshot.lightLayerWeights.x, 0.25, accuracy: 1e-6)
        XCTAssertEqual(textureSnapshot.lightLayerWeights.y, 0.75, accuracy: 1e-6)
    }

    /// Reassigning the whole material (a genuine identity change) still bumps the content revision,
    /// so the contrast with an in-place weight mutation is explicit and asserted, not assumed.
    func testMaterialReassignmentDoesBumpContentRevision() throws {
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 3), lookAt: .zero, fov: 60)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        let node = scene.addMesh(name: "Wall", mesh: Primitives.cube(size: 1),
                                 material: TextureMaterial(lightmapTexture: redLightmap()))
        let mesh = try XCTUnwrap(node.getComponent(MeshComponent.self))
        _ = SceneRenderCollector().collect(scene: scene, camera: camera)
        let before = scene.revisions.contentRevision
        mesh.material = TextureMaterial(lightmapTexture: redLightmap())
        XCTAssertGreaterThan(scene.revisions.contentRevision, before,
                             "reassigning the material is an identity change and must bump the revision")
    }

    /// RT policy: a weight change is an explicit, bounded path-tracer accumulation invalidation. The
    /// path tracer keys progressive accumulation on the material snapshot (via `PathTracerFrameKey`),
    /// so two snapshots that differ only in `lightLayerWeights` must compare unequal — that inequality
    /// is what resets accumulation. Weight-equal snapshots must stay equal (no accidental resets).
    func testWeightChangeIsDetectableForPathTracerInvalidation() {
        let base = TextureMaterial(
            lightmapTexture: redLightmap(),
            lightLayerWeights: [1, 1, 1, 1])
        let unchanged = RenderTextureMaterialSnapshot(material: base)
        XCTAssertEqual(RenderTextureMaterialSnapshot(material: base), unchanged,
                       "identical weights must produce equal snapshots (no accidental PT reset)")

        base.lightLayerWeights = [0.5, 1, 1, 1]
        XCTAssertNotEqual(RenderTextureMaterialSnapshot(material: base), unchanged,
                          "a changed weight must produce an unequal snapshot (bounded PT invalidation)")
    }

    /// Rendering the same scene twice while only mutating a weight between frames performs no texture
    /// upload on the second frame — the weight is a pure uniform change, not a texture change.
    func testWeightMutationDoesNotReuploadTextures() async throws {
        let renderer = try MetalRenderer()
        let scene = Scene(environment: SceneEnvironment(
            background: .color(Vector3(0, 0, 0), colorEncoding: .linear)))
        let camera = scene.addCamera(position: Vector3(0, 0, 3), lookAt: .zero, fov: 60)
        let material = TextureMaterial(
            lightmapTexture: redLightmap(),
            lightmapLayerTextures: [solidLightmap(0, 255, 0)],
            lightLayerWeights: [1, 0],
            lightingEnabled: false)
        scene.addMesh(name: "Wall", mesh: Primitives.cube(size: 2), material: material)

        _ = await renderer.renderImage(
            scene: scene, camera: camera, size: CGSize(width: 48, height: 48), supersampleFactor: 1)

        material.lightLayerWeights = [0, 1]
        _ = await renderer.renderImage(
            scene: scene, camera: camera, size: CGSize(width: 48, height: 48), supersampleFactor: 1)
        XCTAssertEqual(renderer.stats.textureUploadCount, 0,
                       "a weight-only change must upload no textures on the second frame")
    }
}

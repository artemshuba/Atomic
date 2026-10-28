import XCTest
@testable import AtomicBase

/// Configurable portal-backdrop projection + animation clock:
/// the flattened-direction plane projection matches its documented formula, the legacy
/// equirectangular mode and its serialized form stay unchanged, the GPU material lanes pack both the
/// projection and the manual animation clock, and the path tracer's triangle lane-reuse carries the
/// full backdrop payload.
final class PortalBackdropSkyTests: XCTestCase {
    // MARK: - Projection math (CPU reference, shared with the GPU by render tests)

    func testEquirectangularUVMatchesAzimuthElevationFormula() {
        let projection = PortalBackdropProjection.cameraDirection
        let plusX = projection.projectedUV(direction: Vector3(1, 0, 0))
        XCTAssertEqual(plusX.x, 0.5, accuracy: 1e-5)
        XCTAssertEqual(plusX.y, 0.5, accuracy: 1e-5)

        let plusZ = projection.projectedUV(direction: Vector3(0, 0, 1))
        XCTAssertEqual(plusZ.x, 0.75, accuracy: 1e-5)
        XCTAssertEqual(plusZ.y, 0.5, accuracy: 1e-5)

        let up = projection.projectedUV(direction: Vector3(0, 1, 0))
        XCTAssertEqual(up.y, 1.0, accuracy: 1e-5)

        // Length-invariant: the mapping depends only on the ray direction.
        let scaled = projection.projectedUV(direction: Vector3(0, 0, 250))
        XCTAssertEqual(scaled.x, plusZ.x, accuracy: 1e-5)
        XCTAssertEqual(scaled.y, plusZ.y, accuracy: 1e-5)
    }

    func testFlattenedDirectionUVMatchesDocumentedFormula() {
        // upScale 3 / uvScale 6*63/128 are the classic compressed cloud-plane constants; expected
        // values are hand-derived from the documented formula, not from the implementation.
        let projection = PortalBackdropProjection.flattenedDirection(
            upAxis: .y, upScale: 3, uvScale: 2.953125)

        // Horizontal ray with a full vertical component: (1, 1, 0) flattens to (1, 3, 0),
        // |.| = sqrt(10), planar = (1/sqrt(10), 0) * 2.953125.
        let diagonal = projection.projectedUV(direction: Vector3(1, 1, 0))
        XCTAssertEqual(diagonal.x, 0.933859, accuracy: 1e-4)
        XCTAssertEqual(diagonal.y, 0, accuracy: 1e-5)

        // Nonzero vertical + both horizontal components: (1, 2, 2) -> (1, 6, 2), |.| = sqrt(41).
        let oblique = projection.projectedUV(direction: Vector3(1, 2, 2))
        XCTAssertEqual(oblique.x, 0.461201, accuracy: 1e-4)
        XCTAssertEqual(oblique.y, 0.922402, accuracy: 1e-4)

        // Length-invariant before flattening.
        let scaled = projection.projectedUV(direction: Vector3(10, 20, 20))
        XCTAssertEqual(scaled.x, oblique.x, accuracy: 1e-4)
        XCTAssertEqual(scaled.y, oblique.y, accuracy: 1e-4)
    }

    func testFlattenedDirectionUVHonorsUpAxisSelection() {
        // .z up: planar = (x, y); (0.5, 0.5, 1) with upScale 2 -> (0.5, 0.5, 2), |.| = sqrt(4.5).
        let zUp = PortalBackdropProjection.flattenedDirection(upAxis: .z, upScale: 2, uvScale: 1)
            .projectedUV(direction: Vector3(0.5, 0.5, 1))
        XCTAssertEqual(zUp.x, 0.235702, accuracy: 1e-4)
        XCTAssertEqual(zUp.y, 0.235702, accuracy: 1e-4)

        // .x up: planar = (y, z).
        let xUp = PortalBackdropProjection.flattenedDirection(upAxis: .x, upScale: 2, uvScale: 1)
            .projectedUV(direction: Vector3(1, 0.5, 0.5))
        XCTAssertEqual(xUp.x, 0.235702, accuracy: 1e-4)
        XCTAssertEqual(xUp.y, 0.235702, accuracy: 1e-4)
    }

    func testFlattenedDirectionUVDegenerateDirectionIsFinite() {
        // A pure-up ray with upScale 0 flattens to zero length; the mapping must stay finite.
        let uv = PortalBackdropProjection.flattenedDirection(upAxis: .y, upScale: 0, uvScale: 2)
            .projectedUV(direction: Vector3(0, 5, 0))
        XCTAssertEqual(uv, .zero)
    }

    // MARK: - Codable compatibility

    func testProjectionCodableRoundTripsBothModes() throws {
        let values: [PortalBackdropProjection] = [
            .cameraDirection,
            .flattenedDirection(upAxis: .z, upScale: 3, uvScale: 2.953125),
        ]
        let data = try JSONEncoder().encode(values)
        let decoded = try JSONDecoder().decode([PortalBackdropProjection].self, from: data)
        XCTAssertEqual(decoded, values)
    }

    func testProjectionDecodesLegacyRawStringAndKeepsLegacyEncoding() throws {
        // Archives written while the enum was String-raw-valued store a bare string.
        let legacy = Data("[\"cameraDirection\"]".utf8)
        let decoded = try JSONDecoder().decode([PortalBackdropProjection].self, from: legacy)
        XCTAssertEqual(decoded, [.cameraDirection])

        // And the default mode still encodes as exactly that legacy form.
        let encoded = try JSONEncoder().encode([PortalBackdropProjection.cameraDirection])
        XCTAssertEqual(String(decoding: encoded, as: UTF8.self), "[\"cameraDirection\"]")

        XCTAssertThrowsError(try JSONDecoder().decode(
            [PortalBackdropProjection].self, from: Data("[\"warpDrive\"]".utf8)))
    }

    // MARK: - Raster uniform packing

    private func makeBackdropSnapshot(
        projection: PortalBackdropProjection = .cameraDirection,
        timeSource: MaterialAnimationTimeSource = .renderer,
        animationPhase: Float = 0
    ) -> RasterPortalBackdropMaterialSnapshot {
        RasterPortalBackdropMaterialSnapshot(
            layers: [PortalBackdropLayer(scrollVelocity: Vector2(0.0625, 0.0625))],
            projection: projection,
            fallbackColor: Vector3(0.2, 0.3, 0.4),
            colorEncoding: .linear,
            timeSource: timeSource,
            animationPhase: animationPhase)
    }

    func testUniformPacksProjectionModeAndParameters() {
        let legacy = MaterialUniforms.portalBackdrop(
            material: makeBackdropSnapshot(),
            hasLayer0Texture: true,
            hasLayer1Texture: false)
        XCTAssertEqual(legacy.backdropOptions.y, 0)
        XCTAssertEqual(legacy.procedural, .zero, "equirect keeps the legacy zero lane")

        let flattened = MaterialUniforms.portalBackdrop(
            material: makeBackdropSnapshot(
                projection: .flattenedDirection(upAxis: .y, upScale: 3, uvScale: 2.953125)),
            hasLayer0Texture: true,
            hasLayer1Texture: false)
        XCTAssertEqual(flattened.backdropOptions.y, 1)
        XCTAssertEqual(flattened.procedural.x, 1, "up-axis index (y)")
        XCTAssertEqual(flattened.procedural.y, 3)
        XCTAssertEqual(flattened.procedural.z, 2.953125)
    }

    func testUniformPacksAnimationClock() {
        let renderer = MaterialUniforms.portalBackdrop(
            material: makeBackdropSnapshot(),
            hasLayer0Texture: true,
            hasLayer1Texture: false)
        XCTAssertEqual(renderer.gridFade.x, 0, "renderer clock keeps the legacy time source")

        let manual = MaterialUniforms.portalBackdrop(
            material: makeBackdropSnapshot(timeSource: .manual, animationPhase: 12.5),
            hasLayer0Texture: true,
            hasLayer1Texture: false)
        XCTAssertEqual(manual.gridFade.x, 1)
        XCTAssertEqual(manual.gridFade.y, 12.5)
    }

    // MARK: - Non-raster snapshot + path-tracer lane packing

    func testRenderMaterialSnapshotCapturesPortalBackdropCase() {
        let material = PortalBackdropMaterial(
            layers: [PortalBackdropLayer()],
            timeSource: .manual,
            animationPhase: 3)
        let snapshot = RenderMaterialSnapshot(material: material)
        guard case .portalBackdrop(let backdrop) = snapshot else {
            return XCTFail("portal material must capture as .portalBackdrop, got \(snapshot)")
        }
        XCTAssertEqual(backdrop.timeSource, .manual)
        XCTAssertEqual(backdrop.animationPhase, 3)
        XCTAssertEqual(snapshot.unpinnedTextureIdentity, snapshot,
                       "identity projection is equality-stable without dynamic pins")
    }

    @MainActor
    func testPathTracerPacksPortalBackdropLanes() throws {
        let redAsset = TextureAsset(
            width: 1, height: 1, pixelFormat: .rgba8Unorm, bytes: [255, 0, 0, 255])
        let greenAsset = TextureAsset(
            width: 1, height: 1, pixelFormat: .rgba8Unorm, bytes: [0, 255, 0, 255])

        let material = PortalBackdropMaterial(
            layers: [
                PortalBackdropLayer(
                    texture: TextureReference(source: .generated(redAsset), colorEncoding: .linear),
                    scrollVelocity: Vector2(0.0625, 0.0625)),
                PortalBackdropLayer(
                    texture: TextureReference(source: .generated(greenAsset), colorEncoding: .linear),
                    scrollVelocity: Vector2(0.125, 0.125),
                    opacity: 0.5,
                    uvTransform: MaterialUVTransform(
                        offset: Vector2(0.25, 0), scale: Vector2(2, 2))),
            ],
            projection: .flattenedDirection(upAxis: .y, upScale: 3, uvScale: 2.953125),
            fallbackColor: Vector3(0.2, 0.3, 0.4),
            colorEncoding: .linear,
            timeSource: .manual,
            animationPhase: 5)

        let scene = Scene(environment: SceneEnvironment(
            background: .color(Vector3(0, 0, 0), colorEncoding: .linear)))
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 8), lookAt: .zero, fov: 45)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        scene.addMesh(name: "Portal", mesh: Primitives.quad(size: 2), material: material)

        let snapshot = SceneRenderSnapshot.make(scene: scene, camera: camera)
        let acceleration = MetalPathTracerPass.packAccelerationStructure(from: snapshot)

        XCTAssertEqual(acceleration.textureReferences.count, 2, "both layer textures enter the atlas")
        let triangle = try XCTUnwrap(acceleration.triangles.first)

        XCTAssertEqual(triangle.normalAndLighting.w, -1, "portal-backdrop marker")
        XCTAssertEqual(triangle.material.z, 0, "portal backdrops are not NEE emitters")
        XCTAssertEqual(triangle.baseColorAndRoughness.x, 0.2, accuracy: 1e-5)
        XCTAssertEqual(triangle.baseColorAndRoughness.y, 0.3, accuracy: 1e-5)
        XCTAssertEqual(triangle.baseColorAndRoughness.z, 0.4, accuracy: 1e-5)

        XCTAssertEqual(triangle.textureSlots.x, 0, "layer0 atlas slot")
        XCTAssertEqual(triangle.textureSlots.y, 1, "layer1 atlas slot")

        XCTAssertEqual(triangle.clearcoat, SIMD4<Float>(0, 0, 1, 1), "layer0 uvTransform")
        XCTAssertEqual(triangle.sheen, SIMD4<Float>(0.25, 0, 2, 2), "layer1 uvTransform")
        XCTAssertEqual(triangle.anisotropy, SIMD4<Float>(0.0625, 0.0625, 1, 1),
                       "layer0 scroll + opacity + has-texture")
        XCTAssertEqual(triangle.transmission, SIMD4<Float>(0.125, 0.125, 0.5, 1),
                       "layer1 scroll + opacity + has-texture")

        XCTAssertEqual(triangle.attenuationAndSubsurface.x, 1, "flattened projection mode")
        XCTAssertEqual(triangle.attenuationAndSubsurface.y, 1, "up-axis index (y)")
        XCTAssertEqual(triangle.attenuationAndSubsurface.z, 3)
        XCTAssertEqual(triangle.attenuationAndSubsurface.w, 2.953125)
        XCTAssertEqual(triangle.subsurfaceColorAndRadius.x, 5, "manual phase resolved at packing")
    }

    @MainActor
    func testPathTracerResolvesRendererClockToFrozenPhaseZero() throws {
        let material = PortalBackdropMaterial(
            layers: [PortalBackdropLayer(scrollVelocity: Vector2(1, 0))],
            fallbackColor: Vector3(0.5, 0.5, 0.5))

        let scene = Scene(environment: SceneEnvironment(
            background: .color(Vector3(0, 0, 0), colorEncoding: .linear)))
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 8), lookAt: .zero, fov: 45)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        scene.addMesh(name: "Portal", mesh: Primitives.quad(size: 2), material: material)

        let snapshot = SceneRenderSnapshot.make(scene: scene, camera: camera)
        let acceleration = MetalPathTracerPass.packAccelerationStructure(from: snapshot)
        let triangle = try XCTUnwrap(acceleration.triangles.first)
        XCTAssertEqual(triangle.subsurfaceColorAndRadius.x, 0,
                       "the renderer clock freezes at phase 0 in the path tracer, so progressive "
                       + "accumulation never resets from wall-time scroll")
    }

    /// A manual-phase change must change the path tracer's frame key (the explicit, bounded
    /// accumulation invalidation), while an unchanged material must not.
    @MainActor
    func testManualPhaseChangeIsAnExplicitFrameKeyInvalidation() throws {
        let material = PortalBackdropMaterial(
            layers: [PortalBackdropLayer(scrollVelocity: Vector2(0.0625, 0))],
            timeSource: .manual,
            animationPhase: 0)

        let scene = Scene(environment: SceneEnvironment(
            background: .color(Vector3(0, 0, 0), colorEncoding: .linear)))
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 8), lookAt: .zero, fov: 45)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        scene.addMesh(name: "Portal", mesh: Primitives.quad(size: 2), material: material)

        let keyA = PathTracerFrameKey(snapshot: SceneRenderSnapshot.make(scene: scene, camera: camera))
        let keyB = PathTracerFrameKey(snapshot: SceneRenderSnapshot.make(scene: scene, camera: camera))
        XCTAssertEqual(keyA, keyB, "an untouched backdrop must not invalidate accumulation")

        material.animationPhase = 0.5
        let keyC = PathTracerFrameKey(snapshot: SceneRenderSnapshot.make(scene: scene, camera: camera))
        XCTAssertNotEqual(keyA, keyC, "advancing the manual phase is a bounded, explicit invalidation")
    }
}

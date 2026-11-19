import CoreGraphics
import Foundation
import ImageIO
import UniformTypeIdentifiers
import XCTest
@testable import AtomicBase

/// Pixel-level visual regression for the raster image paths, replacing the manual "look at the
/// viewport / compare screenshots by eye" step. Covers both the offscreen still path (`renderImage`)
/// and — via ``testGoldenLiveAccumulatedForwardPath`` — the *live* frame path
/// (`renderAccumulatedImage` drives `renderFrame`/`assembleFrameGraph`/`renderRasterOutput` into a
/// readable target). The live anchor is the MetalRenderer-decomposition Slice −1 safety net: the
/// offscreen goldens are a sibling pipeline and would stay green even if a decomposition slice moved
/// live-path pixels.
///
/// References live in `Tests/AtomicBaseTests/Resources/GoldenImages/`. To (re)record them after an
/// *intentional* visual change:
///
///     ATOMIC_RECORD_GOLDEN_IMAGES=1 swift test --filter GoldenImageRegressionTests
///
/// then review the changed PNGs (they are the review artifact) and commit them.
///
/// Comparison is tolerant to tiny GPU/driver variation (mean per-channel error and a bad-pixel
/// budget) but fails loudly on real look changes; on failure the actual image and a difference
/// heat map are written to a temp directory and attached to the test log.
@MainActor
final class GoldenImageRegressionTests: XCTestCase {
    // MARK: - Cases

    func testGoldenInteriorThinWallShadow() async throws {
        let renderer = try makeRenderer()
        defer { renderer.teardown() }
        let (scene, camera, _) = makeThinWallRoom()
        let output = await renderer.renderAccumulatedImage(scene: scene, camera: camera,
            size: CGSize(width: 320, height: 240), frames: 3)
        try assertMatchesGolden(try XCTUnwrap(output), named: "interior_thin_wall_shadow")
    }

    func testThinWallCastsVisibleShadowWithoutChangingGeometry() async throws {
        let renderer = try makeRenderer()
        defer { renderer.teardown() }
        let (scene, camera, wall) = makeThinWallRoom()
        let shadowedValue = await renderer.renderAccumulatedImage(scene: scene, camera: camera,
            size: CGSize(width: 320, height: 240), frames: 3)
        let shadowed = try XCTUnwrap(shadowedValue)
        wall.getComponent(MeshComponent.self)?.castsShadows = false
        let unshadowedValue = await renderer.renderAccumulatedImage(scene: scene, camera: camera,
            size: CGSize(width: 320, height: 240), frames: 3)
        let unshadowed = try XCTUnwrap(unshadowedValue)
        let darkening = zip(unshadowed.rgba8Pixels, shadowed.rgba8Pixels).reduce(0) { $0 + Int($1.0) - Int($1.1) }
        XCTAssertGreaterThan(darkening, 10_000, "The 2 cm wall must visibly shadow the unchanged floor")
    }

    func testGoldenInteriorGlassAndEightLocalLights() async throws {
        let renderer = try makeRenderer()
        defer { renderer.teardown() }
        let (scene, camera, _, _) = makeGlassRoom()
        let output = await renderer.renderAccumulatedImage(scene: scene, camera: camera,
            size: CGSize(width: 320, height: 240), frames: 3)
        try assertMatchesGolden(try XCTUnwrap(output), named: "interior_glass_eight_lights")
    }

    func testInteriorGlassRevealsBackgroundAndLocalLightsAreAdditive() async throws {
        let renderer = try makeRenderer()
        defer { renderer.teardown() }
        let (scene, camera, glass, lights) = makeGlassRoom()
        func render() async throws -> RenderedImage {
            let output = await renderer.renderAccumulatedImage(scene: scene, camera: camera,
                size: CGSize(width: 320, height: 240), frames: 3)
            return try XCTUnwrap(output)
        }
        let transparent = try await render()
        let material = try XCTUnwrap(glass.getComponent(MeshComponent.self)?.material as? BasicMaterial)
        material.transmission = 0
        let opaque = try await render()
        glass.isVisible = false
        let absent = try await render()
        func difference(_ a: RenderedImage, _ b: RenderedImage) -> Int {
            zip(a.rgba8Pixels, b.rgba8Pixels).reduce(0) { $0 + abs(Int($1.0) - Int($1.1)) }
        }
        XCTAssertLessThan(difference(transparent, absent), difference(opaque, absent),
                          "Transmission must reveal the colored objects behind the divider")
        for light in lights.dropFirst() { light.getComponent(LightComponent.self)?.intensity = 0 }
        let oneLight = try await render()
        let brightening = zip(absent.rgba8Pixels, oneLight.rgba8Pixels).reduce(0) { $0 + Int($1.0) - Int($1.1) }
        XCTAssertGreaterThan(brightening, 10_000, "The other seven local lights must brighten visible surfaces")
    }

    private func makeThinWallRoom() -> (Scene, Node, Node) {
        let scene = Scene(environment: .init(background: .color(Vector3(0.03, 0.03, 0.04)), ambientLight: .none))
        let camera = scene.addCamera(position: Vector3(4, 4, 7), lookAt: Vector3(0, 0.7, 0), fov: 55)
        scene.addMesh(name: "Floor", mesh: Primitives.plane(width: 10, depth: 10),
                      material: BasicMaterial(color: Vector3(0.65, 0.65, 0.65)))
        let wall = scene.addMesh(name: "2 cm wall", mesh: Primitives.cube(size: 1),
            material: BasicMaterial(color: Vector3(0.8, 0.7, 0.5), cullMode: .none),
            position: Vector3(0, 1, 0), scale: Vector3(3, 2, 0.02))
        scene.addLight(type: .point, intensity: 2, range: 25, castsShadows: true, position: Vector3(-2, 4, -2))
        return (scene, camera, wall)
    }

    private func makeGlassRoom() -> (Scene, Node, Node, [Node]) {
        let scene = Scene(environment: .init(background: .color(Vector3(0.03, 0.03, 0.04)),
                                            ambientLight: .color(Vector3(0.02, 0.02, 0.02))))
        let camera = scene.addCamera(position: Vector3(0, 3, 7), lookAt: Vector3(0, 1, 0), fov: 55)
        scene.addMesh(name: "Floor", mesh: Primitives.plane(width: 8, depth: 8),
                      material: BasicMaterial(color: Vector3(0.65, 0.65, 0.65)))
        for index in 0..<3 {
            scene.addMesh(name: "Behind glass \(index)", mesh: Primitives.sphere(radius: 0.55),
                material: BasicMaterial(color: index == 0 ? Vector3(0.8, 0.1, 0.05) : index == 1
                    ? Vector3(0.1, 0.7, 0.1) : Vector3(0.05, 0.15, 0.8)),
                position: Vector3(Float(index - 1) * 1.25, 0.7, -0.8))
        }
        let glass = scene.addMesh(name: "Glass divider", mesh: Primitives.quad(size: 1),
            material: BasicMaterial(color: Vector3(0.8, 0.9, 1), roughness: 0.08,
                                    transmission: 0.9, ior: 1.45, thickness: 0.02, cullMode: .none),
            position: Vector3(0, 1.2, 0.3), scale: Vector3(4.3, 2.4, 1), castsShadows: false)
        var lights: [Node] = []
        for index in 0..<8 {
            lights.append(scene.addLight(type: .point, intensity: 0.4, range: 10,
                position: Vector3(Float(index % 4) * 1.7 - 2.55, 3, index < 4 ? -2 : 2)))
        }
        return (scene, camera, glass, lights)
    }

    func testGoldenKitchenSinkForward() async throws {
        let renderer = try makeRenderer()
        let (scene, camera) = makeKitchenSinkScene()
        let __pt7 = await renderer.renderImage(
            scene: scene, camera: camera, size: CGSize(width: 320, height: 240), supersampleFactor: 1)
        let image = try XCTUnwrap(__pt7)
        try assertMatchesGolden(image, named: "kitchen_sink_forward")
    }

    func testGoldenKitchenSinkPostProcessed() async throws {
        let renderer = try makeRenderer()
        renderer.bloom.isEnabled = true
        let (scene, camera) = makeKitchenSinkScene()
        let __pt8 = await renderer.renderImage(
            scene: scene, camera: camera, size: CGSize(width: 320, height: 240),
            options: RenderImageOptions(supersampleFactor: 1, includesPostProcessing: true))
        let image = try XCTUnwrap(__pt8)
        try assertMatchesGolden(image, named: "kitchen_sink_post")
    }

    func testGoldenTransparencyAndEmission() async throws {
        let renderer = try makeRenderer()
        let (scene, camera) = makeTransparencyEmissionScene()
        let __pt9 = await renderer.renderImage(
            scene: scene, camera: camera, size: CGSize(width: 320, height: 240), supersampleFactor: 1)
        let image = try XCTUnwrap(__pt9)
        try assertMatchesGolden(image, named: "transparency_emission_forward")
    }

    func testGoldenProceduralSkyBackground() async throws {
        let renderer = try makeRenderer()
        let scene = Scene(environment: SceneEnvironment(
            background: .proceduralSky(ProceduralSky()),
            ambientLight: .color(Vector3(0.05, 0.05, 0.06))
        ))
        let camera = scene.addCamera(position: Vector3(0, 0.5, 4), lookAt: Vector3(0, 0.6, 0), fov: 70)
        scene.addLight(type: .directional, intensity: 1, rotation: Vector3(-0.7, 0.4, 0))
        scene.addMesh(
            name: "Anchor",
            mesh: Primitives.sphere(radius: 0.5),
            material: BasicMaterial(color: Vector3(0.7, 0.7, 0.72)),
            position: Vector3(0, 0.2, 0)
        )
        let __pt10 = await renderer.renderImage(
            scene: scene, camera: camera, size: CGSize(width: 320, height: 240), supersampleFactor: 1)
        let image = try XCTUnwrap(__pt10)
        try assertMatchesGolden(image, named: "procedural_sky_forward")
    }

    // MARK: - Live raster path anchor (decomposition Slice −1)

    /// Renders the same kitchen-sink scene as ``testGoldenKitchenSinkForward`` but through the *live*
    /// raster frame path: `renderAccumulatedImage` runs the full `renderFrame` →
    /// `assembleFrameGraph` → `renderRasterOutput` pipeline N times into a renderer-owned readable
    /// target (no view, no drawable, no present). That is precisely the ~2400-line hot path the
    /// MetalRenderer decomposition moves, and which the `renderImage` goldens above
    /// never touch — so this is the pixel gate that makes "byte-identical" real for it.
    ///
    /// Non-temporal (default MSAA, no TAA jitter) so the last accumulated frame is byte-stable across
    /// runs. Its own golden, distinct from the offscreen kitchen-sink reference (the two pipelines
    /// resolve differently by design: MSAA vs single-sample supersample).
    func testGoldenLiveAccumulatedForwardPath() async throws {
        let renderer = try makeRenderer()
        let (scene, camera) = makeKitchenSinkScene()
        let rendered = await renderer.renderAccumulatedImage(
            scene: scene, camera: camera, size: CGSize(width: 320, height: 240), frames: 3)
        let image = try XCTUnwrap(
            rendered, "the live accumulated raster path must render into a readable target")
        try assertMatchesGolden(image, named: "kitchen_sink_live_forward")
    }

    // MARK: - Path-tracer goldens
    //
    // PT is Monte Carlo, so determinism requires pinning everything that affects sampling:
    // a fixed sample budget (never `.timeBudget`), hash-based RNG keyed on (pixel, sample) —
    // which the shader already uses — denoise off, native presentation (no MetalFX), and one
    // backend (`.compute`, available on every Metal device; `.hardware` intersects with
    // different arithmetic and would need its own references).

    func testGoldenPathTracerKitchenSink() async throws {
        let renderer = try makePathTracerRenderer()
        let (scene, camera) = makeKitchenSinkScene()
        let __pt11 = await renderer.renderImage(
            scene: scene, camera: camera, size: CGSize(width: 192, height: 144), supersampleFactor: 1)
        let image = try XCTUnwrap(__pt11)
        try assertMatchesGolden(image, named: "pt_kitchen_sink_compute")
    }

    func testGoldenPathTracerTransparencyAndEmission() async throws {
        let renderer = try makePathTracerRenderer()
        let (scene, camera) = makeTransparencyEmissionScene()
        let __pt12 = await renderer.renderImage(
            scene: scene, camera: camera, size: CGSize(width: 192, height: 144), supersampleFactor: 1)
        let image = try XCTUnwrap(__pt12)
        try assertMatchesGolden(image, named: "pt_transparency_emission_compute")
    }

    // MARK: - Thin-lens depth of field

    /// Three spheres at increasing depth — a foreground sphere (screen-left), a focus-plane sphere
    /// (centred, at ``CameraComponent/focusDistance``), and a background sphere (screen-right) — rendered
    /// with a non-zero ``CameraComponent/aperture``. The centre sphere stays sharp while the fore/background
    /// spheres soften into bokeh. Deterministic (procedural, fixed sample budget, `.compute` backend).
    func testGoldenPathTracerDepthOfField() async throws {
        let renderer = try makePathTracerRenderer()
        let (scene, camera) = makeDepthOfFieldScene(aperture: 0.25)
        let __ptDof = await renderer.renderImage(
            scene: scene, camera: camera, size: CGSize(width: 192, height: 144), supersampleFactor: 1)
        let image = try XCTUnwrap(__ptDof)
        try assertMatchesGolden(image, named: "dof_bokeh")
    }

    /// Behavioural proof of the thin-lens model, independent of the golden: rendering the same scene with a
    /// pinhole (`aperture == 0`) and with a wide aperture must leave the on-focus centre sphere essentially
    /// unchanged while the off-focus fore/background spheres blur. So the pinhole-vs-DoF difference in the
    /// left/right screen bands (off focus) must exceed the difference in the centre band (on focus).
    func testPathTracerDepthOfFieldBlursOffFocusGeometry() async throws {
        let size = CGSize(width: 192, height: 144)

        let pinholeRenderer = try makePathTracerRenderer()
        let (pinholeScene, pinholeCamera) = makeDepthOfFieldScene(aperture: 0)
        let pinholeRendered = await pinholeRenderer.renderImage(
            scene: pinholeScene, camera: pinholeCamera, size: size, supersampleFactor: 1)
        let pinhole = try XCTUnwrap(pinholeRendered)

        let dofRenderer = try makePathTracerRenderer()
        let (dofScene, dofCamera) = makeDepthOfFieldScene(aperture: 0.25)
        let dofRendered = await dofRenderer.renderImage(
            scene: dofScene, camera: dofCamera, size: size, supersampleFactor: 1)
        let dof = try XCTUnwrap(dofRendered)

        // Rows are constrained to the sphere band; the fore/background spheres sit left/right of centre by
        // construction (world x sign maps to screen side), the focus sphere is on the optical axis (centre).
        let rows = 0.25...0.75
        let centreDiff = meanChannelDifference(pinhole, dof, xRange: 0.42...0.58, yRange: rows)
        let leftDiff = meanChannelDifference(pinhole, dof, xRange: 0.0...0.35, yRange: rows)
        let rightDiff = meanChannelDifference(pinhole, dof, xRange: 0.65...1.0, yRange: rows)

        // The on-focus centre sphere is essentially unchanged; the off-focus fore/background spheres blur.
        XCTAssertLessThan(centreDiff, 0.6,
            "The on-focus centre sphere must stay sharp (near-identical to pinhole); got \(centreDiff)")
        XCTAssertGreaterThan(leftDiff, 2.0,
            "The near foreground must blur strongly under aperture; got \(leftDiff)")
        XCTAssertGreaterThan(rightDiff, 0.35,
            "The far background must blur under aperture; got \(rightDiff)")
        // Off-focus geometry must change materially more than the on-focus plane (bokeh vs sharp focus).
        XCTAssertGreaterThan(leftDiff, centreDiff * 2.0,
            "Foreground blur (\(leftDiff)) must dominate the on-focus centre change (\(centreDiff))")
        XCTAssertGreaterThan(rightDiff, centreDiff * 1.5,
            "Background blur (\(rightDiff)) must exceed the on-focus centre change (\(centreDiff))")
    }

    /// Depth of field must stay deterministic: the same seed + sample budget yields bit-identical pixels
    /// across two independent renders (bokeh converges reproducibly, no per-run RNG drift).
    func testPathTracerDepthOfFieldIsDeterministic() async throws {
        let size = CGSize(width: 160, height: 120)

        let rendererA = try makePathTracerRenderer()
        let (sceneA, cameraA) = makeDepthOfFieldScene(aperture: 0.25)
        let renderedA = await rendererA.renderImage(
            scene: sceneA, camera: cameraA, size: size, supersampleFactor: 1)
        let imageA = try XCTUnwrap(renderedA)

        let rendererB = try makePathTracerRenderer()
        let (sceneB, cameraB) = makeDepthOfFieldScene(aperture: 0.25)
        let renderedB = await rendererB.renderImage(
            scene: sceneB, camera: cameraB, size: size, supersampleFactor: 1)
        let imageB = try XCTUnwrap(renderedB)

        XCTAssertEqual(imageA.width, imageB.width)
        XCTAssertEqual(imageA.height, imageB.height)
        XCTAssertEqual(imageA.rgba8Pixels, imageB.rgba8Pixels,
            "Depth-of-field renders must be bit-identical under a fixed seed and sample budget")
    }

    /// The engine's default PT display transform (filmic) applied to a brightly-lit enclosed interior with
    /// **no** host-side tone-mapping/exposure override. Highlights must roll off into range
    /// rather than clamping to white, so the walls retain shading instead of vanishing into the bright
    /// background. This golden is recorded WITH the new default, unlike the pinned `.none` integrator
    /// goldens above.
    func testGoldenPathTracerBrightInteriorDefaultTransform() async throws {
        let renderer = try makeBrightInteriorRenderer()
        let (scene, camera) = makeBrightInteriorScene()
        let __ptBright = await renderer.renderImage(
            scene: scene, camera: camera, size: CGSize(width: 192, height: 144), supersampleFactor: 1)
        let image = try XCTUnwrap(__ptBright)
        try assertMatchesGolden(image, named: "pt_bright_interior_default_transform")
    }

    /// Clip-percentage probe (~19% → ~0%): the same
    /// bright-interior fixture clips a large fraction of pixels to pure white under an explicit `.none`
    /// resolve, and that fraction collapses to near zero under the engine's default filmic transform. This
    /// asserts the behavioral win directly, independent of the golden reference.
    func testPathTracerDefaultTransformEliminatesHighlightClipping() async throws {
        let (scene, camera) = makeBrightInteriorScene()
        let size = CGSize(width: 192, height: 144)

        // Baseline: raw HDR resolve (host opts into `.none`) — the pre-0.7 default that clips.
        let rawRenderer = try makeBrightInteriorRenderer()
        rawRenderer.pathTracerSettings.pathTracerDisplayTransform = RendererToneMappingMode.none
        let rawRendered = await rawRenderer.renderImage(
            scene: scene, camera: camera, size: size, supersampleFactor: 1)
        let rawImage = try XCTUnwrap(rawRendered)
        let rawClip = clippedToWhiteFraction(rawImage)

        // Engine default (filmic): no host override.
        let defaultRenderer = try makeBrightInteriorRenderer()
        let defaultRendered = await defaultRenderer.renderImage(
            scene: scene, camera: camera, size: size, supersampleFactor: 1)
        let defaultImage = try XCTUnwrap(defaultRendered)
        let defaultClip = clippedToWhiteFraction(defaultImage)

        // The raw resolve clips a substantial region; the default resolve nearly eliminates it.
        XCTAssertGreaterThan(
            rawClip, 0.10,
            "Expected raw `.none` resolve to clip a large fraction to white (got \(rawClip * 100)%)")
        XCTAssertLessThan(
            defaultClip, 0.01,
            "Expected default filmic resolve to nearly eliminate clipping (got \(defaultClip * 100)%)")
        XCTAssertLessThan(
            defaultClip, rawClip,
            "Default transform must reduce clipping vs `.none`")
    }

    // MARK: - Post-process beauty stack on the PT still

    /// The path-traced still runs the shared beauty post stack (bloom on emissives + color grade +
    /// vignette) when `includesPostProcessing` is set, and is tone-map-only otherwise. The emission
    /// fixture drives a clear difference between the two, proving the opt-in wiring end-to-end; the two
    /// post-on renders being byte-identical proves it is deterministic under the fixed seed. Post-off is
    /// the same code path the pinned PT goldens exercise, so their unchanged pass is the byte-identical
    /// proof for the default.
    func testPathTracerStillPostProcessingIsOptInAndDeterministic() async throws {
        let renderer = try makePathTracerRenderer()
        renderer.bloom = RendererBloomSettings(isEnabled: true, threshold: 0.6, intensity: 2.5)
        renderer.colorGrading = RendererColorGradeSettings(
            isEnabled: true,
            tint: Vector3(1.06, 1.0, 0.9),
            saturation: 1.25,
            contrast: 1.12,
            vignetteIntensity: 0.6,
            vignetteRadius: 0.9,
            vignetteSoftness: 0.7)
        let (scene, camera) = makeTransparencyEmissionScene()
        let size = CGSize(width: 192, height: 144)

        let offRendered = await renderer.renderImage(
            scene: scene, camera: camera, size: size,
            options: RenderImageOptions(supersampleFactor: 1, includesPostProcessing: false))
        let on1Rendered = await renderer.renderImage(
            scene: scene, camera: camera, size: size,
            options: RenderImageOptions(supersampleFactor: 1, includesPostProcessing: true))
        let on2Rendered = await renderer.renderImage(
            scene: scene, camera: camera, size: size,
            options: RenderImageOptions(supersampleFactor: 1, includesPostProcessing: true))
        let off = try XCTUnwrap(offRendered)
        let on1 = try XCTUnwrap(on1Rendered)
        let on2 = try XCTUnwrap(on2Rendered)

        // Post visibly changes the still (bloom/grade/vignette actually applied), not a rounding wobble.
        let meanDiff = meanChannelDifference(on1, off)
        XCTAssertGreaterThan(
            meanDiff, 3.0,
            "PT still post stack must visibly change output vs tone-map-only (mean channel diff \(meanDiff))")
        // Deterministic under the fixed seed: two post-on renders are byte-identical.
        XCTAssertEqual(on1.rgba8Pixels, on2.rgba8Pixels, "PT still post must be deterministic")
    }

    /// Vignette: with only the vignette enabled (bloom + grading off), the post-on still is
    /// darker toward the corners than the tone-map-only still while the center is essentially unchanged —
    /// a directional check that the shared vignette darkens the edges, and only the edges. Uses the
    /// bright-interior fixture so every pixel (including the corners) has real brightness for the
    /// vignette to act on.
    func testPathTracerStillVignetteDarkensEdgesNotCenter() async throws {
        let renderer = try makeBrightInteriorRenderer()
        renderer.bloom = RendererBloomSettings(isEnabled: false)
        renderer.colorGrading = RendererColorGradeSettings(
            vignetteIntensity: 0.85, vignetteRadius: 0.85, vignetteSoftness: 0.7)
        let (scene, camera) = makeBrightInteriorScene()
        let size = CGSize(width: 192, height: 144)

        let offRendered = await renderer.renderImage(
            scene: scene, camera: camera, size: size,
            options: RenderImageOptions(supersampleFactor: 1, includesPostProcessing: false))
        let onRendered = await renderer.renderImage(
            scene: scene, camera: camera, size: size,
            options: RenderImageOptions(supersampleFactor: 1, includesPostProcessing: true))
        let off = try XCTUnwrap(offRendered)
        let on = try XCTUnwrap(onRendered)

        let cornerOff = luminanceAt(off, x: 3, y: 3)
        let cornerOn = luminanceAt(on, x: 3, y: 3)
        let centerOff = luminanceAt(off, x: off.width / 2, y: off.height / 2)
        let centerOn = luminanceAt(on, x: on.width / 2, y: on.height / 2)

        // The bright corner is meaningfully darkened by the vignette.
        XCTAssertGreaterThan(cornerOff, 40, "Fixture corner should be bright enough to test the vignette")
        XCTAssertLessThan(cornerOn, cornerOff - 20, "Vignette must darken the bright corner")
        // The center (vignette factor ~1) is essentially unchanged.
        XCTAssertEqual(
            centerOn, centerOff, accuracy: 3,
            "Vignette must leave the center essentially unchanged")
    }

    // MARK: - Weighted baked-lighting layers

    /// A quad lit by two baked-lighting layers on UV1: a warm layer at weight 1 and a cool layer at
    /// weight 0.5, composed onto a mid-grey base with scene lighting disabled. The look is the warm
    /// tone dominating with a cool wash — the visible proof that layers sum by weight rather than one
    /// winning. Deterministic (procedural quad, generated 1x1 layer textures, time = 0).
    func testGoldenLayeredLightmap() async throws {
        let renderer = try makeRenderer()
        let (scene, camera) = makeLayeredLightmapScene()
        let __ptLayered = await renderer.renderImage(
            scene: scene, camera: camera, size: CGSize(width: 192, height: 144), supersampleFactor: 1)
        let image = try XCTUnwrap(__ptLayered)
        try assertMatchesGolden(image, named: "layered_lightmap_forward")
    }

    /// Grey base + warm layer (1.0, 0.85, 0.6) at weight 1.0 + cool layer (0.4, 0.55, 1.0) at weight
    /// 0.5, both on UV1, lighting disabled so the output is purely the weighted baked composition.
    private func makeLayeredLightmapScene() -> (Scene, Node) {
        func layer(_ r: UInt8, _ g: UInt8, _ b: UInt8) -> TextureReference {
            TextureReference.generated(
                TextureAsset.rgba8Unorm(id: UUID(), revision: 0, width: 1, height: 1, bytes: [r, g, b, 255]),
                colorEncoding: .linear)
        }
        let scene = Scene(environment: SceneEnvironment(
            background: .color(Vector3(0.02, 0.02, 0.03), colorEncoding: .linear)))
        let camera = scene.addCamera(position: Vector3(0, 0, 3), lookAt: .zero, fov: 55)
        let material = TextureMaterial(
            color: Vector3(0.6, 0.6, 0.6),
            colorEncoding: .linear,
            lightmapTexture: layer(255, 217, 153),
            lightmapLayerTextures: [layer(102, 140, 255)],
            lightLayerWeights: [1.0, 0.5],
            lightingEnabled: false)
        scene.addMesh(name: "Wall", mesh: Primitives.cube(size: 1.6), material: material)
        return (scene, camera)
    }

    /// The overlay's baked-base model: a dark-baked wall receiving a runtime point light.
    /// Pins `albedo × (bake + Σ lights)` — under the old `albedo × bake × (1 + Σ)` composition this
    /// frame is nearly black (the bake scaled the light away), so any regression toward multiplication
    /// is unmistakable here.
    func testGoldenOverlayDarkBakePointLight() async throws {
        let renderer = try makeRenderer()
        let (scene, camera) = makeOverlayScene(withAreaLight: false)
        let rendered = await renderer.renderImage(
            scene: scene, camera: camera, size: CGSize(width: 192, height: 144), supersampleFactor: 1)
        let image = try XCTUnwrap(rendered)
        try assertMatchesGolden(image, named: "overlay_dark_bake_point")
    }

    /// A rect area light illuminating an overlay (unlit baked) wall — the fixture case hosts previously
    /// had to collapse to point lights because the overlay skipped area lights entirely.
    func testGoldenOverlayAreaLight() async throws {
        let renderer = try makeRenderer()
        let (scene, camera) = makeOverlayScene(withAreaLight: true)
        let rendered = await renderer.renderImage(
            scene: scene, camera: camera, size: CGSize(width: 192, height: 144), supersampleFactor: 1)
        let image = try XCTUnwrap(rendered)
        try assertMatchesGolden(image, named: "overlay_area_light")
    }

    /// A near-black-baked unlit wall (bake 0.03 — an ambient-dimmed lightmap) with the additive
    /// dynamic-light overlay enabled, lit by one runtime light: a point light offset to the upper right,
    /// or a 1×1 rect area light centered in front (node forward -Z already faces the wall).
    private func makeOverlayScene(withAreaLight: Bool) -> (Scene, Node) {
        func layer(_ r: UInt8, _ g: UInt8, _ b: UInt8) -> TextureReference {
            TextureReference.generated(
                TextureAsset.rgba8Unorm(id: UUID(), revision: 0, width: 1, height: 1, bytes: [r, g, b, 255]),
                colorEncoding: .linear)
        }
        let scene = Scene(environment: SceneEnvironment(
            background: .color(Vector3(0.02, 0.02, 0.03), colorEncoding: .linear),
            ambientLight: .none))
        let camera = scene.addCamera(position: Vector3(0, 0, 3), lookAt: .zero, fov: 55)
        let material = TextureMaterial(
            color: Vector3(0.6, 0.6, 0.6),
            colorEncoding: .linear,
            lightmapTexture: layer(8, 8, 8),
            lightLayerWeights: [1.0],
            lightingEnabled: false)
        material.surface.dynamicLightOverlay = DynamicLightOverlay(isEnabled: true)
        scene.addMesh(name: "Wall", mesh: Primitives.cube(size: 1.6), material: material)
        if withAreaLight {
            scene.addLight(
                type: .area, color: Vector3(1.0, 0.9, 0.75), intensity: 3, range: 8,
                areaWidth: 1, areaHeight: 1, position: Vector3(0, 0, 1.9))
        } else {
            scene.addLight(
                type: .point, color: Vector3(1.0, 0.9, 0.75), intensity: 3, range: 8,
                position: Vector3(0.9, 0.9, 1.6))
        }
        return (scene, camera)
    }

    // MARK: - Ray-traced shadows

    /// A directional light opted into `.rayTraced` with a sun-disk angular radius casts a soft
    /// ray-traced shadow of a sphere onto the floor. Requires hardware ray tracing; skipped otherwise.
    /// The soft penumbra (angular radius + multi-sample cone jitter + spatial denoise) is the intended
    /// look, distinct from the hard-edged shadow-map result — this golden pins that appearance.
    func testGoldenRayTracedSoftShadow() async throws {
        let renderer = try makeRenderer()
        guard renderer.device.supportsRaytracing else {
            throw XCTSkip("Device does not support hardware ray tracing")
        }
        let scene = Scene(environment: SceneEnvironment(
            background: .color(Vector3(0.02, 0.03, 0.05)),
            ambientLight: .color(Vector3(0.06, 0.06, 0.07))
        ))
        let camera = scene.addCamera(position: Vector3(0, 1.8, 4.5), lookAt: Vector3(0, 0.3, 0), fov: 55)
        // Sun disk (~2.4° half-angle here, exaggerated well past the real ~0.27° so the soft penumbra
        // is clearly visible at the golden's 320x240 resolution).
        scene.addLight(
            type: .directional,
            intensity: 1.1,
            castsShadows: true,
            shadowTechnique: .rayTraced,
            angularRadius: 0.04,
            rotation: Vector3(-0.85, 0.5, 0)
        )
        scene.addMesh(
            name: "Caster",
            mesh: Primitives.sphere(radius: 0.5),
            material: BasicMaterial(color: Vector3(0.75, 0.5, 0.4)),
            position: Vector3(0, 0.6, 0)
        )
        scene.addMesh(
            name: "Floor",
            mesh: Primitives.cube(size: 1),
            material: BasicMaterial(color: Vector3(0.4, 0.4, 0.43)),
            position: Vector3(0, -0.05, 0),
            scale: Vector3(10, 0.1, 10)
        )
        let rendered = await renderer.renderImage(
            scene: scene, camera: camera, size: CGSize(width: 320, height: 240), supersampleFactor: 1)
        let image = try XCTUnwrap(rendered)
        try assertMatchesGolden(image, named: "rt_shadow_soft")
    }

    // MARK: - LTC rect area lights

    /// The studio-softbox look: a wide rect area light hovering above-behind a sphere on a glossy
    /// floor, camera low across the floor. The LTC signature this pins: soft wrap lighting around
    /// the sphere's terminator (no hard point-light falloff) and the rect's *stretched* specular
    /// streak along the glossy floor toward the camera — exactly what a point/spot light cannot
    /// produce. Deterministic (analytic light, procedural geometry, no post).
    private func makeAreaLightSoftboxScene() -> (Scene, Node) {
        let scene = Scene(environment: SceneEnvironment(
            background: .color(Vector3(0.015, 0.018, 0.024)),
            ambientLight: .color(Vector3(0.03, 0.03, 0.035))
        ))
        let camera = scene.addCamera(position: Vector3(0, 0.75, 4.4), lookAt: Vector3(0, 0.45, 0), fov: 50)
        // Wide softbox hanging overhead, slightly camera-side of the sphere, facing straight down:
        // the subject gets soft top-front wrap and the glossy floor reflects the rect as a long
        // streak toward the low camera.
        scene.addLight(
            type: .area,
            color: Vector3(1.0, 0.97, 0.92),
            intensity: 7,
            range: 25,
            areaWidth: 3,
            areaHeight: 1,
            position: Vector3(0, 2.5, 0.9),
            rotation: Vector3(-.pi / 2, 0, 0)
        )
        scene.addMesh(
            name: "Subject",
            mesh: Primitives.sphere(radius: 0.55),
            material: BasicMaterial(color: Vector3(0.72, 0.5, 0.42), roughness: 0.5),
            position: Vector3(0, 0.55, 0)
        )
        scene.addMesh(
            name: "Floor",
            mesh: Primitives.cube(size: 1),
            material: BasicMaterial(
                color: Vector3(0.35, 0.36, 0.38),
                specularStrength: 1.0,
                roughness: 0.22,
                metallic: 0.0
            ),
            position: Vector3(0, -0.05, 0),
            scale: Vector3(14, 0.1, 14)
        )
        return (scene, camera)
    }

    func testGoldenAreaLightSoftbox() async throws {
        let renderer = try makeRenderer()
        let (scene, camera) = makeAreaLightSoftboxScene()
        let rendered = await renderer.renderImage(
            scene: scene, camera: camera, size: CGSize(width: 320, height: 240), supersampleFactor: 1)
        let image = try XCTUnwrap(rendered)
        try assertMatchesGolden(image, named: "area_light_softbox")
    }

    /// The same softbox on the shadow-map fallback: the rect-center projection uses PCSS, so the
    /// floor shadow has a soft penumbra while still sharing the spot-shadow budget.
    func testGoldenAreaLightSoftboxShadowMapPCSS() async throws {
        let renderer = try makeRenderer()
        let (scene, camera) = makeAreaLightSoftboxScene()
        if let lightNode = scene.root.children.first(where: { $0.getComponent(LightComponent.self) != nil }),
           let light = lightNode.getComponent(LightComponent.self) {
            light.castsShadows = true
            light.shadowTechnique = .shadowMap
        }
        let rendered = await renderer.renderImage(
            scene: scene, camera: camera, size: CGSize(width: 320, height: 240), supersampleFactor: 1)
        let image = try XCTUnwrap(rendered)
        try assertMatchesGolden(image, named: "area_light_softbox_map_shadow")
    }

    /// The same softbox with `.rayTraced` shadows: the sphere's shadow on the floor is soft with a
    /// penumbra shaped by the rect (wide along the rect's width) — rect-sampled shadow rays pairing
    /// with the LTC shading. Requires hardware ray tracing; skipped otherwise.
    func testGoldenAreaLightSoftboxRayTracedShadow() async throws {
        let renderer = try makeRenderer()
        guard renderer.device.supportsRaytracing else {
            throw XCTSkip("Device does not support hardware ray tracing")
        }
        let (scene, camera) = makeAreaLightSoftboxScene()
        if let lightNode = scene.root.children.first(where: { $0.getComponent(LightComponent.self) != nil }),
           let light = lightNode.getComponent(LightComponent.self) {
            light.castsShadows = true
            light.shadowTechnique = .rayTraced
        }
        let rendered = await renderer.renderImage(
            scene: scene, camera: camera, size: CGSize(width: 320, height: 240), supersampleFactor: 1)
        let image = try XCTUnwrap(rendered)
        try assertMatchesGolden(image, named: "area_light_softbox_rt_shadow")
    }

    // MARK: - Ambient-occlusion techniques (SSAO vs GTAO comparison pair)

    /// Corner-room fixture (floor, back wall, sphere at the corner) with world-radius AO — the
    /// comparison pair for the item-25 AO upgrade. `ao_ssao_world` pins the historical estimator
    /// (the `.ssao` default this release); `ao_gtao_world` pins the opt-in GTAO look: no grazing
    /// self-occlusion on the floor/wall, cosine-weighted corner/contact darkening.
    private func makeAmbientOcclusionScene() -> (Scene, Node) {
        let scene = Scene(environment: SceneEnvironment(
            background: .color(Vector3(0.02, 0.03, 0.05)),
            ambientLight: .color(Vector3(0.35, 0.35, 0.38))
        ))
        let camera = scene.addCamera(position: Vector3(0.6, 1.2, 3.2), lookAt: Vector3(0, 0.4, 0), fov: 55)
        scene.addLight(type: .directional, intensity: 0.5, rotation: Vector3(-0.8, 0.4, 0))
        let grey = BasicMaterial(color: Vector3(0.62, 0.62, 0.64))
        scene.addMesh(
            name: "Floor", mesh: Primitives.cube(size: 1), material: grey,
            position: Vector3(0, -0.05, 0), scale: Vector3(8, 0.1, 8))
        scene.addMesh(
            name: "Wall", mesh: Primitives.cube(size: 1), material: grey,
            position: Vector3(0, 1.5, -1.5), scale: Vector3(8, 3, 0.1))
        scene.addMesh(
            name: "Sphere",
            mesh: Primitives.sphere(radius: 0.45),
            material: BasicMaterial(color: Vector3(0.7, 0.55, 0.45)),
            position: Vector3(-0.2, 0.45, -0.7))
        return (scene, camera)
    }

    private func renderAmbientOcclusionGolden(technique: RendererAmbientOcclusionTechnique) async throws -> RenderedImage {
        let renderer = try makeRenderer()
        renderer.ambientOcclusion = RendererAmbientOcclusionSettings(
            isEnabled: true,
            intensity: 1,
            radiusMode: .world,
            worldRadius: 0.5,
            technique: technique
        )
        let (scene, camera) = makeAmbientOcclusionScene()
        let rendered = await renderer.renderImage(
            scene: scene, camera: camera, size: CGSize(width: 320, height: 240),
            options: RenderImageOptions(supersampleFactor: 1, includesPostProcessing: true))
        return try XCTUnwrap(rendered)
    }

    func testGoldenAmbientOcclusionSSAO() async throws {
        let image = try await renderAmbientOcclusionGolden(technique: .ssao)
        try assertMatchesGolden(image, named: "ao_ssao_world")
    }

    func testGoldenAmbientOcclusionGTAO() async throws {
        let image = try await renderAmbientOcclusionGolden(technique: .gtao)
        try assertMatchesGolden(image, named: "ao_gtao_world")
    }

    // MARK: - Section-cut clip plane

    /// The section-cut fixture rendered with no clip must be byte-identical to today's raster output —
    /// the `clipPlane == nil` default parity guard, using the same golden infra as the other cases.
    func testGoldenClipPlaneFixtureNoCut() async throws {
        let renderer = try makeRenderer()
        let (scene, camera) = makeClipPlaneFixtureScene()
        XCTAssertNil(scene.clipPlane)
        let __pt13 = await renderer.renderImage(
            scene: scene, camera: camera, size: CGSize(width: 320, height: 240), supersampleFactor: 1)
        let image = try XCTUnwrap(__pt13)
        try assertMatchesGolden(image, named: "clip_plane_fixture_no_cut")
    }

    /// The fixture cut by a horizontal plane: the closed box shows a filled cap face, the open-topped
    /// box shows its interior (walls capped, floor visible), and the opted-out ground stays whole.
    func testGoldenClipPlaneFixtureCut() async throws {
        let renderer = try makeRenderer()
        let (scene, camera) = makeClipPlaneFixtureScene()
        scene.clipPlane = ClipPlane(point: Vector3(0, 0.1, 0), normal: Vector3(0, -1, 0))
        scene.clipCapMaterial = ClipCapMaterial(color: Vector3(0.85, 0.4, 0.35))
        let __pt14 = await renderer.renderImage(
            scene: scene, camera: camera, size: CGSize(width: 320, height: 240), supersampleFactor: 1)
        let image = try XCTUnwrap(__pt14)
        try assertMatchesGolden(image, named: "clip_plane_fixture_cut")
    }

    /// A cut scene whose only mesh opts out renders identically to the same scene with no clip plane:
    /// the opt-out truly bypasses the cut (asserted pixel-for-pixel, not via a golden file).
    func testClipPlaneOptOutRendersWholeMesh() async throws {
        let renderer = try makeRenderer()

        func makeScene() -> (Scene, Node) {
            let scene = Scene(environment: SceneEnvironment(
                background: .color(Vector3(0.02, 0.03, 0.05)),
                ambientLight: .color(Vector3(0.08, 0.08, 0.09))))
            let camera = scene.addCamera(position: Vector3(0, 1.4, 4), lookAt: Vector3(0, 0.3, 0), fov: 55)
            scene.addLight(type: .directional, intensity: 1, rotation: Vector3(-0.8, 0.5, 0))
            scene.addMesh(name: "OptOut", mesh: Primitives.cube(size: 1),
                          material: BasicMaterial(color: Vector3(0.7, 0.5, 0.4)),
                          position: Vector3(0, 0.3, 0), ignoresClipPlane: true)
            return (scene, camera)
        }

        let (whole, wholeCamera) = makeScene()
        let __pt15 = await renderer.renderImage(
            scene: whole, camera: wholeCamera, size: CGSize(width: 200, height: 160), supersampleFactor: 1)
        let wholeImage = try XCTUnwrap(__pt15)

        let (cut, cutCamera) = makeScene()
        cut.clipPlane = ClipPlane(point: Vector3(0, 0.3, 0), normal: Vector3(0, -1, 0))
        let __pt16 = await renderer.renderImage(
            scene: cut, camera: cutCamera, size: CGSize(width: 200, height: 160), supersampleFactor: 1)
        let cutImage = try XCTUnwrap(__pt16)

        assertPixelIdentical(cutImage, wholeImage, context: "opt-out mesh under an active cut")
    }

    /// The cut visibly removes geometry: rendering the closed-box fixture with a cut must differ from
    /// rendering it whole (guards against the plane silently doing nothing).
    func testClipPlaneChangesOutput() async throws {
        let renderer = try makeRenderer()
        let (whole, wholeCamera) = makeClipPlaneFixtureScene()
        let __pt17 = await renderer.renderImage(
            scene: whole, camera: wholeCamera, size: CGSize(width: 200, height: 160), supersampleFactor: 1)
        let wholeImage = try XCTUnwrap(__pt17)

        let (cut, cutCamera) = makeClipPlaneFixtureScene()
        cut.clipPlane = ClipPlane(point: Vector3(0, 0.1, 0), normal: Vector3(0, -1, 0))
        let __pt18 = await renderer.renderImage(
            scene: cut, camera: cutCamera, size: CGSize(width: 200, height: 160), supersampleFactor: 1)
        let cutImage = try XCTUnwrap(__pt18)

        XCTAssertFalse(
            pixelsEqual(cutImage, wholeImage),
            "Cutting the fixture produced an identical image — the clip plane had no effect.")
    }

    /// A bound limits the cut: a bound that keeps the whole fixture renders it whole, one that keeps
    /// none of it renders the plane's cut alone, and one through its middle renders neither.
    func testClipBoundLimitsTheCut() async throws {
        let renderer = try makeRenderer()
        let cut = ClipPlane(point: Vector3(0, 0.1, 0), normal: Vector3(0, -1, 0))
        func render(_ clipPlane: ClipPlane?) async throws -> RenderedImage {
            let (scene, camera) = makeClipPlaneFixtureScene()
            scene.clipPlane = clipPlane
            let image = await renderer.renderImage(
                scene: scene, camera: camera, size: CGSize(width: 200, height: 160), supersampleFactor: 1)
            return try XCTUnwrap(image)
        }
        func bounded(atX x: Float) -> ClipPlane {
            var plane = cut
            plane.bound = ClipPlane.Bound(point: Vector3(x, 0, 0), normal: Vector3(-1, 0, 0))
            return plane
        }

        let whole = try await render(nil)
        let plain = try await render(cut)
        // Keeping x < 10 keeps the whole fixture; keeping x < -10 keeps none of it.
        assertPixelIdentical(try await render(bounded(atX: 10)), whole, context: "bound keeping everything")
        assertPixelIdentical(try await render(bounded(atX: -10)), plain, context: "bound keeping nothing")

        let half = try await render(bounded(atX: 0))
        XCTAssertFalse(pixelsEqual(half, whole), "A bound through the fixture left it whole.")
        XCTAssertFalse(pixelsEqual(half, plain), "A bound through the fixture changed nothing.")
    }

    /// Shadows respect the cut: a tall shadow-casting box over an opted-out ground, sliced low. The
    /// removed upper portion must cast no shadow, so the ground shadow shrinks to the kept base.
    func testGoldenClipPlaneShadowRespectsCut() async throws {
        let renderer = try makeRenderer()
        let (scene, camera) = makeClipPlaneShadowScene()
        scene.clipPlane = ClipPlane(point: Vector3(0, 0.0, 0), normal: Vector3(0, -1, 0))
        let __pt19 = await renderer.renderImage(
            scene: scene, camera: camera, size: CGSize(width: 320, height: 240), supersampleFactor: 1)
        let image = try XCTUnwrap(__pt19)
        try assertMatchesGolden(image, named: "clip_plane_shadow_cut")
    }

    /// Cutting the caster must change its cast shadow (guards the shadow-pass clip path from silently
    /// casting the removed portion).
    func testClipPlaneShadowChangesWhenCut() async throws {
        let renderer = try makeRenderer()

        let (whole, wholeCamera) = makeClipPlaneShadowScene()
        let __pt20 = await renderer.renderImage(
            scene: whole, camera: wholeCamera, size: CGSize(width: 200, height: 160), supersampleFactor: 1)
        let wholeImage = try XCTUnwrap(__pt20)

        let (cut, cutCamera) = makeClipPlaneShadowScene()
        cut.clipPlane = ClipPlane(point: Vector3(0, 0.0, 0), normal: Vector3(0, -1, 0))
        let __pt21 = await renderer.renderImage(
            scene: cut, camera: cutCamera, size: CGSize(width: 200, height: 160), supersampleFactor: 1)
        let cutImage = try XCTUnwrap(__pt21)

        XCTAssertFalse(
            pixelsEqual(cutImage, wholeImage),
            "Cutting the shadow caster produced an identical image — the shadow pass ignored the clip.")
    }

    /// A tall shadow caster on an opted-out ground under a directional light, angled so the caster's
    /// shadow falls across the ground where the camera can see it.
    private func makeClipPlaneShadowScene() -> (Scene, Node) {
        let scene = Scene(environment: SceneEnvironment(
            background: .color(Vector3(0.02, 0.03, 0.05)),
            ambientLight: .color(Vector3(0.06, 0.06, 0.07))))
        let camera = scene.addCamera(position: Vector3(2.4, 2.2, 3.6), lookAt: Vector3(0, 0.2, 0), fov: 55)
        scene.addLight(type: .directional, intensity: 1.1, castsShadows: true, rotation: Vector3(-0.8, 0.7, 0))
        scene.addMesh(
            name: "Ground",
            mesh: Primitives.cube(size: 1),
            material: BasicMaterial(color: Vector3(0.34, 0.35, 0.38)),
            position: Vector3(0, -0.55, 0),
            scale: Vector3(8, 0.1, 8),
            castsShadows: false,
            ignoresClipPlane: true)
        scene.addMesh(
            name: "Tower",
            mesh: Primitives.cube(size: 1),
            material: BasicMaterial(color: Vector3(0.7, 0.5, 0.4)),
            position: Vector3(0, 0.0, 0),
            scale: Vector3(0.6, 2.0, 0.6))
        return (scene, camera)
    }

    /// A closed box + an open-topped box + an opted-out ground, viewed from above so a horizontal cut
    /// exposes the interiors. Deterministic (procedural only, time = 0).
    private func makeClipPlaneFixtureScene() -> (Scene, Node) {
        let scene = Scene(environment: SceneEnvironment(
            background: .color(Vector3(0.02, 0.03, 0.05)),
            ambientLight: .color(Vector3(0.09, 0.09, 0.10))))
        let camera = scene.addCamera(position: Vector3(1.8, 2.6, 3.4), lookAt: Vector3(0, 0.1, 0), fov: 55)
        scene.addLight(type: .directional, intensity: 1, rotation: Vector3(-1.0, 0.5, 0))

        // Opted-out ground: never sliced (presentation floor / podium).
        scene.addMesh(
            name: "Ground",
            mesh: Primitives.cube(size: 1),
            material: BasicMaterial(color: Vector3(0.32, 0.33, 0.36)),
            position: Vector3(0, -0.55, 0),
            scale: Vector3(6, 0.1, 6),
            castsShadows: false,
            ignoresClipPlane: true)

        // Closed box (watertight cube): the cut exposes a filled cap face.
        scene.addMesh(
            name: "ClosedBox",
            mesh: Primitives.cube(size: 1),
            material: BasicMaterial(color: Vector3(0.7, 0.5, 0.4)),
            position: Vector3(-0.9, 0.0, 0))

        // Open-topped box built from 4 walls + a floor (no roof), so the cut shows its interior; the
        // sliced walls cap while the open interior stays open.
        let openBox = Node(name: "OpenBox")
        openBox.position = Vector3(0.9, 0.0, 0)
        scene.root.addChild(openBox)
        let wallMaterial = BasicMaterial(color: Vector3(0.45, 0.55, 0.7))
        let wallThickness: Float = 0.08
        let inner: Float = 0.5
        // Floor.
        scene.addMesh(name: "OpenBoxFloor", mesh: Primitives.cube(size: 1), material: wallMaterial,
                      position: Vector3(0, -inner + wallThickness / 2, 0),
                      scale: Vector3(2 * inner, wallThickness, 2 * inner), parent: openBox)
        // Four walls (thin slabs), leaving the top open.
        scene.addMesh(name: "OpenBoxWallN", mesh: Primitives.cube(size: 1), material: wallMaterial,
                      position: Vector3(0, 0, -inner + wallThickness / 2),
                      scale: Vector3(2 * inner, 2 * inner, wallThickness), parent: openBox)
        scene.addMesh(name: "OpenBoxWallS", mesh: Primitives.cube(size: 1), material: wallMaterial,
                      position: Vector3(0, 0, inner - wallThickness / 2),
                      scale: Vector3(2 * inner, 2 * inner, wallThickness), parent: openBox)
        scene.addMesh(name: "OpenBoxWallE", mesh: Primitives.cube(size: 1), material: wallMaterial,
                      position: Vector3(inner - wallThickness / 2, 0, 0),
                      scale: Vector3(wallThickness, 2 * inner, 2 * inner), parent: openBox)
        scene.addMesh(name: "OpenBoxWallW", mesh: Primitives.cube(size: 1), material: wallMaterial,
                      position: Vector3(-inner + wallThickness / 2, 0, 0),
                      scale: Vector3(wallThickness, 2 * inner, 2 * inner), parent: openBox)
        return (scene, camera)
    }

    private func makePathTracerRenderer() throws -> MetalRenderer {
        let renderer = try makeRenderer()
        renderer.renderMode = .pathTracer
        renderer.pathTracerBackend = .compute
        renderer.pathTracerSettings = RendererPathTracerSettings(
            maxBounces: 4,
            denoiseStrength: 0,
            upscalerMode: .native,
            samplingBudget: .fixedSamples(48),
            lightSampling: .nee,
            // These integrator goldens exercise sampling/transport math, not the display curve. Pin the
            // display transform to `.none` so they keep testing the raw HDR resolve and stay byte-identical
            // to their pinned references after the engine's default PT transform changed to filmic (0.7).
            pathTracerDisplayTransform: RendererToneMappingMode.none
        )
        return renderer
    }

    // MARK: - Fixture scenes (deterministic: procedural content only, no file assets, time = 0)

    private func makeRenderer() throws -> MetalRenderer {
        guard MTLCreateSystemDefaultDevice() != nil else {
            throw XCTSkip("Metal device unavailable")
        }
        return try MetalRenderer()
    }

    private func makeKitchenSinkScene() -> (Scene, Node) {
        let scene = Scene(environment: SceneEnvironment(
            background: .color(Vector3(0.02, 0.03, 0.05)),
            ambientLight: .color(Vector3(0.05, 0.05, 0.06))
        ))
        let camera = scene.addCamera(position: Vector3(0, 1.6, 5.5), lookAt: Vector3(0, 0.4, 0), fov: 55)
        scene.addLight(type: .directional, intensity: 1, rotation: Vector3(-0.9, 0.6, 0))
        scene.addLight(type: .point, color: Vector3(1, 0.85, 0.7), intensity: 0.8, range: 12, position: Vector3(2.5, 2, 2))

        // PBR ladder: roughness left->right, dielectric front / metal back.
        for column in 0..<4 {
            for row in 0..<2 {
                let material = BasicMaterial(color: Vector3(0.7, 0.45, 0.35))
                material.roughness = 0.1 + 0.25 * Float(column)
                material.metallic = row == 1 ? 1.0 : 0.0
                scene.addMesh(
                    name: "Sphere\(column)_\(row)",
                    mesh: Primitives.sphere(radius: 0.42),
                    material: material,
                    position: Vector3(Float(column) * 1.1 - 1.65, 0.42, Float(row) * -1.4)
                )
            }
        }
        scene.addMesh(
            name: "Floor",
            mesh: Primitives.cube(size: 1),
            material: BasicMaterial(color: Vector3(0.35, 0.35, 0.38)),
            position: Vector3(0, -0.05, 0),
            scale: Vector3(12, 0.1, 12),
            castsShadows: false
        )
        return (scene, camera)
    }

    private func makeTransparencyEmissionScene() -> (Scene, Node) {
        let scene = Scene(environment: SceneEnvironment(
            background: .color(Vector3(0.01, 0.01, 0.02)),
            ambientLight: .color(Vector3(0.04, 0.04, 0.05))
        ))
        let camera = scene.addCamera(position: Vector3(0, 1.2, 4.6), lookAt: Vector3(0, 0.5, 0), fov: 55)
        scene.addLight(type: .directional, intensity: 0.9, rotation: Vector3(-0.8, 0.5, 0))

        let glass = BasicMaterial(color: Vector3(0.9, 0.95, 1.0))
        glass.surface.transmission = 0.85
        glass.surface.ior = 1.45
        glass.roughness = 0.05
        scene.addMesh(
            name: "Glass",
            mesh: Primitives.sphere(radius: 0.5),
            material: glass,
            position: Vector3(-0.8, 0.5, 0.6)
        )

        let emissive = BasicMaterial(
            color: Vector3(0.05, 0.05, 0.05),
            emissionColor: Vector3(1.0, 0.55, 0.2),
            emissionStrength: 4
        )
        scene.addMesh(
            name: "Emissive",
            mesh: Primitives.cube(size: 0.7),
            material: emissive,
            position: Vector3(0.9, 0.35, -0.4),
            rotation: Vector3(0, 0.6, 0)
        )

        scene.addMesh(
            name: "Backdrop",
            mesh: Primitives.cube(size: 1),
            material: BasicMaterial(color: Vector3(0.4, 0.42, 0.45)),
            position: Vector3(0, 0.75, -1.8),
            scale: Vector3(6, 1.5, 0.2)
        )
        scene.addMesh(
            name: "Floor",
            mesh: Primitives.cube(size: 1),
            material: BasicMaterial(color: Vector3(0.3, 0.3, 0.33)),
            position: Vector3(0, -0.05, 0),
            scale: Vector3(10, 0.1, 10),
            castsShadows: false
        )
        return (scene, camera)
    }

    /// A depth-of-field fixture: three matte spheres at increasing distance against a dark background — a
    /// foreground sphere to the camera's left, a focus-plane sphere on the optical axis, and a background
    /// sphere to the right. `aperture` (world-unit lens radius; `0` = pinhole) and the focus distance are set
    /// on the camera so the centre sphere is sharp and the others blur. No floor, so each sphere's silhouette
    /// sits cleanly against the background for the blur measurement. Procedural + `time = 0` → deterministic.
    private func makeDepthOfFieldScene(aperture: Float) -> (Scene, Node) {
        let focusDistance: Float = 8
        let scene = Scene(environment: SceneEnvironment(
            background: .color(Vector3(0.02, 0.02, 0.03), colorEncoding: .linear),
            ambientLight: .color(Vector3(0.03, 0.03, 0.04))
        ))
        let cameraNode = scene.addCamera(position: Vector3(0, 0, focusDistance), lookAt: .zero, fov: 40)
        if let camera = cameraNode.getComponent(CameraComponent.self) {
            camera.aperture = aperture
            camera.focusDistance = focusDistance
        }
        scene.addLight(type: .directional, intensity: 2.2, rotation: Vector3(-0.6, 0.5, 0))

        // Foreground (screen-left, well in front of the focus plane).
        scene.addMesh(
            name: "Foreground",
            mesh: Primitives.sphere(radius: 0.55),
            material: BasicMaterial(color: Vector3(0.95, 0.5, 0.3)),
            position: Vector3(-1.3, 0, 3.8)
        )
        // Focus plane (optical axis, exactly at the focus distance).
        scene.addMesh(
            name: "Focus",
            mesh: Primitives.sphere(radius: 0.7),
            material: BasicMaterial(color: Vector3(0.4, 0.85, 0.5)),
            position: Vector3(0, 0, 0)
        )
        // Background (screen-right, well behind the focus plane).
        scene.addMesh(
            name: "Background",
            mesh: Primitives.sphere(radius: 1.0),
            material: BasicMaterial(color: Vector3(0.4, 0.5, 1.0)),
            position: Vector3(1.5, 0, -4)
        )
        return (scene, cameraNode)
    }

    /// Mean per-channel (RGB) absolute difference (0-255 scale) between two equally-sized images over a
    /// normalized screen rectangle. Used to compare on-focus vs off-focus screen bands.
    private func meanChannelDifference(
        _ a: RenderedImage,
        _ b: RenderedImage,
        xRange: ClosedRange<Double>,
        yRange: ClosedRange<Double>
    ) -> Double {
        precondition(a.width == b.width && a.height == b.height, "images must match in size")
        let x0 = max(0, Int(xRange.lowerBound * Double(a.width)))
        let x1 = min(a.width, Int(xRange.upperBound * Double(a.width)))
        let y0 = max(0, Int(yRange.lowerBound * Double(a.height)))
        let y1 = min(a.height, Int(yRange.upperBound * Double(a.height)))
        var total = 0.0
        var samples = 0
        for y in y0..<y1 {
            for x in x0..<x1 {
                let base = (y * a.width + x) * 4
                for channel in 0..<3 {
                    total += Double(abs(Int(a.rgba8Pixels[base + channel]) - Int(b.rgba8Pixels[base + channel])))
                }
                samples += 3
            }
        }
        return samples == 0 ? 0 : total / Double(samples)
    }

    /// An enclosed, brightly-lit interior: near-white diffuse walls/floor/ceiling forming a box open on
    /// the camera side, lit by a strong directional light angled in through the opening. The direct sun on
    /// the white surfaces drives interior radiance well past 1.0 — the regime
    /// where `.none` clamps a large region of wall to pure white and the walls "vanish" into the bright
    /// background. Procedural + `time = 0`, so deterministic.
    private func makeBrightInteriorScene() -> (Scene, Node) {
        let scene = Scene(environment: SceneEnvironment(
            // A warm-white background, like a studio backdrop, so clipped walls become
            // indistinguishable from it under `.none`.
            background: .color(Vector3(0.85, 0.83, 0.8)),
            ambientLight: .color(Vector3(0.2, 0.2, 0.22))
        ))
        let camera = scene.addCamera(position: Vector3(0, 1.4, 4.2), lookAt: Vector3(0, 1.2, 0), fov: 60)
        // Strong sun angled down and in through the open camera-facing side.
        scene.addLight(type: .directional, intensity: 4.5, rotation: Vector3(-0.9, 0.35, 0))

        let wall = BasicMaterial(color: Vector3(0.9, 0.89, 0.87))
        wall.roughness = 0.9
        // Back wall.
        scene.addMesh(
            name: "BackWall", mesh: Primitives.cube(size: 1), material: wall,
            position: Vector3(0, 1.5, -1.6), scale: Vector3(6, 3, 0.2))
        // Left wall.
        scene.addMesh(
            name: "LeftWall", mesh: Primitives.cube(size: 1), material: wall,
            position: Vector3(-3, 1.5, 0), scale: Vector3(0.2, 3, 3.4))
        // Right wall.
        scene.addMesh(
            name: "RightWall", mesh: Primitives.cube(size: 1), material: wall,
            position: Vector3(3, 1.5, 0), scale: Vector3(0.2, 3, 3.4))
        // Ceiling.
        scene.addMesh(
            name: "Ceiling", mesh: Primitives.cube(size: 1), material: wall,
            position: Vector3(0, 3, 0), scale: Vector3(6, 0.2, 3.4))
        // Floor.
        scene.addMesh(
            name: "Floor", mesh: Primitives.cube(size: 1),
            material: BasicMaterial(color: Vector3(0.6, 0.58, 0.55)),
            position: Vector3(0, 0, 0), scale: Vector3(6, 0.2, 3.4), castsShadows: false)
        return (scene, camera)
    }

    /// Renderer configured for the bright-interior fixture, honoring the *engine default* PT display
    /// transform (no host override). Deep-enough convergence for a stable golden.
    private func makeBrightInteriorRenderer() throws -> MetalRenderer {
        let renderer = try makeRenderer()
        renderer.renderMode = .pathTracer
        renderer.pathTracerBackend = .compute
        renderer.pathTracerSettings = RendererPathTracerSettings(
            maxBounces: 4,
            denoiseStrength: 0,
            upscalerMode: .native,
            samplingBudget: .fixedSamples(48),
            lightSampling: .nee
            // pathTracerDisplayTransform left nil: exercise the engine default (filmic).
        )
        return renderer
    }

    /// Counts pixels whose R, G, and B are all fully saturated (`>= 254`), i.e. clipped to white.
    private func clippedToWhiteFraction(_ image: RenderedImage) -> Double {
        let pixelCount = image.width * image.height
        guard pixelCount > 0 else { return 0 }
        var clipped = 0
        for pixel in 0..<pixelCount {
            let base = pixel * 4
            if image.rgba8Pixels[base] >= 254,
               image.rgba8Pixels[base + 1] >= 254,
               image.rgba8Pixels[base + 2] >= 254 {
                clipped += 1
            }
        }
        return Double(clipped) / Double(pixelCount)
    }

    // MARK: - Exact pixel comparison (clip opt-out / effect assertions)

    /// Whether two same-size images are exactly equal in every RGBA byte.
    private func pixelsEqual(_ a: RenderedImage, _ b: RenderedImage) -> Bool {
        a.width == b.width && a.height == b.height && a.rgba8Pixels == b.rgba8Pixels
    }

    private func assertPixelIdentical(
        _ actual: RenderedImage,
        _ expected: RenderedImage,
        context: String,
        file: StaticString = #filePath,
        line: UInt = #line
    ) {
        XCTAssertEqual(actual.width, expected.width, "\(context): width", file: file, line: line)
        XCTAssertEqual(actual.height, expected.height, "\(context): height", file: file, line: line)
        var differingBytes = 0
        for index in 0..<min(actual.rgba8Pixels.count, expected.rgba8Pixels.count)
        where actual.rgba8Pixels[index] != expected.rgba8Pixels[index] {
            differingBytes += 1
        }
        XCTAssertEqual(differingBytes, 0, "\(context): \(differingBytes) bytes differ", file: file, line: line)
    }

    // MARK: - Golden comparison

    /// Mean per-channel absolute difference budget (0-255 scale).
    private static let meanErrorBudget = 1.5
    /// A pixel is "bad" when any RGB channel differs by more than this.
    private static let badPixelChannelThreshold = 12
    /// Fraction of bad pixels tolerated (sub-pixel edge/rasterization wiggle).
    private static let badPixelFractionBudget = 0.005

    private func goldenDirectoryURL() -> URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()          // Core
            .deletingLastPathComponent()          // AtomicBaseTests
            .appendingPathComponent("Resources/GoldenImages", isDirectory: true)
    }

    /// Mean absolute per-channel (RGB) difference between two same-size images, in 0...255 levels.
    private func meanChannelDifference(_ a: RenderedImage, _ b: RenderedImage) -> Double {
        precondition(a.width == b.width && a.height == b.height, "size mismatch")
        var total = 0.0
        let count = a.width * a.height
        for pixel in 0..<count {
            let base = pixel * 4
            for channel in 0..<3 {
                total += Double(abs(Int(a.rgba8Pixels[base + channel]) - Int(b.rgba8Pixels[base + channel])))
            }
        }
        return total / Double(count * 3)
    }

    /// Rec. 709 luminance (0...255) of one pixel.
    private func luminanceAt(_ image: RenderedImage, x: Int, y: Int) -> Double {
        let base = (y * image.width + x) * 4
        let r = Double(image.rgba8Pixels[base])
        let g = Double(image.rgba8Pixels[base + 1])
        let b = Double(image.rgba8Pixels[base + 2])
        return 0.2126 * r + 0.7152 * g + 0.0722 * b
    }

    private func assertMatchesGolden(
        _ image: RenderedImage,
        named name: String,
        file: StaticString = #filePath,
        line: UInt = #line
    ) throws {
        let referenceURL = goldenDirectoryURL().appendingPathComponent("\(name).png")

        if ProcessInfo.processInfo.environment["ATOMIC_RECORD_GOLDEN_IMAGES"] == "1" {
            try FileManager.default.createDirectory(
                at: goldenDirectoryURL(), withIntermediateDirectories: true)
            try pngData(from: image).write(to: referenceURL, options: .atomic)
            throw XCTSkip("Recorded golden image: \(referenceURL.path)")
        }

        guard FileManager.default.fileExists(atPath: referenceURL.path) else {
            XCTFail(
                "Missing golden image \(name).png. Record it with "
                    + "ATOMIC_RECORD_GOLDEN_IMAGES=1 swift test --filter GoldenImageRegressionTests, "
                    + "review, and commit.",
                file: file, line: line)
            return
        }

        let reference = try decodePNG(at: referenceURL)
        guard reference.width == image.width, reference.height == image.height else {
            XCTFail(
                "Golden \(name) size \(reference.width)x\(reference.height) != rendered \(image.width)x\(image.height); re-record.",
                file: file, line: line)
            return
        }

        var totalError = 0.0
        var badPixels = 0
        let pixelCount = image.width * image.height
        var diffPixels = [UInt8](repeating: 255, count: pixelCount * 4)
        for pixel in 0..<pixelCount {
            let base = pixel * 4
            var worst = 0
            for channel in 0..<3 {
                let diff = abs(Int(image.rgba8Pixels[base + channel]) - Int(reference.rgba8Pixels[base + channel]))
                totalError += Double(diff)
                worst = max(worst, diff)
            }
            if worst > Self.badPixelChannelThreshold {
                badPixels += 1
            }
            // Heat map: amplified worst-channel difference in red.
            let heat = UInt8(min(worst * 8, 255))
            diffPixels[base] = heat
            diffPixels[base + 1] = 0
            diffPixels[base + 2] = 0
        }
        let meanError = totalError / Double(pixelCount * 3)
        let badFraction = Double(badPixels) / Double(pixelCount)

        if meanError > Self.meanErrorBudget || badFraction > Self.badPixelFractionBudget {
            let dumpDirectory = FileManager.default.temporaryDirectory
                .appendingPathComponent("atomic-golden-failures", isDirectory: true)
            try? FileManager.default.createDirectory(at: dumpDirectory, withIntermediateDirectories: true)
            let actualURL = dumpDirectory.appendingPathComponent("\(name).actual.png")
            let diffURL = dumpDirectory.appendingPathComponent("\(name).diff.png")
            try? pngData(from: image).write(to: actualURL, options: .atomic)
            try? pngData(from: RenderedImage(width: image.width, height: image.height, rgba8Pixels: diffPixels))
                .write(to: diffURL, options: .atomic)
            XCTFail(
                "Golden \(name) mismatch: mean error \(String(format: "%.3f", meanError)) "
                    + "(budget \(Self.meanErrorBudget)), bad pixels \(String(format: "%.3f", badFraction * 100))% "
                    + "(budget \(Self.badPixelFractionBudget * 100)%). Actual: \(actualURL.path) Diff: \(diffURL.path). "
                    + "If the change is intentional, re-record with ATOMIC_RECORD_GOLDEN_IMAGES=1 and commit.",
                file: file, line: line)
        }
    }

    // MARK: - PNG I/O

    private func pngData(from image: RenderedImage) throws -> Data {
        var pixels = image.rgba8Pixels
        let data = CFDataCreate(nil, &pixels, pixels.count)!
        let provider = CGDataProvider(data: data)!
        let cgImage = CGImage(
            width: image.width,
            height: image.height,
            bitsPerComponent: 8,
            bitsPerPixel: 32,
            bytesPerRow: image.width * 4,
            space: CGColorSpaceCreateDeviceRGB(),
            bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.premultipliedLast.rawValue),
            provider: provider,
            decode: nil,
            shouldInterpolate: false,
            intent: .defaultIntent
        )!
        let output = NSMutableData()
        let destination = CGImageDestinationCreateWithData(output, UTType.png.identifier as CFString, 1, nil)!
        CGImageDestinationAddImage(destination, cgImage, nil)
        guard CGImageDestinationFinalize(destination) else {
            throw NSError(domain: "GoldenImageRegressionTests", code: 1, userInfo: [
                NSLocalizedDescriptionKey: "PNG encode failed"
            ])
        }
        return output as Data
    }

    private func decodePNG(at url: URL) throws -> RenderedImage {
        guard let source = CGImageSourceCreateWithURL(url as CFURL, nil),
              let cgImage = CGImageSourceCreateImageAtIndex(source, 0, nil) else {
            throw NSError(domain: "GoldenImageRegressionTests", code: 2, userInfo: [
                NSLocalizedDescriptionKey: "PNG decode failed for \(url.path)"
            ])
        }
        let width = cgImage.width
        let height = cgImage.height
        var pixels = [UInt8](repeating: 0, count: width * height * 4)
        let context = CGContext(
            data: &pixels,
            width: width,
            height: height,
            bitsPerComponent: 8,
            bytesPerRow: width * 4,
            space: CGColorSpaceCreateDeviceRGB(),
            bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
        )!
        context.draw(cgImage, in: CGRect(x: 0, y: 0, width: width, height: height))
        return RenderedImage(width: width, height: height, rgba8Pixels: pixels)
    }
}

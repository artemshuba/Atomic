import AppKit
import MetalKit
import XCTest
@testable import AtomicBase

/// Coverage for the two opt-in view-transform knobs that decoupled HDR ordering from temporal AA:
/// ``Renderer/hdrOrdering`` and ``Renderer/outputDithering``, plus the white-normalised ACES
/// tone-mapping mode they were added alongside.
///
/// The contract these tests defend is *default byte-identity*: both knobs default to the historical
/// behaviour, so every pre-existing golden and smoke frame must be unaffected. The golden-image suites
/// prove that globally; here the focus is that each knob does what it claims when opted into, and that
/// opting in does not break the paths the historical gate never allowed to combine — HDR ordering under
/// MSAA (the live viewport's default anti-aliasing) and HDR ordering on the offscreen still path.
@MainActor
final class HDROrderingAndOutputDitherTests: XCTestCase {
    private final class DrawDriver: NSObject, MTKViewDelegate {
        var onDraw: (() -> Void)?
        func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {}
        func draw(in view: MTKView) { onDraw?() }
    }

    private var window: NSWindow?

    override func tearDown() async throws {
        window?.contentView = nil
        window = nil
        try await super.tearDown()
    }

    private func makeHostedView(size: CGFloat = 256) throws -> MTKView {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal device unavailable")
        }
        let rect = NSRect(x: 0, y: 0, width: size, height: size)
        let view = MTKView(frame: rect, device: device)
        view.isPaused = true
        view.enableSetNeedsDisplay = false
        view.autoResizeDrawable = false
        view.drawableSize = CGSize(width: size, height: size)
        let host = NSWindow(contentRect: rect, styleMask: [.borderless], backing: .buffered, defer: false)
        host.contentView = view
        window = host
        return view
    }

    /// A bright specular scene: a smooth highlight ramp is what banding lives on, and a highlight above
    /// display white is what the tone-mapper's clip plateau lives on.
    private func makeHighlightScene() -> (scene: Scene, camera: Node) {
        let scene = Scene(environment: SceneEnvironment(
            background: .color(Vector3(0.01, 0.012, 0.02)),
            ambientLight: .color(Vector3(0.02, 0.02, 0.025))
        ))
        let camera = scene.addCamera(position: Vector3(0, 0.4, 3.2), lookAt: .zero, fov: 55)
        scene.addLight(type: .directional, intensity: 6, rotation: Vector3(-0.35, 0.2, 0))
        let material = BasicMaterial(color: Vector3(0.05, 0.07, 0.12))
        material.roughness = 0.18
        material.metallic = 0.0
        scene.addMesh(name: "Sphere", mesh: Primitives.sphere(radius: 1.1), material: material)
        return (scene, camera)
    }

    /// A unit-radiance emissive disc on black: the simplest fixture that reaches the tone mapper's
    /// clip plateau under exposure, with no dependence on BRDF or light rig details.
    private func makeEmissiveHighlightScene() -> (scene: Scene, camera: Node) {
        let scene = Scene(environment: SceneEnvironment(
            background: .color(Vector3(0, 0, 0), colorEncoding: .linear)
        ))
        let camera = scene.addCamera(position: Vector3(0, 0, 4), lookAt: .zero, fov: 55)
        scene.addMesh(
            name: "Emitter",
            mesh: Primitives.sphere(radius: 1.2),
            material: BasicMaterial(color: Vector3(1, 1, 1), isEmissive: true, lightingEnabled: false)
        )
        return (scene, camera)
    }

    @discardableResult
    private func renderLiveFrame(
        renderer: MetalRenderer,
        scene: Scene,
        view: MTKView,
        driver: DrawDriver,
        timeout: TimeInterval = 15
    ) -> RendererStats {
        let frameDone = expectation(description: "frame completion")
        driver.onDraw = { [weak renderer] in
            renderer?.render(scene: scene, cameraOverride: nil) { _ in frameDone.fulfill() }
        }
        view.draw()
        wait(for: [frameDone], timeout: timeout)
        return renderer.stats
    }

    // MARK: - Defaults

    func testDefaultsKeepTheHistoricalDisplayReferredBehaviour() throws {
        let renderer = try MetalRenderer()
        XCTAssertEqual(renderer.hdrOrdering, .temporalOnly)
        XCTAssertFalse(renderer.outputDithering)
        XCTAssertEqual(renderer.toneMappingMode, .none)
    }

    /// Only sRGB 8-bit targets are dithered: those are the ones that band, and the only ones the
    /// shader's encoded-space offset is calibrated for. A float target has nothing to break up, and a
    /// plain-unorm target quantises in a different space, so both must report a zero amplitude — which
    /// is what keeps their output byte-identical whatever the setting says.
    func testOutputDitherAmplitudeOnlyAppliesToSRGBEightBitTargets() {
        XCTAssertEqual(MetalRenderer.outputDitherAmplitude(for: .bgra8Unorm_srgb), 1.0 / 255.0, accuracy: 1e-9)
        XCTAssertEqual(MetalRenderer.outputDitherAmplitude(for: .rgba8Unorm_srgb), 1.0 / 255.0, accuracy: 1e-9)
        XCTAssertEqual(MetalRenderer.outputDitherAmplitude(for: .bgra8Unorm), 0)
        XCTAssertEqual(MetalRenderer.outputDitherAmplitude(for: .rgba16Float), 0)
    }

    /// The appended `ditherAmplitude` slot must not have disturbed the shared downsample layout: the
    /// Swift mirror and the MSL struct are matched by size, and the `0` default is what keeps every
    /// pre-existing caller byte-identical.
    func testDownsampleUniformsAppendedSlotDefaultsToDisabled() {
        let uniforms = GPUDownsampleUniforms(
            sourceTexelSize: SIMD2<Float>(0.5, 0.5),
            factor: 2
        )
        XCTAssertEqual(uniforms.ditherAmplitude, 0)
        XCTAssertEqual(MemoryLayout<GPUDownsampleUniforms>.size, 24)
    }

    // MARK: - Live path, HDR ordering under MSAA

    /// The historical gate tied HDR ordering to temporal AA, which *replaces* MSAA — so an MSAA frame
    /// could never run it. `.always` makes that combination reachable: the forward pass renders into a
    /// multisampled `rgba16Float` colour attachment that resolves into the HDR scene-colour transient,
    /// and every writer sharing the forward encoder needs a pipeline matched to both that format and the
    /// sample count. A missing variant would abort the frame, so a rendered frame reporting
    /// `usedHDRSceneColor` is the end-to-end proof that the whole set builds and binds.
    func testHDROrderingAlwaysRunsUnderMSAAOnTheLivePath() throws {
        let view = try makeHostedView()
        let renderer = try MetalRenderer()
        try renderer.attachTo(view: view)
        renderer.updateDrawableSize(to: view.drawableSize)
        let driver = DrawDriver()
        view.delegate = driver
        let scene = makeHighlightScene().scene

        renderer.antiAliasing = RendererAntiAliasingSettings(mode: .msaa(4))
        try XCTSkipUnless(renderer.rasterSampleCount > 1, "device does not support MSAA")

        // Baseline: the default gate leaves an MSAA frame display-referred.
        _ = renderLiveFrame(renderer: renderer, scene: scene, view: view, driver: driver)
        let display = renderLiveFrame(renderer: renderer, scene: scene, view: view, driver: driver)
        XCTAssertEqual(display.frameStatus, .rendered)
        XCTAssertFalse(display.usedHDRSceneColor)
        XCTAssertEqual(display.rasterSampleCount, renderer.rasterSampleCount)

        renderer.hdrOrdering = .always
        _ = renderLiveFrame(renderer: renderer, scene: scene, view: view, driver: driver)
        let hdr = renderLiveFrame(renderer: renderer, scene: scene, view: view, driver: driver)
        XCTAssertEqual(hdr.frameStatus, .rendered)
        XCTAssertTrue(hdr.usedHDRSceneColor, "MSAA + hdrOrdering .always must reach the HDR pipeline")
        XCTAssertFalse(hdr.usedTemporalAntiAliasing, "HDR ordering must not imply TAA")
        XCTAssertEqual(hdr.rasterSampleCount, renderer.rasterSampleCount, "MSAA must stay active")

        // And back: toggling off must return to the display-referred pipeline (the attachment format
        // change has to reallocate rather than hand back a mismatched cached texture).
        renderer.hdrOrdering = .temporalOnly
        _ = renderLiveFrame(renderer: renderer, scene: scene, view: view, driver: driver)
        let backToDisplay = renderLiveFrame(renderer: renderer, scene: scene, view: view, driver: driver)
        XCTAssertEqual(backToDisplay.frameStatus, .rendered)
        XCTAssertFalse(backToDisplay.usedHDRSceneColor)
    }

    // MARK: - Offscreen still path

    /// The offscreen still path is what every headless gate and photo export renders through, so it has
    /// its own HDR-ordering branch: `rgba16Float` content + post-composite intermediates, one 8-bit
    /// quantisation at the supersample downsample. It must produce a well-formed image of the requested
    /// size, and one that still resembles the display-referred render (same scene, same exposure — only
    /// the precision and the ordering change).
    func testHDROrderingAlwaysProducesAComparableOffscreenStill() async throws {
        let renderer = try MetalRenderer()
        renderer.toneMappingMode = .acesApproximation
        let (scene, camera) = makeHighlightScene()
        let size = CGSize(width: 96, height: 96)
        let options = RenderImageOptions(supersampleFactor: 1, includesPostProcessing: true)

        let displayRendered = await renderer.renderImage(
            scene: scene, camera: camera, size: size, options: options)
        let display = try XCTUnwrap(displayRendered)
        renderer.hdrOrdering = .always
        let hdrRendered = await renderer.renderImage(
            scene: scene, camera: camera, size: size, options: options)
        let hdr = try XCTUnwrap(hdrRendered)

        XCTAssertEqual(hdr.width, display.width)
        XCTAssertEqual(hdr.height, display.height)
        XCTAssertEqual(hdr.rgba8Pixels.count, display.rgba8Pixels.count)
        // Same scene through a higher-precision ordering: close, not identical.
        var absoluteDeltaSum = 0.0
        for index in display.rgba8Pixels.indices {
            let a = Int(display.rgba8Pixels[index])
            let b = Int(hdr.rgba8Pixels[index])
            absoluteDeltaSum += Double(abs(a - b))
        }
        let meanDelta = absoluteDeltaSum / Double(display.rgba8Pixels.count)
        XCTAssertLessThan(meanDelta, 12, "HDR ordering must not change the still's look wholesale")
    }

    /// Dithering must be *static*: the pattern carries no frame index, so a still rendered twice is
    /// bit-identical. Hosts (and the app's repeated-render stability gate) depend on that.
    func testOutputDitheringIsDeterministicAcrossRepeatedStills() async throws {
        let renderer = try MetalRenderer()
        renderer.toneMappingMode = .acesApproximation
        renderer.hdrOrdering = .always
        renderer.outputDithering = true
        let (scene, camera) = makeHighlightScene()
        let size = CGSize(width: 96, height: 96)
        let options = RenderImageOptions(supersampleFactor: 1, includesPostProcessing: true)

        let firstRendered = await renderer.renderImage(
            scene: scene, camera: camera, size: size, options: options)
        let first = try XCTUnwrap(firstRendered)
        let secondRendered = await renderer.renderImage(
            scene: scene, camera: camera, size: size, options: options)
        let second = try XCTUnwrap(secondRendered)
        XCTAssertEqual(first.rgba8Pixels, second.rgba8Pixels)
    }

    /// Dithering has to actually change the image — and only by sub-step amounts. The signature of a
    /// working ordered dither is that neighbouring pixels of a smooth ramp start alternating between the
    /// two bracketing levels instead of sitting on one, so the fraction of horizontally adjacent pairs
    /// that are exactly equal drops while no pixel moves by more than a couple of levels.
    func testOutputDitheringBreaksUpQuantisationPlateausWithoutShiftingTheImage() async throws {
        let renderer = try MetalRenderer()
        renderer.toneMappingMode = .acesApproximation
        renderer.hdrOrdering = .always
        let (scene, camera) = makeHighlightScene()
        let size = CGSize(width: 128, height: 128)
        let options = RenderImageOptions(supersampleFactor: 1, includesPostProcessing: true)

        let unditheredRendered = await renderer.renderImage(
            scene: scene, camera: camera, size: size, options: options)
        let undithered = try XCTUnwrap(unditheredRendered)
        renderer.outputDithering = true
        let ditheredRendered = await renderer.renderImage(
            scene: scene, camera: camera, size: size, options: options)
        let dithered = try XCTUnwrap(ditheredRendered)

        XCTAssertNotEqual(undithered.rgba8Pixels, dithered.rgba8Pixels, "dithering must change the store")
        var worst = 0
        for index in undithered.rgba8Pixels.indices {
            let a = Int(undithered.rgba8Pixels[index])
            let b = Int(dithered.rgba8Pixels[index])
            worst = max(worst, abs(a - b))
        }
        XCTAssertLessThanOrEqual(worst, 3, "a ±½-step dither must not move any pixel more than ~1 level")
        XCTAssertLessThan(
            flatNeighbourFraction(dithered), flatNeighbourFraction(undithered),
            "dithering must break equal-value runs apart")
    }

    /// Fraction of horizontally adjacent pixel pairs whose channel value is identical — high on a
    /// quantised ramp (flat plateaus), lower once a dither interleaves the bracketing levels.
    private func flatNeighbourFraction(_ image: RenderedImage) -> Double {
        var equal = 0
        var total = 0
        for y in 0..<image.height {
            for x in 0..<(image.width - 1) {
                let a = (y * image.width + x) * 4
                let b = a + 4
                for channel in 0..<3 {
                    if image.rgba8Pixels[a + channel] == image.rgba8Pixels[b + channel] { equal += 1 }
                    total += 1
                }
            }
        }
        return total == 0 ? 0 : Double(equal) / Double(total)
    }

    // MARK: - Normalised ACES

    /// The white-normalised curve exists to move the tone mapper's clip plateau off the useful highlight
    /// range: `saturate` over the raw Narkowicz rational flattens everything above scene luminance ≈7.2
    /// onto pure white, which draws a hard edge across a smooth specular core. Dividing by the curve's
    /// value at the ACES white point (11.2) pushes that crossing out to where the curve is nearly flat,
    /// so the normalised render must have *strictly fewer* fully clipped pixels while staying the same
    /// picture (the two curves differ by ≈1.2% below the knee).
    ///
    /// Measured over an exposure sweep rather than at one stop: the fixture's absolute radiance is not
    /// the point (and depends on how the emissive material scales), whereas "the raw curve starts
    /// clipping at a lower exposure than the normalised one" is exactly the property under test. Both
    /// saturate eventually — the sweep's *total* is what has to shrink.
    func testNormalizedACESShrinksTheClippedWhitePlateau() async throws {
        let renderer = try MetalRenderer()
        renderer.hdrOrdering = .always
        let (scene, camera) = makeEmissiveHighlightScene()
        let size = CGSize(width: 96, height: 96)
        let options = RenderImageOptions(supersampleFactor: 1, includesPostProcessing: true)

        var clippingTotal = 0
        var normalizedTotal = 0
        for exposure in stride(from: Float(0), through: Float(3), by: 0.5) {
            renderer.exposure = exposure
            renderer.toneMappingMode = .acesApproximation
            let clippingRendered = await renderer.renderImage(
                scene: scene, camera: camera, size: size, options: options)
            clippingTotal += fullyClippedPixelCount(try XCTUnwrap(clippingRendered))
            renderer.toneMappingMode = .acesApproximationNormalized
            let normalizedRendered = await renderer.renderImage(
                scene: scene, camera: camera, size: size, options: options)
            normalizedTotal += fullyClippedPixelCount(try XCTUnwrap(normalizedRendered))
        }

        XCTAssertGreaterThan(clippingTotal, 0, "sweep must actually reach the clip plateau")
        XCTAssertLessThan(
            normalizedTotal, clippingTotal,
            "normalising to the ACES white point must shrink the flat white plateau")
    }

    func testNormalizedACESIsANewCaseAndLeavesTheExistingOnesAlone() {
        XCTAssertEqual(RendererToneMappingMode.none.rawValue, 0)
        XCTAssertEqual(RendererToneMappingMode.reinhard.rawValue, 1)
        XCTAssertEqual(RendererToneMappingMode.acesApproximation.rawValue, 2)
        XCTAssertEqual(RendererToneMappingMode.acesApproximationNormalized.rawValue, 3)
        XCTAssertEqual(RendererToneMappingMode.highlightRolloff.rawValue, 4)
        XCTAssertTrue(RendererToneMappingMode.allCases.contains(.acesApproximationNormalized))
    }

    private func fullyClippedPixelCount(_ image: RenderedImage) -> Int {
        var count = 0
        for offset in stride(from: 0, to: image.rgba8Pixels.count, by: 4) {
            if image.rgba8Pixels[offset] == 255,
               image.rgba8Pixels[offset + 1] == 255,
               image.rgba8Pixels[offset + 2] == 255 {
                count += 1
            }
        }
        return count
    }
}

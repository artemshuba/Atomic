import Metal
import MetalKit
import XCTest
@testable import AtomicBase

/// `Renderer.applySceneRenderSettings` contract: authored look controls land on the renderer, and
/// `includesPostProcessing == false` applies the *neutral* look subset (the live post composite is
/// structural — it always tonemaps the HDR scene color — so "post off" means "no look applied", not
/// "skip the pass"). AO/volumetric/fog/shadow are scene lighting, not look, and apply either way.
@MainActor
final class SceneRenderSettingsApplyTests: XCTestCase {
    private final class LookRenderer: Renderer {
        let device: MTLDevice
        var isWireframeModeEnabled = false
        var exposure: Float = 99
        var toneMappingMode: RendererToneMappingMode = .reinhard
        var bloom = RendererBloomSettings(isEnabled: true, intensity: 3)
        var colorGrading = RendererColorGradeSettings(isEnabled: true, saturation: 2)
        var ambientOcclusion = RendererAmbientOcclusionSettings()
        var volumetric = RendererVolumetricSettings()
        var fog = RendererFogSettings()
        var shadowSettings = RendererShadowSettings()
        var pathTracerSettings = RendererPathTracerSettings()

        init() throws {
            guard let device = MTLCreateSystemDefaultDevice() else {
                throw XCTSkip("Metal device is unavailable on this host.")
            }
            self.device = device
        }

        func attachTo(view: MTKView) throws {}
        func updateDrawableSize(to size: CGSize) {}
        func clearResourceCache() {}
        func render(scene: AtomicBase.Scene) {}
    }

    func testPostOnAppliesAuthoredLook() throws {
        let renderer = try LookRenderer()
        var settings = SceneRenderSettings()
        settings.includesPostProcessing = true
        settings.exposure = 1.5
        settings.toneMappingMode = .acesApproximation
        settings.bloom.isEnabled = true
        settings.bloom.intensity = 0.7
        settings.ambientOcclusion.isEnabled = true
        settings.ambientOcclusion.denoiseStrength = 0.5

        renderer.applySceneRenderSettings(settings)

        XCTAssertEqual(renderer.exposure, 1.5)
        XCTAssertEqual(renderer.toneMappingMode, .acesApproximation)
        XCTAssertEqual(renderer.pathTracerSettings.pathTracerDisplayTransform, .acesApproximation,
                       "the authored tone map is the path tracer's display transform too")
        XCTAssertTrue(renderer.bloom.isEnabled)
        XCTAssertEqual(renderer.bloom.intensity, 0.7)
        XCTAssertEqual(renderer.ambientOcclusion.denoiseStrength, 0.5)
    }

    func testPostOffAppliesNeutralLookButKeepsLighting() throws {
        let renderer = try LookRenderer()
        var settings = SceneRenderSettings()
        settings.includesPostProcessing = false
        settings.exposure = 1.5
        settings.toneMappingMode = .acesApproximation
        settings.bloom.isEnabled = true
        settings.colorGrading.isEnabled = true
        settings.colorGrading.vignetteIntensity = 0.4
        settings.ambientOcclusion.isEnabled = true
        settings.ambientOcclusion.intensity = 1.2
        settings.volumetric.isEnabled = true
        settings.fog.isEnabled = true

        renderer.applySceneRenderSettings(settings)

        // Look controls neutralized — including the pre-existing renderer state.
        XCTAssertEqual(renderer.exposure, 0)
        XCTAssertEqual(renderer.toneMappingMode, RendererToneMappingMode.none)
        XCTAssertEqual(renderer.pathTracerSettings.pathTracerDisplayTransform, RendererToneMappingMode.none)
        XCTAssertFalse(renderer.bloom.isEnabled)
        XCTAssertFalse(renderer.colorGrading.isEnabled)
        XCTAssertEqual(renderer.colorGrading.vignetteIntensity, 0)

        // Scene lighting still applies.
        XCTAssertTrue(renderer.ambientOcclusion.isEnabled)
        XCTAssertEqual(renderer.ambientOcclusion.intensity, 1.2)
        XCTAssertTrue(renderer.volumetric.isEnabled)
        XCTAssertTrue(renderer.fog.isEnabled)
    }

    /// A scene authored with no tone map must resolve linearly on *both* paths. The path tracer's
    /// display transform defaults to the engine filmic curve when a host never sets it; once a scene's
    /// look is applied, that default must not survive — otherwise the raster and path-traced renders of
    /// one scene differ by an ACES curve.
    func testAuthoredNoneToneMapReachesThePathTracer() throws {
        let renderer = try LookRenderer()
        renderer.pathTracerSettings.pathTracerDisplayTransform = nil
        XCTAssertEqual(renderer.pathTracerSettings.resolvedDisplayTransform, .acesApproximation,
                       "precondition: the engine default is the filmic curve")
        var settings = SceneRenderSettings()
        settings.includesPostProcessing = true
        settings.toneMappingMode = .none

        renderer.applySceneRenderSettings(settings)

        XCTAssertEqual(renderer.pathTracerSettings.resolvedDisplayTransform, RendererToneMappingMode.none)
    }

    /// The editor applies its quality tier right after the scene's look. A tier is a cost bundle whose
    /// path-tracer settings carry no display transform, and adopting them wholesale reset the transform
    /// to the engine default — the authored `none` never reached the viewport, which still resolved
    /// through ACES while the raster path honoured the scene.
    func testQualityPresetKeepsThePathTracerDisplayTransform() throws {
        guard let renderer = try? MetalRenderer() else { throw XCTSkip("Metal device unavailable") }
        defer { renderer.teardown() }
        var settings = SceneRenderSettings()
        settings.includesPostProcessing = true
        settings.toneMappingMode = .none
        renderer.applySceneRenderSettings(settings)
        XCTAssertEqual(renderer.pathTracerSettings.resolvedDisplayTransform, RendererToneMappingMode.none)

        renderer.qualityPreset = .balanced

        XCTAssertEqual(renderer.pathTracerSettings.resolvedDisplayTransform, RendererToneMappingMode.none,
                       "a quality tier must not change the display transform")
        XCTAssertEqual(renderer.pathTracerSettings.maxBounces, RendererQualityPreset.balanced.settings.pathTracerSettings.maxBounces,
                       "the tier's cost settings still apply")
    }

    /// The ambient's meaning in the path tracer is the host's lighting model, not a cost, so a tier
    /// keeps it like the display transform.
    func testQualityPresetKeepsThePathTracerAmbientLighting() throws {
        guard let renderer = try? MetalRenderer() else { throw XCTSkip("Metal device unavailable") }
        defer { renderer.teardown() }
        var pathTracer = renderer.pathTracerSettings
        pathTracer.ambientLighting = .sky
        renderer.pathTracerSettings = pathTracer

        renderer.qualityPreset = .quality

        XCTAssertEqual(renderer.pathTracerSettings.ambientLighting, .sky)
    }
}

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
        XCTAssertFalse(renderer.bloom.isEnabled)
        XCTAssertFalse(renderer.colorGrading.isEnabled)
        XCTAssertEqual(renderer.colorGrading.vignetteIntensity, 0)

        // Scene lighting still applies.
        XCTAssertTrue(renderer.ambientOcclusion.isEnabled)
        XCTAssertEqual(renderer.ambientOcclusion.intensity, 1.2)
        XCTAssertTrue(renderer.volumetric.isEnabled)
        XCTAssertTrue(renderer.fog.isEnabled)
    }
}

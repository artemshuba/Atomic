import MetalKit
import XCTest
import simd
@testable import AtomicBase

@MainActor
final class FogAndColorGradeTests: XCTestCase {
    // MARK: - Fog settings + packing

    func testFogDefaultsAreDisabledAndPackZeroEnableFlag() {
        let fog = RendererFogSettings()
        XCTAssertFalse(fog.isEnabled)
        // Disabled fog must pack a zero enable flag so the shader takes the no-op path.
        XCTAssertEqual(fog.gpuParams.x, 0)
    }

    func testFogPackingCarriesColorDensityStartAndOpacity() {
        let fog = RendererFogSettings(
            isEnabled: true,
            color: Vector3(0.1, 0.2, 0.3),
            density: 0.4,
            startDistance: 5,
            maxOpacity: 0.8
        )
        XCTAssertEqual(fog.gpuColorAndDensity, SIMD4<Float>(0.1, 0.2, 0.3, 0.4))
        XCTAssertEqual(fog.gpuParams, SIMD4<Float>(1, 5, 0.8, 0))
    }

    func testFogSanitizesNegativeAndOutOfRangeInputs() {
        let fog = RendererFogSettings(
            isEnabled: true,
            color: Vector3(1, 1, 1),
            density: -3,
            startDistance: -7,
            maxOpacity: 4
        )
        XCTAssertEqual(fog.density, 0)
        XCTAssertEqual(fog.startDistance, 0)
        XCTAssertEqual(fog.maxOpacity, 1)
        XCTAssertEqual(fog.gpuParams, SIMD4<Float>(1, 0, 1, 0))
    }

    // MARK: - Volumetric settings + packing

    func testLocalPhaseInheritsAndSanitizesWithoutChangingDirectionalPhase() {
        var settings = RendererVolumetricSettings(anisotropy: 0.12)
        XCTAssertEqual(settings.gpuRender.z, 0.12)
        settings.localLightAnisotropy = 1.5
        XCTAssertEqual(settings.sanitized().gpuRender.z, 0.95)
        XCTAssertEqual(settings.sanitized().gpuParams.w, 0.12)
        settings.localLightAnisotropy = .nan
        XCTAssertEqual(settings.sanitized().gpuRender.z, 0.12)
    }

    func testVolumetricDefaultsAreDisabledAndPackZeroEnableFlag() {
        let volumetric = RendererVolumetricSettings()
        XCTAssertFalse(volumetric.isEnabled)
        XCTAssertEqual(volumetric.gpuParams.x, 0)
    }

    func testVolumetricPackingCarriesMediumAndSamplingControls() {
        let volumetric = RendererVolumetricSettings(
            isEnabled: true,
            scattering: 0.2,
            absorption: 0.05,
            anisotropy: 0.4,
            ambientColor: Vector3(0.1, 0.2, 0.3),
            ambientIntensity: 0.75,
            maxDistance: 42,
            sampleCount: 12,
            heightFalloff: 0.25,
            height: 1.5
        )

        XCTAssertEqual(volumetric.gpuParams, SIMD4<Float>(1, 0.2, 0.05, 0.4))
        XCTAssertEqual(volumetric.gpuAmbient, SIMD4<Float>(0.1, 0.2, 0.3, 0.75))
        XCTAssertEqual(volumetric.gpuOptions, SIMD4<Float>(42, 12, 0.25, 1.5))
    }

    func testVolumetricSanitizesOutOfRangeInputs() {
        let volumetric = RendererVolumetricSettings(
            isEnabled: true,
            scattering: -1,
            absorption: -2,
            anisotropy: 2,
            ambientIntensity: -3,
            maxDistance: -4,
            sampleCount: 99,
            heightFalloff: -5
        )

        XCTAssertEqual(volumetric.scattering, 0)
        XCTAssertEqual(volumetric.absorption, 0)
        XCTAssertEqual(volumetric.anisotropy, 0.95)
        XCTAssertEqual(volumetric.ambientIntensity, 0)
        XCTAssertEqual(volumetric.maxDistance, 0.001)
        XCTAssertEqual(volumetric.sampleCount, 32)
        XCTAssertEqual(volumetric.heightFalloff, 0)
    }

    /// Reduced-resolution jittered volumetrics: the deliberate default migration
    /// is half-resolution deferred evaluation with full-strength jitter and depth-aware upsampling.
    func testVolumetricReducedResolutionDefaultsAndPacking() {
        let volumetric = RendererVolumetricSettings()
        XCTAssertEqual(volumetric.resolutionScale, 0.5)
        XCTAssertEqual(volumetric.jitterStrength, 1)
        XCTAssertEqual(volumetric.upsampleFilter, .depthAware)
        XCTAssertEqual(volumetric.gpuRender, SIMD4<Float>(1, 0, 0, 0))

        let unjittered = RendererVolumetricSettings(jitterStrength: 0.25)
        XCTAssertEqual(unjittered.gpuRender.x, 0.25)
    }

    func testVolumetricReducedResolutionSanitizesAndRoundTrips() {
        let volumetric = RendererVolumetricSettings(
            resolutionScale: 0.05,
            jitterStrength: -1,
            upsampleFilter: .bilinear
        )
        XCTAssertEqual(volumetric.resolutionScale, 0.25, "scale clamps up to the 1/4-res floor")
        XCTAssertEqual(volumetric.jitterStrength, 0, "jitter clamps to 0...1")
        XCTAssertEqual(volumetric.upsampleFilter, .bilinear)

        let oversized = RendererVolumetricSettings(resolutionScale: 4, jitterStrength: 3)
        XCTAssertEqual(oversized.resolutionScale, 1, "scale clamps down to native")
        XCTAssertEqual(oversized.jitterStrength, 1)

        let sanitized = RendererVolumetricSettings(
            resolutionScale: 0.75, jitterStrength: 0.5, upsampleFilter: .bilinear
        ).sanitized()
        XCTAssertEqual(sanitized.resolutionScale, 0.75)
        XCTAssertEqual(sanitized.jitterStrength, 0.5)
        XCTAssertEqual(sanitized.upsampleFilter, .bilinear)
    }

    // MARK: - Color grade settings + packing

    func testColorGradeDefaultsAreIdentityAndDisabled() {
        let grade = RendererColorGradeSettings()
        XCTAssertFalse(grade.isEnabled)
        XCTAssertEqual(grade.tint, Vector3(1, 1, 1))
        XCTAssertEqual(grade.saturation, 1)
        XCTAssertEqual(grade.contrast, 1)
        XCTAssertEqual(grade.lift, 0)
        // Disabled grade packs a zero enable flag so the post pass leaves the image unchanged.
        XCTAssertEqual(grade.gpuParams.x, 0)
    }

    func testColorGradePackingCarriesTintSaturationContrastLift() {
        let grade = RendererColorGradeSettings(
            isEnabled: true,
            tint: Vector3(1.0, 0.9, 0.6),
            saturation: 0.5,
            contrast: 1.2,
            lift: 0.05
        )
        XCTAssertEqual(grade.gpuTintAndSaturation, SIMD4<Float>(1.0, 0.9, 0.6, 0.5))
        XCTAssertEqual(grade.gpuParams, SIMD4<Float>(1, 1.2, 0.05, 0))
    }

    func testColorGradeSanitizesOutOfRangeInputs() {
        let grade = RendererColorGradeSettings(
            isEnabled: true,
            tint: Vector3(1, 1, 1),
            saturation: 9,
            contrast: -2,
            lift: 5
        )
        XCTAssertEqual(grade.saturation, 4)
        XCTAssertEqual(grade.contrast, 0)
        XCTAssertEqual(grade.lift, 1)
    }

    func testRasterPostIdentityLeavesGradeDisabled() {
        XCTAssertEqual(GPURasterPostUniforms.identity.gradeParams.x, 0)
        XCTAssertEqual(GPURasterPostUniforms.identity.tintAndSaturation, SIMD4<Float>(1, 1, 1, 1))
        XCTAssertEqual(GPURasterPostUniforms.identity.aoParams.x, 0)
        XCTAssertEqual(GPURasterPostUniforms.identity.bloomParams, RendererBloomSettings().gpuParams)
        XCTAssertEqual(GPURasterPostUniforms.identity.bloomOptions, RendererBloomSettings().gpuOptions)
    }

    // MARK: - Contrast curve

    /// Raising the contrast must darken shadows without cutting them to black: a straight line through mid-gray
    /// sends every channel below a threshold to zero, which loses dark detail and shifts its hue.
    func testRaisedContrastKeepsShadowsAndHighlightsApart() async throws {
        let shadow = Vector3(0.14, 0.10, 0.06)
        let original = try await gradedPixel(of: shadow, contrast: 1)
        let raised = try await gradedPixel(of: shadow, contrast: 1.2)

        XCTAssertLessThan(raised.x, original.x)
        XCTAssertLessThan(raised.y, original.y)
        XCTAssertLessThan(raised.z, original.z)
        XCTAssertGreaterThan(raised.x, raised.y)
        XCTAssertGreaterThan(raised.y, raised.z)
        XCTAssertGreaterThan(raised.z, 0)

        let highlight = try await gradedPixel(of: Vector3(0.94, 0.90, 0.86), contrast: 1.2)
        XCTAssertLessThan(highlight.x, 255)
        XCTAssertGreaterThan(highlight.x, highlight.y)
        XCTAssertGreaterThan(highlight.y, highlight.z)
        XCTAssertGreaterThan(highlight.z, 0.86 * 255)
    }

    func testContrastFollowsTheCurveOnBothSidesOfMidGray() async throws {
        let levels = Vector3(0.1, 0.3, 0.8)
        for contrast: Float in [0.5, 1.04, 2] {
            let pixel = try await gradedPixel(of: levels, contrast: contrast)
            XCTAssertEqual(pixel.x, 255 * 0.5 * pow(0.2, contrast), accuracy: 1.5, "contrast \(contrast)")
            XCTAssertEqual(pixel.y, 255 * 0.5 * pow(0.6, contrast), accuracy: 1.5, "contrast \(contrast)")
            XCTAssertEqual(pixel.z, 255 * (1 - 0.5 * pow(0.4, contrast)), accuracy: 1.5, "contrast \(contrast)")
        }
    }

    func testContrastKeepsBlackMidGrayAndWhite() async throws {
        for contrast: Float in [0.5, 1.2, 4] {
            let pixel = try await gradedPixel(of: Vector3(0, 0.5, 1), contrast: contrast)
            XCTAssertEqual(pixel.x, 0, "contrast \(contrast)")
            // The scene color is stored in 8 bits, and the curve multiplies that rounding by its slope.
            XCTAssertEqual(pixel.y, 127.5, accuracy: 1 + 0.5 * contrast, "contrast \(contrast)")
            XCTAssertEqual(pixel.z, 255, "contrast \(contrast)")
        }
    }

    func testZeroContrastIsFlatMidGray() async throws {
        let pixel = try await gradedPixel(of: Vector3(0, 0.3, 1), contrast: 0)
        XCTAssertEqual(pixel.x, 127.5, accuracy: 1)
        XCTAssertEqual(pixel.y, 127.5, accuracy: 1)
        XCTAssertEqual(pixel.z, 127.5, accuracy: 1)
    }

    /// The displayed 0...255 value of a flat surface of an sRGB `color` after grading with `contrast` alone.
    private func gradedPixel(of color: Vector3, contrast: Float) async throws -> SIMD3<Float> {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Metal device is unavailable") }
        let renderer = try MetalRenderer(configuration: RenderConfiguration())
        renderer.bloom.isEnabled = false
        renderer.colorGrading = RendererColorGradeSettings(isEnabled: true, contrast: contrast)

        let scene = Scene()
        let camera = scene.addCamera(position: Vector3(0, 0, 3), lookAt: .zero, fov: 60)
        scene.addMesh(
            name: "Swatch",
            mesh: Primitives.cube(size: 2),
            material: BasicMaterial(color: color, isEmissive: true, lightingEnabled: false)
        )

        let rendered = await renderer.renderImage(
            scene: scene, camera: camera, size: CGSize(width: 32, height: 32),
            options: RenderImageOptions(supersampleFactor: 1, includesPostProcessing: true))
        let image = try XCTUnwrap(rendered)
        let center: Int = (image.height / 2 * image.width + image.width / 2) * 4
        let pixels = image.rgba8Pixels
        return SIMD3(Float(pixels[center]), Float(pixels[center + 1]), Float(pixels[center + 2]))
    }

    // MARK: - Bloom settings + packing

    func testBloomDefaultsPreserveConservativeRasterBloom() {
        let bloom = RendererBloomSettings()

        XCTAssertTrue(bloom.isEnabled)
        XCTAssertEqual(bloom.threshold, 0.78, accuracy: 0.000_001)
        XCTAssertEqual(bloom.intensity, 1, accuracy: 0.000_001)
        XCTAssertEqual(bloom.radius, 1, accuracy: 0.000_001)
        XCTAssertEqual(bloom.softKnee, 0.22, accuracy: 0.000_001)
    }

    func testBloomPackingCarriesThresholdIntensityRadiusAndSoftKnee() {
        let bloom = RendererBloomSettings(
            isEnabled: true,
            threshold: 1.2,
            intensity: 2.5,
            radius: 3,
            softKnee: 0.4
        )

        XCTAssertEqual(bloom.gpuParams, SIMD4<Float>(1, 1.2, 2.5, 3))
        XCTAssertEqual(bloom.gpuOptions, SIMD4<Float>(0.4, 0, 0, 0))
    }

    func testBloomSanitizesOutOfRangeInputs() {
        let bloom = RendererBloomSettings(
            isEnabled: true,
            threshold: -1,
            intensity: 40,
            radius: 0,
            softKnee: -0.5
        )

        XCTAssertEqual(bloom.threshold, 0)
        XCTAssertEqual(bloom.intensity, 8)
        XCTAssertEqual(bloom.radius, 0.25)
        XCTAssertEqual(bloom.softKnee, 0.001)
    }

    // MARK: - Ambient occlusion settings + packing

    func testAmbientOcclusionDefaultsAreDisabledAndPackZeroEnableFlag() {
        let ambientOcclusion = RendererAmbientOcclusionSettings()
        XCTAssertFalse(ambientOcclusion.isEnabled)
        XCTAssertEqual(ambientOcclusion.gpuParams.x, 0)
    }

    func testAmbientOcclusionPackingCarriesIntensityRadiusAndBias() {
        let ambientOcclusion = RendererAmbientOcclusionSettings(
            isEnabled: true,
            intensity: 0.5,
            radius: 6,
            bias: 0.01
        )
        XCTAssertEqual(ambientOcclusion.gpuParams, SIMD4<Float>(1, 0.5, 6, 0.01))
    }

    func testAmbientOcclusionSanitizesOutOfRangeInputs() {
        let ambientOcclusion = RendererAmbientOcclusionSettings(
            isEnabled: true,
            intensity: 9,
            radius: -4,
            bias: -2
        )
        XCTAssertEqual(ambientOcclusion.intensity, 2)
        XCTAssertEqual(ambientOcclusion.radius, 1)
        XCTAssertEqual(ambientOcclusion.bias, 0)
        XCTAssertEqual(ambientOcclusion.gpuParams, SIMD4<Float>(1, 2, 1, 0))
    }

    func testAmbientOcclusionRadiusModeDefaultsToPixels() {
        let ambientOcclusion = RendererAmbientOcclusionSettings()
        XCTAssertEqual(ambientOcclusion.radiusMode, .pixels)
        XCTAssertEqual(ambientOcclusion.worldRadius, 0.5)
        // Pixel mode packs a zero mode flag so the shader takes the historical branch.
        let projection = Matrix4x4.perspective(fovY: .pi / 2, aspect: 1, near: 0.1, far: 100)
        XCTAssertEqual(ambientOcclusion.gpuWorldParams(projectionMatrix: projection).x, 0)
    }

    func testAmbientOcclusionWorldPackingCarriesModeRadiusAndProjectionScale() {
        let ambientOcclusion = RendererAmbientOcclusionSettings(
            isEnabled: true,
            radiusMode: .world,
            worldRadius: 0.75
        )
        // fovY 90° → P11 = 1/tan(45°) = 1.
        let projection = Matrix4x4.perspective(fovY: .pi / 2, aspect: 1, near: 0.1, far: 100)
        let worldParams = ambientOcclusion.gpuWorldParams(projectionMatrix: projection)
        XCTAssertEqual(worldParams.x, 1)
        XCTAssertEqual(worldParams.y, 0.75)
        XCTAssertEqual(worldParams.z, 1, accuracy: 1e-5)
    }

    func testAmbientOcclusionDepthParamsReconstructViewDistance() {
        let ambientOcclusion = RendererAmbientOcclusionSettings(radiusMode: .world)
        let near: Float = 0.1
        let far: Float = 100
        let projection = Matrix4x4.perspective(fovY: .pi / 3, aspect: 1.5, near: near, far: far)
        let depthParams = ambientOcclusion.gpuDepthParams(projectionMatrix: projection)

        // Project a view-space point at distance 5 through the projection and reconstruct that
        // distance from its NDC depth exactly as the shader does: viewDistance = B / (depth + A).
        let viewDistance: Float = 5
        let clip = projection * Vector4(0, 0, -viewDistance, 1)
        let ndcDepth = clip.z / clip.w
        let reconstructed = depthParams.y / (ndcDepth + depthParams.x)
        XCTAssertEqual(reconstructed, viewDistance, accuracy: 1e-3)

        // The depth terms map near → 0 and far → 1 in NDC (not reversed).
        let nearClip = projection * Vector4(0, 0, -near, 1)
        let farClip = projection * Vector4(0, 0, -far, 1)
        XCTAssertEqual(nearClip.z / nearClip.w, 0, accuracy: 1e-5)
        XCTAssertEqual(farClip.z / farClip.w, 1, accuracy: 1e-5)
    }

    func testAmbientOcclusionSanitizesWorldRadiusAndPreservesMode() {
        let tooSmall = RendererAmbientOcclusionSettings(radiusMode: .world, worldRadius: 0)
        XCTAssertEqual(tooSmall.worldRadius, 0.01)
        let tooLarge = RendererAmbientOcclusionSettings(radiusMode: .world, worldRadius: 100)
        XCTAssertEqual(tooLarge.worldRadius, 10)
        XCTAssertEqual(tooLarge.sanitized().radiusMode, .world)
        XCTAssertEqual(tooLarge.sanitized().worldRadius, 10)
    }

    // MARK: - Specular AA settings + packing

    func testSpecularAADefaultsAreEnabledAndPackControls() {
        let specularAA = RendererSpecularAntialiasingSettings()
        XCTAssertTrue(specularAA.isEnabled)
        XCTAssertEqual(specularAA.gpuOptions, SIMD4<Float>(1, 0.5, 0.25, 0))
    }

    func testSpecularAASanitizesOutOfRangeInputs() {
        let specularAA = RendererSpecularAntialiasingSettings(
            isEnabled: true,
            strength: 9,
            maxRoughnessIncrease: -2
        )

        XCTAssertEqual(specularAA.strength, 4)
        XCTAssertEqual(specularAA.maxRoughnessIncrease, 0)
        XCTAssertEqual(specularAA.gpuOptions, SIMD4<Float>(1, 4, 0, 0))
    }

    // MARK: - Configuration round-trip

    func testRenderConfigurationPropagatesFogAndGradeToRenderer() throws {
        let configuration = RenderConfiguration(
            fog: RendererFogSettings(isEnabled: true, color: Vector3(0.2, 0.3, 0.4), density: 0.1),
            volumetric: RendererVolumetricSettings(isEnabled: true, scattering: 0.07, sampleCount: 5),
            colorGrading: RendererColorGradeSettings(isEnabled: true, saturation: 0.5),
            ambientOcclusion: RendererAmbientOcclusionSettings(isEnabled: true, intensity: 0.6),
            specularAntialiasing: RendererSpecularAntialiasingSettings(
                isEnabled: false,
                strength: 0.2,
                maxRoughnessIncrease: 0.1
            )
        )
        let renderer = try MetalRenderer(configuration: configuration)
        XCTAssertTrue(renderer.fog.isEnabled)
        XCTAssertEqual(renderer.fog.color, Vector3(0.2, 0.3, 0.4))
        XCTAssertTrue(renderer.volumetric.isEnabled)
        XCTAssertEqual(renderer.volumetric.scattering, 0.07)
        XCTAssertEqual(renderer.volumetric.sampleCount, 5)
        XCTAssertTrue(renderer.colorGrading.isEnabled)
        XCTAssertEqual(renderer.colorGrading.saturation, 0.5)
        XCTAssertTrue(renderer.ambientOcclusion.isEnabled)
        XCTAssertEqual(renderer.ambientOcclusion.intensity, 0.6)
        XCTAssertFalse(renderer.specularAntialiasing.isEnabled)
        XCTAssertEqual(renderer.specularAntialiasing.strength, 0.2, accuracy: 0.000_001)
        XCTAssertEqual(renderer.specularAntialiasing.maxRoughnessIncrease, 0.1, accuracy: 0.000_001)
    }

    // MARK: - Behavioral: fog shifts distant surfaces toward the fog color

    func testEnablingFogShiftsDistantSurfaceTowardFogColor() async throws {
        let renderer = try MetalRenderer()

        func renderCenter(fog: RendererFogSettings) async throws -> (r: UInt8, g: UInt8, b: UInt8) {
            renderer.fog = fog
            let scene = Scene(environment: SceneEnvironment(
                background: .color(Vector3(0, 0, 0), colorEncoding: .linear)
            ))
            let cameraNode = scene.addCamera(position: Vector3(0, 0, 4), lookAt: Vector3(0, 0, 0), fov: 60)
            // Emissive red surface a few units in front of the camera.
            scene.addMesh(
                name: "Cube",
                mesh: Primitives.cube(size: 1.4),
                material: BasicMaterial(color: Vector3(1, 0, 0), isEmissive: true, lightingEnabled: false)
            )
            let __pt5 = await renderer.renderImage(
                scene: scene,
                camera: cameraNode,
                size: CGSize(width: 64, height: 64),
                supersampleFactor: 1
            )
            let image = try XCTUnwrap(__pt5)
            let index = (32 * image.width + 32) * 4
            return (image.rgba8Pixels[index], image.rgba8Pixels[index + 1], image.rgba8Pixels[index + 2])
        }

        let baseline = try await renderCenter(fog: RendererFogSettings())
        let foggy = try await renderCenter(fog: RendererFogSettings(
            isEnabled: true,
            color: Vector3(0, 0, 1), // linear blue, distinct from the red surface
            density: 0.6,
            startDistance: 0,
            maxOpacity: 1
        ))

        // Baseline is a strong red surface; fog must pull the center toward blue.
        XCTAssertGreaterThan(baseline.r, 150)
        XCTAssertLessThan(baseline.b, 80)
        XCTAssertGreaterThan(Int(foggy.b), Int(baseline.b) + 60)
        XCTAssertLessThan(Int(foggy.r), Int(baseline.r) - 60)
        XCTAssertGreaterThan(foggy.b, foggy.r)
    }

    // MARK: - Behavioral: volumetrics attenuate surfaces and add in-scatter

    func testEnablingVolumetricsAddsAmbientInScatter() async throws {
        let renderer = try MetalRenderer()

        func renderCenter(volumetric: RendererVolumetricSettings) async throws -> (r: UInt8, g: UInt8, b: UInt8) {
            renderer.volumetric = volumetric
            let scene = Scene(environment: SceneEnvironment(
                background: .color(Vector3(0, 0, 0), colorEncoding: .linear)
            ))
            let cameraNode = scene.addCamera(position: Vector3(0, 0, 4), lookAt: Vector3(0, 0, 0), fov: 60)
            scene.addMesh(
                name: "Cube",
                mesh: Primitives.cube(size: 1.4),
                material: BasicMaterial(color: Vector3(1, 0, 0), isEmissive: true, lightingEnabled: false)
            )
            let __pt6 = await renderer.renderImage(
                scene: scene,
                camera: cameraNode,
                size: CGSize(width: 64, height: 64),
                supersampleFactor: 1
            )
            let image = try XCTUnwrap(__pt6)
            let index = (32 * image.width + 32) * 4
            return (image.rgba8Pixels[index], image.rgba8Pixels[index + 1], image.rgba8Pixels[index + 2])
        }

        let baseline = try await renderCenter(volumetric: RendererVolumetricSettings())
        let hazy = try await renderCenter(volumetric: RendererVolumetricSettings(
            isEnabled: true,
            scattering: 0.8,
            absorption: 0.05,
            ambientColor: Vector3(0, 0, 1),
            ambientIntensity: 3,
            maxDistance: 10,
            sampleCount: 8
        ))

        XCTAssertGreaterThan(baseline.r, 150)
        XCTAssertLessThan(baseline.b, 80)
        XCTAssertGreaterThan(Int(hazy.b), Int(baseline.b) + 60)
        XCTAssertLessThan(Int(hazy.r), Int(baseline.r) - 40)
        XCTAssertGreaterThan(hazy.b, hazy.r)
    }
}

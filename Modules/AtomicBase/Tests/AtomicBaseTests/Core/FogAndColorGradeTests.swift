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

    // MARK: - Configuration round-trip

    func testRenderConfigurationPropagatesFogAndGradeToRenderer() throws {
        let configuration = RenderConfiguration(
            fog: RendererFogSettings(isEnabled: true, color: Vector3(0.2, 0.3, 0.4), density: 0.1),
            colorGrading: RendererColorGradeSettings(isEnabled: true, saturation: 0.5),
            ambientOcclusion: RendererAmbientOcclusionSettings(isEnabled: true, intensity: 0.6)
        )
        let renderer = try MetalRenderer(configuration: configuration)
        XCTAssertTrue(renderer.fog.isEnabled)
        XCTAssertEqual(renderer.fog.color, Vector3(0.2, 0.3, 0.4))
        XCTAssertTrue(renderer.colorGrading.isEnabled)
        XCTAssertEqual(renderer.colorGrading.saturation, 0.5)
        XCTAssertTrue(renderer.ambientOcclusion.isEnabled)
        XCTAssertEqual(renderer.ambientOcclusion.intensity, 0.6)
    }

    // MARK: - Behavioral: fog shifts distant surfaces toward the fog color

    func testEnablingFogShiftsDistantSurfaceTowardFogColor() throws {
        let renderer = try MetalRenderer()

        func renderCenter(fog: RendererFogSettings) throws -> (r: UInt8, g: UInt8, b: UInt8) {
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
            let image = try XCTUnwrap(renderer.renderImage(
                scene: scene,
                camera: cameraNode,
                size: CGSize(width: 64, height: 64),
                supersampleFactor: 1
            ))
            let index = (32 * image.width + 32) * 4
            return (image.rgba8Pixels[index], image.rgba8Pixels[index + 1], image.rgba8Pixels[index + 2])
        }

        let baseline = try renderCenter(fog: RendererFogSettings())
        let foggy = try renderCenter(fog: RendererFogSettings(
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
}

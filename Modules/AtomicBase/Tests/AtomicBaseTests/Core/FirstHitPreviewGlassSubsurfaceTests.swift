import XCTest
@testable import AtomicBase

/// Realistic-preview (CPU reference) parity for the principled glass/subsurface channels:
/// transmission refracts to what is behind the surface, and subsurface adds a back-lit glow.
/// Both are gated so `transmission == 0` / `subsurface == 0` reproduce the opaque baseline.
final class FirstHitPreviewGlassSubsurfaceTests: XCTestCase {
    private struct RGB { var r: Float; var g: Float; var b: Float }

    private func referenceRenderer() -> FirstHitPreviewRenderer {
        // Isolate the transmitted lobe: no reflection ray, no indirect bounce, hard light.
        FirstHitPreviewRenderer(
            maximumDimension: 64,
            directionalLightAngularRadiusRadians: 0,
            indirectDiffuseBounceIntensity: 0,
            reflectedSpecularIntensity: 0
        )
    }

    @MainActor
    func testTransmissionRevealsTheBackgroundThroughGlass() throws {
        let opaque = try centerPixel(transmission: 0)
        let glass = try centerPixel(transmission: 1)

        // The opaque baseline is an achromatic lit surface; the glass instead refracts the red
        // background through to the camera, so the center pixel becomes strongly red-dominant.
        XCTAssertEqual(opaque.r, opaque.g, accuracy: 0.05)
        XCTAssertEqual(opaque.r, opaque.b, accuracy: 0.05)
        XCTAssertGreaterThan(glass.r, glass.g + 0.3)
        XCTAssertGreaterThan(glass.r, glass.b + 0.3)
        XCTAssertLessThan(glass.g, 0.2)
        XCTAssertLessThan(glass.b, 0.2)
    }

    @MainActor
    func testBeerLambertTintsTransmittedLightByAttenuation() throws {
        // A clear-but-green-absorbing medium over a white background must read greenish:
        // the red/blue channels are absorbed more than green over the traversed segment.
        let clear = try centerPixel(transmission: 1, background: Vector3(1, 1, 1))
        let greenGlass = try centerPixel(
            transmission: 1,
            background: Vector3(1, 1, 1),
            attenuationColor: Vector3(0.1, 0.9, 0.1),
            attenuationDistance: 0.25
        )

        XCTAssertGreaterThan(greenGlass.g, greenGlass.r + 0.1)
        XCTAssertGreaterThan(greenGlass.g, greenGlass.b + 0.1)
        XCTAssertLessThan(greenGlass.r, clear.r)
    }

    @MainActor
    func testSubsurfaceAddsTranslucentGlowFromABackLight() throws {
        let plain = try centerPixel(subsurface: 0, subsurfaceColor: Vector3(1, 0.2, 0.2), backLit: true)
        let scattering = try centerPixel(subsurface: 1, subsurfaceColor: Vector3(1, 0.2, 0.2), backLit: true)

        // With the light behind the surface the opaque front face stays dark (N·L <= 0),
        // while subsurface lets light bleed through, tinted by the subsurface colour.
        XCTAssertGreaterThan(luminance(scattering), luminance(plain) + 0.02)
        XCTAssertGreaterThan(scattering.r, scattering.g + 0.05)
        XCTAssertGreaterThan(scattering.r, scattering.b + 0.05)
    }

    // MARK: - Harness

    @MainActor
    private func centerPixel(
        transmission: Float = 0,
        subsurface: Float = 0,
        background: Vector3 = Vector3(1, 0, 0),
        attenuationColor: Vector3 = Vector3(1, 1, 1),
        attenuationDistance: Float = .infinity,
        subsurfaceColor: Vector3 = Vector3(1, 1, 1),
        backLit: Bool = false
    ) throws -> RGB {
        let scene = Scene(environment: SceneEnvironment(
            background: .color(background, colorEncoding: .linear),
            ambientLight: .zero
        ))
        let cameraNode = scene.addCamera(position: Vector3(0, 3, 4), lookAt: .zero, fov: 45, far: 20)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        // Front-lit by default; back-lit places the light under the plane (opposite the camera).
        scene.addLight(
            type: .point,
            color: Vector3(1, 1, 1),
            intensity: 8,
            range: 20,
            position: backLit ? Vector3(0, -3, 0) : Vector3(0, 3, -1)
        )

        let material = BasicMaterial(
            color: Vector3(0.5, 0.5, 0.5),
            colorEncoding: .linear,
            specularStrength: 0,
            roughness: 0.5
        )
        material.transmission = transmission
        material.ior = 1.5
        material.thickness = 0.5
        material.attenuationColor = attenuationColor
        material.attenuationDistance = attenuationDistance
        material.subsurface = subsurface
        material.subsurfaceColor = subsurfaceColor

        scene.addMesh(name: "Preview Surface", mesh: Primitives.plane(width: 4, depth: 4), material: material)

        let snapshot = SceneRenderSnapshot.make(scene: scene, camera: camera)
        let image = referenceRenderer().render(snapshot: snapshot, requestedWidth: 64, requestedHeight: 64)

        let x = image.width / 2
        let y = image.height / 2
        let index = (y * image.width + x) * 4
        return RGB(
            r: Float(image.rgba8Pixels[index]) / 255,
            g: Float(image.rgba8Pixels[index + 1]) / 255,
            b: Float(image.rgba8Pixels[index + 2]) / 255
        )
    }

    private func luminance(_ c: RGB) -> Float {
        0.2126 * c.r + 0.7152 * c.g + 0.0722 * c.b
    }
}

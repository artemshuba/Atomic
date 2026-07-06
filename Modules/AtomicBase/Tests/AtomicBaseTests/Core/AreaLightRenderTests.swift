//
//  AreaLightRenderTests.swift
//  AtomicBaseTests
//
// End-to-end coverage for LTC rect area lights through the forward shader:
//  direction/value assertions on headless renders (an area light brightens the scene, one-sided
//  emission is dark from behind, the two-sided flag restores it, the range window reaches zero)
//  plus collector/snapshot plumbing checks.
//

import XCTest
import CoreGraphics
@testable import AtomicBase

@MainActor
final class AreaLightRenderTests: XCTestCase {

    /// Renders a floor plane under a rect area light hovering above it, pointing down.
    /// `rotation` overrides the light's orientation; `(-.pi / 2, 0, 0)` points the node's forward
    /// axis (-Z at identity) downward at the floor.
    private func renderFloorBrightness(
        lightIntensity: Float,
        rotation: Vector3 = Vector3(-.pi / 2, 0, 0),
        range: Float = 20,
        isTwoSided: Bool = false,
        renderer: MetalRenderer
    ) async throws -> Int {
        let scene = Scene(environment: SceneEnvironment(
            background: .color(Vector3(0, 0, 0)),
            ambientLight: .none))
        let camera = scene.addCamera(position: Vector3(0, 3, 5), lookAt: .zero, fov: 50)
        scene.addLight(
            type: .area,
            intensity: lightIntensity,
            range: range,
            areaWidth: 2,
            areaHeight: 1,
            isTwoSided: isTwoSided,
            position: Vector3(0, 2, 0),
            rotation: rotation
        )
        scene.addMesh(
            name: "Floor",
            mesh: Primitives.plane(width: 8, depth: 8),
            material: BasicMaterial(color: Vector3(0.6, 0.6, 0.6), roughness: 0.5)
        )

        let rendered = await renderer.renderImage(
            scene: scene,
            camera: camera,
            size: CGSize(width: 64, height: 64),
            supersampleFactor: 1)
        let image = try XCTUnwrap(rendered)

        var total = 0
        for i in stride(from: 0, to: image.rgba8Pixels.count, by: 4) {
            total += Int(image.rgba8Pixels[i]) + Int(image.rgba8Pixels[i + 1]) + Int(image.rgba8Pixels[i + 2])
        }
        return total
    }

    func testAreaLightBrightensFloorAndRespectsSidedness() async throws {
        let renderer = try MetalRenderer()
        let dark = try await renderFloorBrightness(lightIntensity: 0, renderer: renderer)
        let lit = try await renderFloorBrightness(lightIntensity: 4, renderer: renderer)
        XCTAssertGreaterThan(lit, dark, "a rect area light facing the floor must brighten it")

        // Flip the rect to face up, away from the floor: one-sided emission must contribute
        // nothing (identity with the zero-intensity render, not merely dimmer).
        let facingAway = try await renderFloorBrightness(
            lightIntensity: 4,
            rotation: Vector3(.pi / 2, 0, 0),
            renderer: renderer
        )
        XCTAssertEqual(facingAway, dark, "one-sided rect facing away must add no light")

        // The two-sided flag restores emission from the back face.
        let twoSided = try await renderFloorBrightness(
            lightIntensity: 4,
            rotation: Vector3(.pi / 2, 0, 0),
            isTwoSided: true,
            renderer: renderer
        )
        XCTAssertGreaterThan(twoSided, dark, "a two-sided rect lights the floor from either face")
    }

    func testAreaLightRangeWindowReachesZero() async throws {
        let renderer = try MetalRenderer()
        let dark = try await renderFloorBrightness(lightIntensity: 0, renderer: renderer)
        // Light hovers 2m above the floor; a 1.5m range cannot reach most of it and the smooth
        // window is zero at/beyond range, so the floor stays black.
        let outOfRange = try await renderFloorBrightness(lightIntensity: 4, range: 1.5, renderer: renderer)
        XCTAssertEqual(outOfRange, dark, "the smooth range window must reach zero at the light's range")
    }

    /// Shadow-map fallback: an `.area` caster is granted a spot-pool slice and its spot-like
    /// projection from the rect center darkens the floor under an occluder (documented
    /// approximation; `.rayTraced` is the accurate path).
    func testAreaLightShadowMapFallbackDarkensOccludedFloor() async throws {
        let renderer = try MetalRenderer()

        func renderWithOccluder(castsShadows: Bool) async throws -> Int {
            let scene = Scene(environment: SceneEnvironment(
                background: .color(Vector3(0, 0, 0)),
                ambientLight: .none))
            let camera = scene.addCamera(position: Vector3(0, 3, 5), lookAt: .zero, fov: 50)
            scene.addLight(
                type: .area,
                intensity: 4,
                range: 20,
                castsShadows: castsShadows,
                areaWidth: 2,
                areaHeight: 1,
                position: Vector3(0, 2.5, 0),
                rotation: Vector3(-.pi / 2, 0, 0)
            )
            scene.addMesh(
                name: "Floor",
                mesh: Primitives.plane(width: 8, depth: 8),
                material: BasicMaterial(color: Vector3(0.6, 0.6, 0.6), roughness: 0.5)
            )
            scene.addMesh(
                name: "Occluder",
                mesh: Primitives.cube(size: 1.2),
                material: BasicMaterial(color: Vector3(0.5, 0.5, 0.5)),
                position: Vector3(0, 1.2, 0)
            )
            let rendered = await renderer.renderImage(
                scene: scene,
                camera: camera,
                size: CGSize(width: 64, height: 64),
                supersampleFactor: 1)
            let image = try XCTUnwrap(rendered)
            var total = 0
            for i in stride(from: 0, to: image.rgba8Pixels.count, by: 4) {
                total += Int(image.rgba8Pixels[i]) + Int(image.rgba8Pixels[i + 1]) + Int(image.rgba8Pixels[i + 2])
            }
            return total
        }

        let unshadowed = try await renderWithOccluder(castsShadows: false)
        let shadowed = try await renderWithOccluder(castsShadows: true)
        XCTAssertGreaterThan(unshadowed, shadowed,
                             "the spot-like fallback projection must darken the floor under the occluder")
    }

    func testCollectorCarriesAreaFieldsAndTangent() throws {
        let scene = Scene()
        let camera = scene.addCamera(position: Vector3(0, 0, 5), lookAt: .zero)
        scene.addLight(
            type: .area,
            intensity: 2,
            areaWidth: 3,
            areaHeight: 2,
            isTwoSided: true,
            position: Vector3(0, 1, 0)
        )
        let cameraComponent = try XCTUnwrap(camera.getComponent(CameraComponent.self))
        let collector = SceneRenderCollector()
        let submission = collector.collect(scene: scene, camera: cameraComponent)

        let light = try XCTUnwrap(submission.lights.first)
        XCTAssertEqual(light.type, .area)
        XCTAssertEqual(light.areaWidth, 3)
        XCTAssertEqual(light.areaHeight, 2)
        XCTAssertTrue(light.isTwoSided)
        // Identity rotation: the node's right axis is +X.
        XCTAssertEqual(light.areaTangent.x, 1, accuracy: 1e-5)
        XCTAssertEqual(light.areaTangent.y, 0, accuracy: 1e-5)
        XCTAssertEqual(light.areaTangent.z, 0, accuracy: 1e-5)
    }
}

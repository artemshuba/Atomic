//
//  ShadowCasterSelectionTests.swift
//  AtomicBaseTests
//
//  Created by Artem Shuba on 17/06/2026.
//

import XCTest
@testable import AtomicBase

/// Pure selection rules shared by the shadow passes: which directional light casts the cascaded
/// shadow, and which point/spot lights are granted a shadow slice within the budget.
@MainActor
final class ShadowCasterSelectionTests: XCTestCase {
    private func light(_ type: LightType, castsShadows: Bool) -> RenderLight {
        RenderLight(type: type, position: .zero, direction: Vector3(0, -1, 0),
                    color: Vector3(1, 1, 1), intensity: 1, range: 10, castsShadows: castsShadows)
    }

    func testRasterForwardAndRealisticPreviewKeepSeparateLightBudgets() {
        XCTAssertEqual(MetalRenderer.maxShaderLights, 8)
        XCTAssertEqual(MetalRenderer.maxRasterForwardLights, 64)
    }

    // MARK: Directional

    func testDirectionalFallsBackToFirstDirectionalWhenNoneOptsIn() {
        let lights = [light(.point, castsShadows: true), light(.directional, castsShadows: false)]
        // No directional opts in → the lone directional still casts (backward compatible).
        XCTAssertEqual(MetalShadowPass.directionalShadowCasterIndex(in: lights), 1)
    }

    func testDirectionalPrefersTheOptedInLight() {
        let lights = [light(.directional, castsShadows: false), light(.directional, castsShadows: true)]
        XCTAssertEqual(MetalShadowPass.directionalShadowCasterIndex(in: lights), 1)
    }

    func testDirectionalNilWhenNoDirectionalLight() {
        let lights = [light(.point, castsShadows: true), light(.spot, castsShadows: true)]
        XCTAssertNil(MetalShadowPass.directionalShadowCasterIndex(in: lights))
    }

    // MARK: Point / spot budget + opt-in

    func testPointCasterSelectionHonorsCastsShadowsAndOrder() {
        let lights = [
            light(.point, castsShadows: false), // excluded — opted out
            light(.directional, castsShadows: true), // excluded — wrong type
            light(.point, castsShadows: true), // index 2
            light(.point, castsShadows: true)  // index 3
        ]
        XCTAssertEqual(MetalRenderer.shadowCasterIndices(ofType: .point, in: lights, limit: 4), [2, 3])
    }

    func testSpotCasterSelectionRespectsBudget() {
        let lights = (0..<6).map { _ in light(.spot, castsShadows: true) }
        XCTAssertEqual(MetalRenderer.shadowCasterIndices(ofType: .spot, in: lights, limit: 4), [0, 1, 2, 3])
    }

    func testCasterSelectionExcludesOtherTypes() {
        let lights = [light(.spot, castsShadows: true), light(.point, castsShadows: true)]
        XCTAssertEqual(MetalRenderer.shadowCasterIndices(ofType: .spot, in: lights, limit: 4), [0])
        XCTAssertEqual(MetalRenderer.shadowCasterIndices(ofType: .point, in: lights, limit: 4), [1])
    }

    // MARK: Submission carries spot data

    func testSubmissionCarriesSpotConeAndShadowFlag() throws {
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 5), lookAt: Vector3(0, 0, 0))
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        scene.addLight(name: "Spot", type: .spot, intensity: 2, range: 8, castsShadows: true,
                       innerConeAngle: 0.3, outerConeAngle: 0.5, position: Vector3(0, 3, 0))

        let submission = SceneRenderCollector().collect(scene: scene, camera: camera)
        let spot = try XCTUnwrap(submission.lights.first)
        XCTAssertEqual(spot.type, .spot)
        XCTAssertTrue(spot.castsShadows)
        XCTAssertEqual(spot.innerConeAngle, 0.3, accuracy: 0.0001)
        XCTAssertEqual(spot.outerConeAngle, 0.5, accuracy: 0.0001)
    }
}

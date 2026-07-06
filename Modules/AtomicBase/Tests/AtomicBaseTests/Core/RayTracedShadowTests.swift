//
//  RayTracedShadowTests.swift
//  AtomicBaseTests
//
// Ray-traced shadows: public API defaults, settings
//  sanitization, per-light technique/angular-radius plumbing, GPU light packing, and the per-frame
//  RT-shadow plan (layer assignment, local budget, and the documented shadow-map fallback).
//

import XCTest
import simd
@testable import AtomicBase

@MainActor
final class RayTracedShadowTests: XCTestCase {

    // MARK: - Public API defaults & sanitization

    func testShadowSettingsDefaultAllowsRayTracedButLightsOptIn() {
        let settings = RendererShadowSettings()
        // Master enable is on by default (device-gated at runtime), but no light traces until it opts in.
        XCTAssertTrue(settings.allowsRayTracedShadows)
        XCTAssertEqual(settings.rayTracedShadowSamplesPerLight, 2)
        XCTAssertTrue(settings.rayTracedShadowDenoise)
    }

    func testShadowSettingsClampRayTracedSampleBudget() {
        XCTAssertEqual(RendererShadowSettings(rayTracedShadowSamplesPerLight: 0).rayTracedShadowSamplesPerLight, 1)
        XCTAssertEqual(RendererShadowSettings(rayTracedShadowSamplesPerLight: 99).rayTracedShadowSamplesPerLight, 8)
        XCTAssertEqual(RendererShadowSettings(rayTracedShadowSamplesPerLight: 4).rayTracedShadowSamplesPerLight, 4)
        // sanitized() round-trips the RT fields.
        let s = RendererShadowSettings(allowsRayTracedShadows: false, rayTracedShadowSamplesPerLight: 3, rayTracedShadowDenoise: false).sanitized()
        XCTAssertFalse(s.allowsRayTracedShadows)
        XCTAssertEqual(s.rayTracedShadowSamplesPerLight, 3)
        XCTAssertFalse(s.rayTracedShadowDenoise)
    }

    func testLightComponentDefaultsToShadowMapTechnique() {
        let light = LightComponent(type: .directional)
        XCTAssertEqual(light.shadowTechnique, .shadowMap)
        XCTAssertEqual(light.angularRadius, 0)
        // Negative angular radius is clamped to zero.
        let clamped = LightComponent(type: .directional, angularRadius: -1)
        XCTAssertEqual(clamped.angularRadius, 0)
    }

    func testRenderLightCarriesTechniqueAndAngularRadius() {
        let light = RenderLight(
            type: .directional, position: .zero, direction: Vector3(0, -1, 0),
            color: Vector3(1, 1, 1), intensity: 1, range: 10,
            shadowTechnique: .rayTraced, angularRadius: 0.03
        )
        XCTAssertEqual(light.shadowTechnique, .rayTraced)
        XCTAssertEqual(light.angularRadius, 0.03, accuracy: 1e-6)
    }

    // MARK: - GPU light packing

    func testGPULightDefaultRTShadowLayerIsMinusOne() {
        // A light with no RT mask keeps rtShadowData.x = -1, so the forward shader takes the shadow-map
        // branch — the byte-identical-when-off guarantee at the per-light level.
        XCTAssertEqual(GPULight.empty.rtShadowData.x, -1)
    }

    func testGPURTShadowLightPacksDirectionAndLayer() {
        // Directional entry stores the unit direction toward the light and its layer index.
        let plan = makeRenderer()?.planRayTracedShadows(
            lights: [directionalRTLight(direction: Vector3(0, -1, 0), angularRadius: 0.05)],
            settings: RendererShadowSettings()
        )
        guard let plan, plan.isActive else {
            // No device / no RT support: nothing to assert beyond the inactive fallback.
            return
        }
        XCTAssertEqual(plan.lights.count, 1)
        let entry = plan.lights[0]
        XCTAssertEqual(entry.positionOrDirectionAndType.w, 1) // directional
        // Direction toward the light is the negated travel direction (0,-1,0) -> (0,1,0).
        XCTAssertEqual(entry.positionOrDirectionAndType.y, 1, accuracy: 1e-5)
        XCTAssertEqual(entry.params.x, 0.05, accuracy: 1e-5) // angular radius
        XCTAssertEqual(entry.params.z, 0)                    // mask layer 0
        XCTAssertEqual(plan.layerForLightIndex[0], 0)
    }

    func testGPURTShadowLightPacksAreaRectBasisAndExtents() {
        // Area entry stores the rect center, its in-plane basis, and half-extents so the trace
        // kernel can sample shadow-ray targets across the rect (type 3).
        let plan = makeRenderer()?.planRayTracedShadows(
            lights: [RenderLight(
                type: .area, position: Vector3(0, 2, 0), direction: Vector3(0, -1, 0),
                color: Vector3(1, 1, 1), intensity: 1, range: 10, castsShadows: true,
                shadowTechnique: .rayTraced,
                areaWidth: 2, areaHeight: 1, areaTangent: Vector3(1, 0, 0)
            )],
            settings: RendererShadowSettings()
        )
        guard let plan, plan.isActive else { return }
        XCTAssertEqual(plan.lights.count, 1)
        let entry = plan.lights[0]
        XCTAssertEqual(entry.positionOrDirectionAndType.w, 3) // area rect
        XCTAssertEqual(entry.positionOrDirectionAndType.y, 2, accuracy: 1e-5) // center
        XCTAssertEqual(entry.areaTangentAndHalfWidth.x, 1, accuracy: 1e-5)    // tangent +X
        XCTAssertEqual(entry.areaTangentAndHalfWidth.w, 1, accuracy: 1e-5)    // half-width
        // bitangent = cross(tangent (1,0,0), forward (0,-1,0)) = (0,0,-1)
        XCTAssertEqual(entry.areaBitangentAndHalfHeight.z, -1, accuracy: 1e-5)
        XCTAssertEqual(entry.areaBitangentAndHalfHeight.w, 0.5, accuracy: 1e-5) // half-height
        XCTAssertEqual(plan.layerForLightIndex[0], 0)
    }

    // MARK: - Plan: activation & fallback

    func testPlanIsInactiveWhenMasterEnableOff() throws {
        let renderer = try requireRenderer()
        let plan = renderer.planRayTracedShadows(
            lights: [directionalRTLight()],
            settings: RendererShadowSettings(allowsRayTracedShadows: false)
        )
        XCTAssertFalse(plan.isActive)
        XCTAssertTrue(plan.layerForLightIndex.isEmpty)
    }

    func testPlanIgnoresShadowMapLightsAndNonCasters() throws {
        let renderer = try requireRenderer()
        guard renderer.device.supportsRaytracing else { throw XCTSkip("No hardware ray tracing") }
        let lights = [
            // shadow-map directional (not RT) — must keep the map path.
            RenderLight(type: .directional, position: .zero, direction: Vector3(0, -1, 0),
                        color: Vector3(1, 1, 1), intensity: 1, range: 10, castsShadows: true,
                        shadowTechnique: .shadowMap),
            // RT-flagged but not a shadow caster — must not trace.
            RenderLight(type: .point, position: Vector3(1, 2, 0), direction: .zero,
                        color: Vector3(1, 1, 1), intensity: 1, range: 8, castsShadows: false,
                        shadowTechnique: .rayTraced),
            // RT directional caster — the only one that should get a layer.
            directionalRTLight()
        ]
        let plan = renderer.planRayTracedShadows(lights: lights, settings: RendererShadowSettings())
        XCTAssertTrue(plan.isActive)
        XCTAssertEqual(plan.lights.count, 1)
        XCTAssertEqual(plan.layerForLightIndex[0], -1) // shadow-map light: no layer
        XCTAssertEqual(plan.layerForLightIndex[1], -1) // non-caster: no layer
        XCTAssertEqual(plan.layerForLightIndex[2], 0)  // RT directional: layer 0
    }

    func testPlanCapsLocalLightsAtBudget() throws {
        let renderer = try requireRenderer()
        guard renderer.device.supportsRaytracing else { throw XCTSkip("No hardware ray tracing") }
        let budget = RendererShadowSettings.maxRayTracedShadowLights
        var lights: [RenderLight] = [directionalRTLight()]
        for i in 0..<(budget + 3) {
            lights.append(RenderLight(
                type: .point, position: Vector3(Float(i), 2, 0), direction: .zero,
                color: Vector3(1, 1, 1), intensity: 1, range: 8, sourceRadius: 0.2,
                castsShadows: true, shadowTechnique: .rayTraced))
        }
        let plan = renderer.planRayTracedShadows(lights: lights, settings: RendererShadowSettings())
        // Directional (1) + exactly `budget` locals get layers; the rest fall back to shadow maps.
        XCTAssertEqual(plan.lights.count, 1 + budget)
        let assigned = plan.layerForLightIndex.filter { $0 >= 0 }.count
        XCTAssertEqual(assigned, 1 + budget)
        // Layers are unique and contiguous from 0.
        XCTAssertEqual(Set(plan.lights.map { Int($0.params.z) }), Set(0..<(1 + budget)))
    }

    // MARK: - Helpers

    private func directionalRTLight(direction: Vector3 = Vector3(0, -1, 0), angularRadius: Float = 0.02) -> RenderLight {
        RenderLight(type: .directional, position: .zero, direction: direction,
                    color: Vector3(1, 1, 1), intensity: 1, range: 10, castsShadows: true,
                    shadowTechnique: .rayTraced, angularRadius: angularRadius)
    }

    @MainActor
    private func makeRenderer() -> MetalRenderer? {
        guard MTLCreateSystemDefaultDevice() != nil else { return nil }
        return try? MetalRenderer()
    }

    @MainActor
    private func requireRenderer() throws -> MetalRenderer {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Metal device unavailable") }
        return try MetalRenderer()
    }
}

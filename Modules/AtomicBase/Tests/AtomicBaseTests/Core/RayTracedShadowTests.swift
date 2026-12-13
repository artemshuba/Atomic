//
//  RayTracedShadowTests.swift
//  AtomicBaseTests
//
// Ray-traced shadows: public API defaults, settings
//  sanitization, per-light technique/angular-radius plumbing, GPU light packing, and the per-frame
//  RT-shadow plan (layer assignment, local budget, and the documented shadow-map fallback).
//

import CoreGraphics
import XCTest
import simd
@testable import AtomicBase

@MainActor
final class RayTracedShadowTests: XCTestCase {
    /// The square image of ``testCachedPenumbraComesOutSmooth()``, in pixels.
    private static let penumbraImageSize = 128
    /// A step between neighbouring pixels larger than this is an edge of the box, not noise, out of 255.
    private static let penumbraEdgeStep: Double = 20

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

    func testLightComponentDefaultsToTheInheritedTechnique() {
        let light = LightComponent(type: .directional)
        // New lights follow the scene-wide technique; with the scene default that is shadow maps.
        XCTAssertEqual(light.shadowTechnique, .inherit)
        XCTAssertEqual(light.shadowTechnique.resolved(sceneWide: RendererShadowSettings().technique), .shadowMap)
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

    /// The plan bounds the whole mask, directional lights included: the denoise kernel filters at
    /// most `maxMaskLayers`, so a layer above it would reach the forward pass unwritten.
    func testPlanBoundsTotalMaskLayersIncludingDirectionals() throws {
        let renderer = try requireRenderer()
        guard renderer.device.supportsRaytracing else { throw XCTSkip("No hardware ray tracing") }
        let budget = RendererShadowSettings.maxRayTracedShadowLights
        var lights: [RenderLight] = [directionalRTLight(), directionalRTLight(direction: Vector3(1, -1, 0))]
        for i in 0..<budget {
            lights.append(RenderLight(
                type: .point, position: Vector3(Float(i), 2, 0), direction: .zero,
                color: Vector3(1, 1, 1), intensity: 1, range: 8, sourceRadius: 0.2,
                castsShadows: true, shadowTechnique: .rayTraced))
        }
        let plan = renderer.planRayTracedShadows(lights: lights, settings: RendererShadowSettings())
        XCTAssertEqual(RasterRTShadowPlan.maxMaskLayers, budget + 1)
        XCTAssertEqual(plan.lights.count, RasterRTShadowPlan.maxMaskLayers)
        XCTAssertEqual(Set(plan.lights.map { Int($0.params.z) }), Set(0..<RasterRTShadowPlan.maxMaskLayers))
        // Both directionals and the first local lights get layers in submission order; the last
        // local light is the one past the bound and keeps its shadow map.
        XCTAssertEqual(plan.layerForLightIndex, [0, 1, 2, 3, 4, -1])
    }

    /// A full-depth mask (one directional + the whole local budget) must shade identically with the
    /// denoise on and off when nothing occludes. The denoise once wrote only four layers, so the light
    /// on the fifth read an unwritten layer and dropped out (the sun alone: 27 684 vs 4 661 208 summed
    /// 8-bit RGB) with the default settings.
    func testFullDepthMaskRendersEveryLayerWithDenoise() async throws {
        let device = MTLCreateSystemDefaultDevice()
        guard let device else { throw XCTSkip("Metal device unavailable") }
        guard device.supportsRaytracing else { throw XCTSkip("No hardware ray tracing") }

        func render(denoise: Bool) async throws -> Int {
            let renderer = try MetalRenderer()
            renderer.shadowSettings = RendererShadowSettings(rayTracedShadowDenoise: denoise)
            let scene = Scene(environment: SceneEnvironment(background: .color(Vector3(0, 0, 0)), ambientLight: .none))
            let camera = scene.addCamera(position: Vector3(0, 3.5, 6), lookAt: Vector3(0, 0.3, 0), fov: 55)
            scene.addMesh(name: "Ground", mesh: Primitives.plane(width: 12, depth: 12),
                          material: BasicMaterial(color: Vector3(0.7, 0.7, 0.7)))
            // Every light contributes visibly, so whichever one the collector's ordering puts on the
            // last layer, losing that layer changes the image.
            scene.addLight(type: .directional, intensity: 3, castsShadows: true, shadowTechnique: .rayTraced,
                           rotation: Vector3(-0.9, 0.6, 0))
            for position in [Vector3(-2, 2, -1), Vector3(2, 2, -1), Vector3(-2, 2, 2), Vector3(2, 2, 2)] {
                scene.addLight(type: .point, intensity: 1, range: 25, castsShadows: true,
                               shadowTechnique: .rayTraced, position: position)
            }
            let rendered = await renderer.renderImage(
                scene: scene, camera: camera, size: CGSize(width: 96, height: 96), supersampleFactor: 1)
            let image = try XCTUnwrap(rendered)
            var total = 0
            for i in stride(from: 0, to: image.rgba8Pixels.count, by: 4) {
                total += Int(image.rgba8Pixels[i]) + Int(image.rgba8Pixels[i + 1]) + Int(image.rgba8Pixels[i + 2])
            }
            return total
        }

        let undenoised = try await render(denoise: false)
        let denoised = try await render(denoise: true)
        XCTAssertGreaterThan(undenoised, 1_000_000, "the fixture must be lit")
        XCTAssertLessThanOrEqual(
            abs(denoised - undenoised), undenoised / 1000,
            "with no occluder every layer reads fully lit, so the denoise must not change the image "
                + "(denoised \(denoised), undenoised \(undenoised))")
    }

    func testLampStillShadowsReceiversInsideItsRange() async throws {
        guard MTLCreateSystemDefaultDevice()?.supportsRaytracing == true else { throw XCTSkip("No hardware RT") }
        let renderer = try MetalRenderer()
        renderer.shadowSettings.rayTracedShadowDenoise = false
        let scene = Scene(environment: SceneEnvironment(background: .color(.zero), ambientLight: .none))
        let camera = scene.addCamera(position: Vector3(0, 2, 4), lookAt: .zero, fov: 50)
        let white = BasicMaterial(color: Vector3(0.7, 0.7, 0.7))
        scene.addMesh(name: "Ground", mesh: Primitives.plane(width: 6, depth: 6).withLightmapCharts(),
                      material: white)
        let box = scene.addMesh(name: "Box", mesh: Primitives.cube(size: 1), material: white,
                                position: Vector3(0, 1.3, 0))
        box.getComponent(MeshComponent.self)?.isShadowOnly = true
        scene.addLight(type: .point, intensity: 30, range: 5, castsShadows: true,
                       shadowTechnique: .rayTraced, position: Vector3(0, 3, 0))
        func center() async throws -> Int {
            let frame = await renderer.renderImage(scene: scene, camera: camera,
                                                   size: CGSize(width: 96, height: 96), supersampleFactor: 1)
            return Int(try XCTUnwrap(frame).rgba8Pixels[(48 * 96 + 48) * 4])
        }
        for cached in [false, true] {
            renderer.shadowSettings.cachesRayTracedShadowsOnSurfaces = cached
            box.position.x = 0
            let dark = try await center()
            box.position.x = 2
            let lit = try await center()
            XCTAssertGreaterThan(lit, 50)
            XCTAssertLessThan(dark, lit / 3)
        }
    }

    func testSurfaceCacheFollowsBlockersAndLightsButIgnoresTheCamera() async throws {
        guard MTLCreateSystemDefaultDevice()?.supportsRaytracing == true else { throw XCTSkip("No hardware RT") }
        let renderer = try MetalRenderer()
        XCTAssertFalse(renderer.shadowSettings.cachesRayTracedShadowsOnSurfaces)
        renderer.shadowSettings.cachesRayTracedShadowsOnSurfaces = true
        let scene = Scene(environment: SceneEnvironment(background: .color(.zero), ambientLight: .none))
        let camera = scene.addCamera(position: Vector3(0, 3.5, 6), lookAt: Vector3(0, 0.3, 0), fov: 55)
        let white = BasicMaterial(color: Vector3(0.7, 0.7, 0.7))
        scene.addMesh(name: "Ground", mesh: Primitives.plane(width: 6, depth: 6).withLightmapCharts(),
                      material: white)
        let box = scene.addMesh(name: "Box", mesh: Primitives.cube(size: 1), material: white,
                                position: Vector3(0, 0.5, 0))
        scene.addLight(type: .directional, intensity: 3, castsShadows: true, shadowTechnique: .rayTraced,
                       rotation: Vector3(-0.9, 0.6, 0))
        let lamp = scene.addLight(type: .point, intensity: 2, range: 5, castsShadows: true,
                                  shadowTechnique: .rayTraced, position: Vector3(0, 2, 1))
        func bakeCount() async throws -> Int {
            let frame = await renderer.renderImage(scene: scene, camera: camera,
                                                   size: CGSize(width: 96, height: 96), supersampleFactor: 1)
            XCTAssertNotNil(frame)
            return try XCTUnwrap(renderer.rtShadowPass?.surfaceCache.totalBakedLayers)
        }
        let initial = try await bakeCount()
        XCTAssertEqual(initial, 2)
        camera.position.x += 0.5
        let turned = try await bakeCount()
        XCTAssertEqual(turned, initial)
        lamp.position.x += 1
        let movedLamp = try await bakeCount()
        XCTAssertEqual(movedLamp, initial + 1)
        box.position.z += 1
        let movedCaster = try await bakeCount()
        XCTAssertEqual(movedCaster, movedLamp + 2)
    }

    // MARK: - Scene-wide technique

    /// `.inherit` resolves to ``RendererShadowSettings/technique`` when the scene is collected, so
    /// switching the scene-wide technique reaches every inheriting light, while a pinned light keeps
    /// its own choice. No renderer consumer ever sees `.inherit`.
    func testInheritingLightsFollowTheSceneWideTechniqueAndPinnedLightsDoNot() throws {
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 2, 6), lookAt: .zero)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        scene.addLight(name: "Inheriting", type: .directional, castsShadows: true, rotation: Vector3(-1, 0.3, 0))
        scene.addLight(name: "PinnedMap", type: .point, castsShadows: true, shadowTechnique: .shadowMap, position: Vector3(1, 2, 0))
        scene.addLight(name: "PinnedRT", type: .spot, castsShadows: true, shadowTechnique: .rayTraced, position: Vector3(-1, 2, 0), rotation: Vector3(-1.2, 0, 0))
        scene.addMesh(name: "Floor", mesh: Primitives.plane(width: 10, depth: 10))

        // Collected lights are ordered by importance, not insertion, so key them by type.
        func technique(_ type: LightType) throws -> LightShadowTechnique {
            let submission = SceneRenderSnapshot.make(scene: scene, camera: camera)
            XCTAssertFalse(submission.lights.contains { $0.shadowTechnique == .inherit })
            return try XCTUnwrap(submission.lights.first { $0.type == type }).shadowTechnique
        }

        XCTAssertEqual(try technique(.directional), .shadowMap, "scene default: the inheriting light renders with shadow maps")
        XCTAssertEqual(try technique(.point), .shadowMap)
        XCTAssertEqual(try technique(.spot), .rayTraced)

        scene.renderSettings.shadow.technique = .rayTraced
        XCTAssertEqual(try technique(.directional), .rayTraced, "the inheriting light follows the scene")
        XCTAssertEqual(try technique(.point), .shadowMap, "a pinned light does not")
        XCTAssertEqual(try technique(.spot), .rayTraced)
    }

    /// The scene-wide field can never itself be `.inherit`: sanitized to shadow maps.
    func testSceneWideTechniqueRejectsInherit() {
        XCTAssertEqual(RendererShadowSettings(technique: .inherit).technique, .shadowMap)
        var settings = RendererShadowSettings()
        settings.technique = .rayTraced
        XCTAssertEqual(settings.sanitized().technique, .rayTraced)
    }

    // MARK: - Renderer-level technique override

    func testShadowTechniqueOverrideDefaultsToNilAndLeavesSubmissionUnchanged() throws {
        let renderer = try requireRenderer()
        XCTAssertNil(renderer.shadowTechniqueOverride)

        var submission = try mixedTechniqueSubmission()
        let authored = submission.lights.map(\.shadowTechnique)
        renderer.applyShadowTechniqueOverride(to: &submission)
        // No override: every authored technique survives, so the frame stays byte-identical.
        XCTAssertEqual(submission.lights.map(\.shadowTechnique), authored)
    }

    func testShadowTechniqueOverrideForcesRayTracedOnCastersOnly() throws {
        let renderer = try requireRenderer()
        renderer.shadowTechniqueOverride = .rayTraced

        var submission = try mixedTechniqueSubmission()
        renderer.applyShadowTechniqueOverride(to: &submission)
        for light in submission.lights {
            if light.castsShadows {
                XCTAssertEqual(light.shadowTechnique, .rayTraced)
            } else {
                // A non-caster never traces, so forcing it would only consume RT budget.
                XCTAssertEqual(light.shadowTechnique, .shadowMap)
            }
        }
    }

    func testShadowTechniqueOverrideMakesAnAuthoredShadowMapSceneTrace() throws {
        let renderer = try requireRenderer()
        guard renderer.device.supportsRaytracing else { throw XCTSkip("No hardware ray tracing") }
        var submission = try shadowMapOnlySubmission()
        // Authored as shadow maps: no RT layers.
        XCTAssertFalse(renderer.planRayTracedShadows(
            lights: submission.lights, settings: RendererShadowSettings()).isActive)

        renderer.shadowTechniqueOverride = .rayTraced
        renderer.applyShadowTechniqueOverride(to: &submission)
        let plan = renderer.planRayTracedShadows(lights: submission.lights, settings: RendererShadowSettings())
        XCTAssertTrue(plan.isActive)
        XCTAssertEqual(plan.layerForLightIndex.filter { $0 >= 0 }.count, 1)
    }

    func testShadowTechniqueOverrideCanForceAnAuthoredRayTracedSceneBackToMaps() throws {
        let renderer = try requireRenderer()
        guard renderer.device.supportsRaytracing else { throw XCTSkip("No hardware ray tracing") }
        var submission = try rayTracedOnlySubmission()
        XCTAssertTrue(renderer.planRayTracedShadows(
            lights: submission.lights, settings: RendererShadowSettings()).isActive)

        renderer.shadowTechniqueOverride = .shadowMap
        renderer.applyShadowTechniqueOverride(to: &submission)
        // The other half of the comparison: an RT-authored scene rendered entirely with maps.
        XCTAssertFalse(renderer.planRayTracedShadows(
            lights: submission.lights, settings: RendererShadowSettings()).isActive)
    }

    /// A lamp's wide penumbra, traced once into the atlas, comes out smooth: no grain inside it, no dots at its
    /// umbra's rim. The screen path's TAA and denoiser hide its few rays; the atlas keeps what it traced.
    func testCachedPenumbraComesOutSmooth() async throws {
        guard MTLCreateSystemDefaultDevice()?.supportsRaytracing == true else { throw XCTSkip("No hardware RT") }
        let size = Self.penumbraImageSize
        let scene = Scene(environment: SceneEnvironment(background: .color(.zero),
                                                        ambientLight: .color(Vector3(0.02, 0.02, 0.02))))
        let camera = scene.addCamera(position: Vector3(0.3, 3.6, 0.01), lookAt: Vector3(0.3, 0, 0), fov: 60)
        let white = BasicMaterial(color: Vector3(0.8, 0.8, 0.8))
        scene.addMesh(name: "Floor", mesh: Primitives.plane(width: 6, depth: 6).withLightmapCharts(), material: white)
        let box = scene.addMesh(name: "Box", mesh: Primitives.cube(size: 1), material: white,
                                position: Vector3(0.6, 0.4, 0), scale: Vector3(0.9, 0.8, 2))
        box.getComponent(MeshComponent.self)?.isShadowOnly = true
        scene.addLight(type: .point, intensity: 20, range: 8, sourceRadius: 0.25, castsShadows: true,
                       shadowTechnique: .rayTraced, position: Vector3(1.8, 1.6, 0))
        let renderer = try MetalRenderer()
        renderer.shadowSettings.cachesRayTracedShadowsOnSurfaces = true

        var pixels = [UInt8]()
        for _ in 0..<2 {
            let frame = await renderer.renderImage(scene: scene, camera: camera,
                                                   size: CGSize(width: size, height: size), supersampleFactor: 1)
            pixels = try XCTUnwrap(frame).rgba8Pixels
        }

        // How far each pixel of the floor strays from its four neighbours' mean, leaving out the box's own edges.
        var stray = 0.0
        var count = 0
        for y in 4..<(size - 4) {
            for x in 4..<(size - 4) {
                func green(_ x: Int, _ y: Int) -> Double { Double(pixels[(y * size + x) * 4 + 1]) }
                let mean = (green(x - 1, y) + green(x + 1, y) + green(x, y - 1) + green(x, y + 1)) / 4
                let difference = abs(green(x, y) - mean)
                guard difference < Self.penumbraEdgeStep else { continue }
                stray += difference
                count += 1
            }
        }
        XCTAssertLessThan(stray / Double(max(count, 1)), 0.8, "The penumbra is grainy")
    }

    // MARK: - Helpers

    /// One shadow-mapped caster, one ray-traced caster, and one non-casting light flagged `.shadowMap`.
    private func mixedTechniqueSubmission() throws -> SceneRenderSubmission {
        try collectSubmission { scene in
            _ = scene.addLight(name: "Mapped", type: .spot, castsShadows: true,
                               shadowTechnique: .shadowMap, position: Vector3(0, 3, 0))
            _ = scene.addLight(name: "Traced", type: .directional, castsShadows: true,
                               shadowTechnique: .rayTraced, position: Vector3(0, 4, 0))
            _ = scene.addLight(name: "Fill", type: .point, castsShadows: false,
                               shadowTechnique: .shadowMap, position: Vector3(2, 1, 0))
        }
    }

    private func shadowMapOnlySubmission() throws -> SceneRenderSubmission {
        try collectSubmission { scene in
            _ = scene.addLight(name: "Key", type: .directional, castsShadows: true,
                               shadowTechnique: .shadowMap, position: Vector3(0, 4, 0))
        }
    }

    private func rayTracedOnlySubmission() throws -> SceneRenderSubmission {
        try collectSubmission { scene in
            _ = scene.addLight(name: "Key", type: .directional, castsShadows: true,
                               shadowTechnique: .rayTraced, position: Vector3(0, 4, 0))
        }
    }

    private func collectSubmission(_ build: (Scene) -> Void) throws -> SceneRenderSubmission {
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 5), lookAt: .zero)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        build(scene)
        return SceneRenderCollector().collect(scene: scene, camera: camera)
    }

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

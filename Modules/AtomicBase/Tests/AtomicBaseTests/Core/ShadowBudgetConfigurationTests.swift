//
//  ShadowBudgetConfigurationTests.swift
//  AtomicBaseTests
//
//  Created on 02/07/2026.
//

import CoreGraphics
import XCTest
@testable import AtomicBase

/// Configurable local-light shadow budgets (`RendererShadowSettings.maxPointShadowLights` /
/// `.maxSpotShadowLights` as init-time instance settings): sanitization, slot assignment at a
/// non-default budget (mirroring `ShadowCasterSelectionTests` above the default 4), init-time
/// pinning on the renderer, preset carry-over, and end-to-end active-caster counts.
@MainActor
final class ShadowBudgetConfigurationTests: XCTestCase {
    /// Dummy identity objects standing in for light nodes.
    private final class LightIdentity {}

    private func light(
        _ type: LightType,
        castsShadows: Bool = true,
        intensity: Float = 1,
        id: LightIdentity? = nil
    ) -> RenderLight {
        RenderLight(type: type, position: .zero, direction: Vector3(0, -1, 0),
                    color: Vector3(1, 1, 1), intensity: intensity, range: 10,
                    castsShadows: castsShadows, nodeID: id.map(ObjectIdentifier.init))
    }

    /// The slice granted to the light at `lightIndex`, or nil when it got none.
    private func slice(of lightIndex: Int, in assignments: [(lightIndex: Int, slice: Int)]) -> Int? {
        assignments.first(where: { $0.lightIndex == lightIndex })?.slice
    }

    // MARK: - Settings sanitization

    /// The unconfigured budgets equal the public static defaults, so existing hosts (and hosts that
    /// read the statics to clamp caster counts) see unchanged behavior.
    func testDefaultBudgetsMatchPublicConstants() {
        let settings = RendererShadowSettings()
        XCTAssertEqual(settings.maxPointShadowLights, RendererShadowSettings.maxPointShadowLights)
        XCTAssertEqual(settings.maxSpotShadowLights, RendererShadowSettings.maxSpotShadowLights)
        XCTAssertEqual(RendererShadowSettings.maxPointShadowLights, 4)
        XCTAssertEqual(RendererShadowSettings.maxSpotShadowLights, 4)
        XCTAssertEqual(settings.sanitized(), settings)
    }

    /// Budgets clamp to `1...16` (point) and `1...4` (spot — the shader ABI fixes 4 spot matrices),
    /// so a bad host value can neither disable shadows nor allocate unbounded GPU memory.
    func testBudgetsClampToValidRanges() {
        XCTAssertEqual(RendererShadowSettings(maxPointShadowLights: 0).maxPointShadowLights, 1)
        XCTAssertEqual(RendererShadowSettings(maxPointShadowLights: 100).maxPointShadowLights, 16)
        XCTAssertEqual(RendererShadowSettings(maxPointShadowLights: 12).maxPointShadowLights, 12)
        XCTAssertEqual(RendererShadowSettings(maxSpotShadowLights: 0).maxSpotShadowLights, 1)
        XCTAssertEqual(RendererShadowSettings(maxSpotShadowLights: 100).maxSpotShadowLights, 4)
        XCTAssertEqual(RendererShadowSettings(maxSpotShadowLights: 3).maxSpotShadowLights, 3)

        // sanitized() carries the budgets (they survive settings round-trips).
        let settings = RendererShadowSettings(maxPointShadowLights: 9, maxSpotShadowLights: 2)
        XCTAssertEqual(settings.sanitized().maxPointShadowLights, 9)
        XCTAssertEqual(settings.sanitized().maxSpotShadowLights, 2)
    }

    // MARK: - Slot assignment at a non-default budget

    /// A 12-slot assigner grants all 12 slices to distinct casters — the a host app case of
    /// 8–12 shadowed interior point lights actually shadows them all within budget.
    func testTwelveSlotAssignerGrantsTwelveDistinctSlices() {
        var assigner = MetalShadowSlotAssigner(slotCount: 12)
        let lights = (0..<12).map { _ in light(.point) }
        let assignments = assigner.assign(ofType: .point, in: lights, cameraPosition: .zero)
        XCTAssertEqual(assignments.map(\.lightIndex).sorted(), Array(0..<12))
        XCTAssertEqual(assignments.map(\.slice).sorted(), Array(0..<12))
    }

    /// Oversubscribed beyond a non-default budget, the strongest candidates win — same selection
    /// rule as the default budget, just with more slices.
    func testOversubscribedNonDefaultBudgetGrantsStrongestCandidates() {
        var assigner = MetalShadowSlotAssigner(slotCount: 8)
        // Intensities 1...10 at equal distance: the 8 strongest are indices 2...9.
        let lights = (0..<10).map { light(.point, intensity: Float($0 + 1)) }
        let assignments = assigner.assign(ofType: .point, in: lights, cameraPosition: .zero)
        XCTAssertEqual(assignments.map(\.lightIndex).sorted(), Array(2..<10))
    }

    /// Sticky ownership holds above the default budget: slices 4+ keep their owner under light-list
    /// reorder exactly like slices 0...3 (mirrors `testOwnersKeepTheirSliceWhenLightOrderChanges`).
    func testOwnersKeepTheirSliceUnderReorderAtNonDefaultBudget() throws {
        var assigner = MetalShadowSlotAssigner(slotCount: 8)
        let ids = (0..<8).map { _ in LightIdentity() }
        let first = (0..<8).map { light(.point, intensity: Float(8 - $0), id: ids[$0]) }
        let initial = assigner.assign(ofType: .point, in: first, cameraPosition: .zero)
        let initialSlices = try (0..<8).map { try XCTUnwrap(slice(of: $0, in: initial)) }

        // Reversed submission order: every owner must keep its slice so the point pass's
        // static-shadow cube cache stays valid at the larger budget too.
        let reversed = (0..<8).reversed().map { light(.point, intensity: Float(8 - $0), id: ids[$0]) }
        let next = assigner.assign(ofType: .point, in: reversed, cameraPosition: .zero)
        for (originalIndex, id) in ids.enumerated() {
            let reversedIndex = try XCTUnwrap(reversed.firstIndex(where: { $0.nodeID == ObjectIdentifier(id) }))
            XCTAssertEqual(slice(of: reversedIndex, in: next), initialSlices[originalIndex],
                           "owner \(originalIndex) must keep its slice after reorder")
        }
    }

    /// Takeover hysteresis applies at a non-default budget: a boundary candidate below the ratio
    /// does not evict the weakest of 8 owners; one above it does.
    func testTakeoverHysteresisAtNonDefaultBudget() throws {
        var assigner = MetalShadowSlotAssigner(slotCount: 8)
        let ids = (0..<8).map { _ in LightIdentity() }
        let owners = (0..<8).map { light(.point, intensity: Float($0 + 2), id: ids[$0]) }
        let initial = assigner.assign(ofType: .point, in: owners, cameraPosition: .zero)
        XCTAssertEqual(initial.count, 8)
        let weakestSlice = try XCTUnwrap(slice(of: 0, in: initial))

        let below = LightIdentity()
        let belowRatio = assigner.assign(
            ofType: .point,
            in: owners + [light(.point, intensity: 2 * MetalShadowSlotAssigner.takeoverRatio * 0.9, id: below)],
            cameraPosition: .zero
        )
        XCTAssertNil(slice(of: 8, in: belowRatio), "a near-equal challenger must not evict an owner")

        let above = LightIdentity()
        let aboveRatio = assigner.assign(
            ofType: .point,
            in: owners + [light(.point, intensity: 2 * MetalShadowSlotAssigner.takeoverRatio * 1.5, id: above)],
            cameraPosition: .zero
        )
        XCTAssertEqual(slice(of: 8, in: aboveRatio), weakestSlice,
                       "a decisively stronger challenger takes the weakest owner's slice")
    }

    // MARK: - Renderer init-time pinning

    /// The budgets are init-time renderer state: live `shadowSettings` assignments keep the budgets
    /// the renderer was created with (other fields still apply), and quality presets — which carry
    /// no budget opinion — do not reset them.
    func testRendererPinsInitTimeBudgets() throws {
        let renderer = try MetalRenderer(configuration: RenderConfiguration(
            shadowSettings: RendererShadowSettings(maxPointShadowLights: 8, maxSpotShadowLights: 2)
        ))
        XCTAssertEqual(renderer.shadowSettings.maxPointShadowLights, 8)
        XCTAssertEqual(renderer.shadowSettings.maxSpotShadowLights, 2)

        renderer.shadowSettings = RendererShadowSettings(
            strength: 0.5, maxPointShadowLights: 16, maxSpotShadowLights: 4
        )
        XCTAssertEqual(renderer.shadowSettings.strength, 0.5, "non-budget fields apply live")
        XCTAssertEqual(renderer.shadowSettings.maxPointShadowLights, 8, "point budget stays init-time")
        XCTAssertEqual(renderer.shadowSettings.maxSpotShadowLights, 2, "spot budget stays init-time")

        renderer.qualityPreset = .quality
        XCTAssertEqual(renderer.shadowSettings.mapSize, 4096, "preset shadow quality applies")
        XCTAssertEqual(renderer.shadowSettings.maxPointShadowLights, 8, "preset keeps the point budget")
        XCTAssertEqual(renderer.shadowSettings.maxSpotShadowLights, 2, "preset keeps the spot budget")
    }

    /// The cascade count is a live setting like the map size: a change to it alone must reach the
    /// directional pass and its depth array. The observer once compared only `mapSize`, so a scene that
    /// asked for four cascades at the renderer's current map size kept the old count.
    func testCascadeCountChangeAppliesWithoutAMapSizeChange() async throws {
        let renderer = try MetalRenderer(configuration: RenderConfiguration(
            shadowSettings: RendererShadowSettings(mapSize: 2048, cascadeCount: 2)
        ))
        // Render once first: the pass is sized when the renderer loads its resources, which re-reads
        // the settings and would hide the defect for a change made before the first frame.
        let scene = Scene()
        let camera = scene.addCamera(position: Vector3(0, 2, 5), lookAt: .zero)
        scene.addLight(type: .directional, castsShadows: true, rotation: Vector3(-0.9, 0.4, 0))
        scene.addMesh(name: "Box", mesh: Primitives.cube(size: 1))
        let rendered = await renderer.renderImage(
            scene: scene, camera: camera, size: CGSize(width: 32, height: 32), supersampleFactor: 1)
        XCTAssertNotNil(rendered)
        XCTAssertEqual(renderer.activeDirectionalCascades.count, 2)
        XCTAssertEqual(renderer.activeDirectionalCascades.arrayLength, 2)

        renderer.shadowSettings = RendererShadowSettings(mapSize: 2048, cascadeCount: 4)
        XCTAssertEqual(renderer.activeDirectionalCascades.count, 4, "a count-only change must apply")
        XCTAssertEqual(renderer.activeDirectionalCascades.arrayLength, 4, "the depth array must hold every cascade")

        renderer.shadowSettings = RendererShadowSettings(mapSize: 2048, cascadeCount: 1)
        XCTAssertEqual(renderer.activeDirectionalCascades.count, 1)
        XCTAssertEqual(renderer.activeDirectionalCascades.arrayLength, 1)
    }

    /// `RenderConfiguration(qualityPreset:shadowSettings:)` overrides shadow quality from the preset
    /// but preserves the explicitly passed budgets, so preset + custom budget compose.
    func testPresetConfigurationPreservesExplicitBudgets() {
        let configuration = RenderConfiguration(
            qualityPreset: .quality,
            shadowSettings: RendererShadowSettings(maxPointShadowLights: 12, maxSpotShadowLights: 3)
        )
        XCTAssertEqual(configuration.shadowSettings.mapSize, 4096, "preset shadow quality wins")
        XCTAssertEqual(configuration.shadowSettings.maxPointShadowLights, 12)
        XCTAssertEqual(configuration.shadowSettings.maxSpotShadowLights, 3)
    }

    // MARK: - End-to-end active casters above the default budget

    /// A floor + camera scene with `count` shadow-casting point lights spread above the floor.
    private func makeScene(pointCasters count: Int) -> (Scene, Node) {
        let scene = Scene()
        let camera = scene.addCamera(position: Vector3(0, 4, 8), lookAt: .zero)
        scene.addMesh(name: "Floor", mesh: Primitives.plane(width: 20, depth: 20))
        for index in 0..<count {
            scene.addLight(name: "Point \(index)", type: .point, intensity: 2, range: 12,
                           castsShadows: true,
                           position: Vector3(Float(index) * 1.5 - Float(count) * 0.75, 2, 0))
        }
        return (scene, camera)
    }

    /// With a budget of 8, a headless render grants all 6 requested point casters a cube slice —
    /// the same scene clamps to 4 active on a default-budget renderer.
    func testHeadlessRenderActivatesMoreThanFourPointCastersWithLargerBudget() async throws {
        let (scene, camera) = makeScene(pointCasters: 6)
        let size = CGSize(width: 64, height: 64)

        let configured = try MetalRenderer(configuration: RenderConfiguration(
            shadowSettings: RendererShadowSettings(maxPointShadowLights: 8)
        ))
        let __pt79 = await configured.renderImage(scene: scene, camera: camera, size: size, supersampleFactor: 1)
        _ = try XCTUnwrap(__pt79)
        XCTAssertEqual(configured.shadowDiagnostics.pointShadowRequestedCount, 6)
        XCTAssertEqual(configured.shadowDiagnostics.pointShadowActiveCount, 6,
                       "a budget of 8 must shadow all 6 requested casters")

        let defaultBudget = try MetalRenderer()
        let __pt80 = await defaultBudget.renderImage(scene: scene, camera: camera, size: size, supersampleFactor: 1)
        _ = try XCTUnwrap(__pt80)
        XCTAssertEqual(defaultBudget.shadowDiagnostics.pointShadowRequestedCount, 6)
        XCTAssertEqual(defaultBudget.shadowDiagnostics.pointShadowActiveCount, 4,
                       "the default budget still clamps to 4 active casters")
    }

    // MARK: - Point shadow cube size

    /// The cube's face size snaps to a supported size and is init-time like the budgets: a live
    /// `shadowSettings` assignment and a quality preset keep the size the renderer was created with.
    func testPointShadowCubeSizeSnapsAndStaysInitTime() throws {
        XCTAssertEqual(RendererShadowSettings().pointShadowCubeSize, RendererShadowSettings.defaultPointShadowCubeSize)
        XCTAssertEqual(RendererShadowSettings(pointShadowCubeSize: 600).pointShadowCubeSize, 512,
                       "a size between two supported ones takes the smaller")
        XCTAssertEqual(RendererShadowSettings(pointShadowCubeSize: 100_000).pointShadowCubeSize, 2048)
        let settings = RendererShadowSettings(pointShadowCubeSize: 512)
        XCTAssertEqual(settings.sanitized().pointShadowCubeSize, 512)

        let renderer = try MetalRenderer(configuration: RenderConfiguration(shadowSettings: settings))
        XCTAssertEqual(renderer.shadowSettings.pointShadowCubeSize, 512)

        renderer.shadowSettings = RendererShadowSettings(strength: 0.5, pointShadowCubeSize: 2048)
        XCTAssertEqual(renderer.shadowSettings.strength, 0.5, "other fields apply live")
        XCTAssertEqual(renderer.shadowSettings.pointShadowCubeSize, 512, "the cube size stays init-time")

        renderer.qualityPreset = .quality
        XCTAssertEqual(renderer.shadowSettings.pointShadowCubeSize, 512, "a preset keeps the cube size")

        let configuration = RenderConfiguration(qualityPreset: .quality, shadowSettings: settings)
        XCTAssertEqual(configuration.shadowSettings.pointShadowCubeSize, 512)
    }

    /// A lamp over a floor with a board between them, drawn with a 512² cube and with a 1024² one. The
    /// shading reads the texel size from the cube, so the smaller cube gives the same shadow, without
    /// the acne a bias measured in the wrong texels would leave on the lit floor.
    func testASmallerCubeShadowsLikeTheDefaultOne() async throws {
        func picture(cubeSize: Int, castsShadows: Bool) async throws -> RenderedImage {
            let scene = Scene()
            let camera = scene.addCamera(position: Vector3(0, 5, 7), lookAt: .zero)
            scene.addMesh(name: "Floor", mesh: Primitives.plane(width: 20, depth: 20))
            let board = scene.addMesh(name: "Board", mesh: Primitives.plane(width: 2, depth: 2))
            board.position = Vector3(0, 1.5, 0)
            scene.addLight(name: "Lamp", type: .point, intensity: 4, range: 12, castsShadows: castsShadows,
                           position: Vector3(0.4, 3, 0.3))
            let renderer = try MetalRenderer(configuration: RenderConfiguration(
                shadowSettings: RendererShadowSettings(pointShadowCubeSize: cubeSize)
            ))
            let image = await renderer.renderImage(scene: scene, camera: camera, size: CGSize(width: 160, height: 120),
                                                   supersampleFactor: 1)
            if castsShadows {
                XCTAssertEqual(renderer.shadowDiagnostics.pointShadowCubeSize, cubeSize)
            }
            return try XCTUnwrap(image)
        }
        /// Mean difference of the two pictures' channels, of 255.
        func difference(_ first: RenderedImage, _ second: RenderedImage) -> Double {
            let total = zip(first.rgba8Pixels, second.rgba8Pixels).reduce(0.0) { $0 + abs(Double($1.0) - Double($1.1)) }
            return total / Double(max(first.rgba8Pixels.count, 1))
        }

        let small = try await picture(cubeSize: 512, castsShadows: true)
        let standard = try await picture(cubeSize: 1024, castsShadows: true)
        let unshadowed = try await picture(cubeSize: 1024, castsShadows: false)

        let shadow = difference(standard, unshadowed)
        XCTAssertGreaterThan(shadow, 1, "the board casts a shadow the picture shows")
        XCTAssertLessThan(difference(small, standard), shadow * 0.1,
                          "a 512² cube draws the shadow a 1024² cube draws")
    }
}

//
//  ShadowCasterSelectionTests.swift
//  AtomicBaseTests
//
//  Created by Artem Shuba on 17/06/2026.
//

import XCTest
@testable import AtomicBase

/// Pure selection rules shared by the shadow passes: which directional light casts the cascaded
/// shadow, and which point/spot lights are granted a shadow slice within the budget
/// (`MetalShadowSlotAssigner` — sticky, priority-driven, hysteresis on takeover).
@MainActor
final class ShadowCasterSelectionTests: XCTestCase {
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

    /// The two backends' analytic-light budgets are deliberately *different*, and each number has a
    /// reason — so pin both rather than their relationship.
    ///
    /// History: the tracer once evaluated 8 while raster collected 64, so a scene went dark on switching
    /// backends; that was fixed by sharing one budget. Raster then moved to 512, which the tracer cannot
    /// follow: raster's per-fragment cost is bounded by the per-tile list, while the tracer evaluates
    /// every analytic light per bounce with no tiling. Holding the tracer at 64 keeps traced output and
    /// cost unchanged; the divergence is reported through `RendererStats.droppedLightCount`, never silent.
    func testAnalyticLightBudgetsAreTiledForRasterAndBoundedForPathTracer() {
        XCTAssertEqual(MetalRenderer.maxRasterForwardLights, 512)
        XCTAssertEqual(MetalRenderer.maxPathTracerAnalyticLights, 64)
        XCTAssertEqual(MetalRenderer.maxRasterForwardLights, RendererShadowSettings.maxAnalyticLights,
                       "The raster forward budget is the public analytic-light budget; they must not drift.")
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

    func testCasterSelectionHonorsCastsShadowsAndBudget() {
        var assigner = MetalShadowSlotAssigner(slotCount: 4)
        let lights = [
            light(.point, castsShadows: false), // excluded — opted out
            light(.directional),                // excluded — wrong type
            light(.point), // index 2
            light(.point)  // index 3
        ]
        let assignments = assigner.assign(ofType: .point, in: lights, cameraPosition: .zero)
        XCTAssertEqual(assignments.map(\.lightIndex).sorted(), [2, 3])

        var spotAssigner = MetalShadowSlotAssigner(slotCount: 4)
        let spots = (0..<6).map { _ in light(.spot) }
        let spotAssignments = spotAssigner.assign(ofType: .spot, in: spots, cameraPosition: .zero)
        XCTAssertEqual(spotAssignments.map(\.lightIndex).sorted(), [0, 1, 2, 3])
        XCTAssertEqual(spotAssignments.map(\.slice).sorted(), [0, 1, 2, 3])
    }

    func testSpotPoolServesAreaCastersThroughMultiTypeAssignment() {
        // Area lights share the spot budget (their shadow-map fallback is a spot-like projection
        // from the rect center), so the multi-type pool grants them slices alongside spots.
        var assigner = MetalShadowSlotAssigner(slotCount: 2)
        let lights = [light(.spot), light(.area), light(.point)]
        let assignments = assigner.assign(ofTypes: [.spot, .area], in: lights, cameraPosition: .zero)
        XCTAssertEqual(assignments.map(\.lightIndex).sorted(), [0, 1])
    }

    func testCasterSelectionExcludesOtherTypes() {
        let lights = [light(.spot), light(.point)]
        var spotAssigner = MetalShadowSlotAssigner(slotCount: 4)
        var pointAssigner = MetalShadowSlotAssigner(slotCount: 4)
        XCTAssertEqual(spotAssigner.assign(ofType: .spot, in: lights, cameraPosition: .zero).map(\.lightIndex), [0])
        XCTAssertEqual(pointAssigner.assign(ofType: .point, in: lights, cameraPosition: .zero).map(\.lightIndex), [1])
    }

    func testOversubscribedSelectionGrantsStrongestCandidates() {
        var assigner = MetalShadowSlotAssigner(slotCount: 2)
        let ids = (0..<4).map { _ in LightIdentity() }
        // Same position/range, so priority is driven by intensity alone.
        let lights = [
            light(.point, intensity: 1, id: ids[0]),
            light(.point, intensity: 8, id: ids[1]),
            light(.point, intensity: 2, id: ids[2]),
            light(.point, intensity: 6, id: ids[3])
        ]
        let assignments = assigner.assign(ofType: .point, in: lights, cameraPosition: .zero)
        XCTAssertEqual(assignments.map(\.lightIndex).sorted(), [1, 3])
    }

    // MARK: Sticky slot assignment (regression: oversubscribed casters must not thrash slices)

    func testOwnersKeepTheirSliceWhenLightOrderChanges() throws {
        var assigner = MetalShadowSlotAssigner(slotCount: 2)
        let a = LightIdentity(), b = LightIdentity(), c = LightIdentity()
        let first = [
            light(.point, intensity: 8, id: a),
            light(.point, intensity: 6, id: b),
            light(.point, intensity: 1, id: c)
        ]
        let initial = assigner.assign(ofType: .point, in: first, cameraPosition: .zero)
        let sliceA = try XCTUnwrap(slice(of: 0, in: initial))
        let sliceB = try XCTUnwrap(slice(of: 1, in: initial))

        // The forward-light prioritization reorders the list (b now first); both owners must keep
        // their slice so the point pass's static-shadow cache stays valid.
        let reordered = [
            light(.point, intensity: 6.5, id: b),
            light(.point, intensity: 6.4, id: a),
            light(.point, intensity: 1, id: c)
        ]
        let next = assigner.assign(ofType: .point, in: reordered, cameraPosition: .zero)
        XCTAssertEqual(slice(of: 0, in: next), sliceB)
        XCTAssertEqual(slice(of: 1, in: next), sliceA)
    }

    func testBoundaryCandidateBelowTakeoverRatioDoesNotEvictAnOwner() {
        var assigner = MetalShadowSlotAssigner(slotCount: 2)
        let a = LightIdentity(), b = LightIdentity(), c = LightIdentity()
        _ = assigner.assign(ofType: .point, in: [
            light(.point, intensity: 8, id: a),
            light(.point, intensity: 4, id: b)
        ], cameraPosition: .zero)

        // c is now slightly stronger than the weakest owner (b) but within the takeover ratio, so
        // b keeps its slice — near-equal boundary candidates must not flip slots frame to frame.
        let next = assigner.assign(ofType: .point, in: [
            light(.point, intensity: 8, id: a),
            light(.point, intensity: 4, id: b),
            light(.point, intensity: 4 * MetalShadowSlotAssigner.takeoverRatio * 0.9, id: c)
        ], cameraPosition: .zero)
        XCTAssertEqual(next.map(\.lightIndex).sorted(), [0, 1])
    }

    func testDecisivelyStrongerCandidateEvictsTheWeakestOwner() throws {
        var assigner = MetalShadowSlotAssigner(slotCount: 2)
        let a = LightIdentity(), b = LightIdentity(), c = LightIdentity()
        let initial = assigner.assign(ofType: .point, in: [
            light(.point, intensity: 8, id: a),
            light(.point, intensity: 4, id: b)
        ], cameraPosition: .zero)
        let sliceA = try XCTUnwrap(slice(of: 0, in: initial))
        let sliceB = try XCTUnwrap(slice(of: 1, in: initial))

        let next = assigner.assign(ofType: .point, in: [
            light(.point, intensity: 8, id: a),
            light(.point, intensity: 4, id: b),
            light(.point, intensity: 4 * MetalShadowSlotAssigner.takeoverRatio * 1.5, id: c)
        ], cameraPosition: .zero)
        XCTAssertEqual(slice(of: 0, in: next), sliceA, "the strong owner keeps its slice")
        XCTAssertEqual(slice(of: 2, in: next), sliceB, "the challenger takes the weakest owner's slice")
        XCTAssertNil(slice(of: 1, in: next), "the evicted owner loses its shadow")
    }

    func testDisappearedOwnerFreesItsSliceForTheNextCandidate() throws {
        var assigner = MetalShadowSlotAssigner(slotCount: 2)
        let a = LightIdentity(), b = LightIdentity(), c = LightIdentity()
        let initial = assigner.assign(ofType: .point, in: [
            light(.point, intensity: 8, id: a),
            light(.point, intensity: 4, id: b),
            light(.point, intensity: 1, id: c)
        ], cameraPosition: .zero)
        let sliceB = try XCTUnwrap(slice(of: 1, in: initial))

        // b left the submission (culled / out of the forward budget) → its slice goes to c without
        // disturbing a's slice.
        let next = assigner.assign(ofType: .point, in: [
            light(.point, intensity: 8, id: a),
            light(.point, intensity: 1, id: c)
        ], cameraPosition: .zero)
        XCTAssertEqual(slice(of: 0, in: next), slice(of: 0, in: initial))
        XCTAssertEqual(slice(of: 1, in: next), sliceB)
    }

    func testLightsWithoutIdentityAreAssignedButNeverSticky() {
        var assigner = MetalShadowSlotAssigner(slotCount: 2)
        let anonymous = [light(.point, intensity: 8), light(.point, intensity: 4)]
        let initial = assigner.assign(ofType: .point, in: anonymous, cameraPosition: .zero)
        XCTAssertEqual(initial.count, 2)

        // Identity-less owners hold no claim: stronger identified lights take both slots freely,
        // with no takeover threshold applied.
        let a = LightIdentity(), b = LightIdentity()
        let next = assigner.assign(ofType: .point, in: [
            light(.point, intensity: 8),
            light(.point, intensity: 4),
            light(.point, intensity: 9, id: a),
            light(.point, intensity: 8.5, id: b)
        ], cameraPosition: .zero)
        XCTAssertEqual(next.map(\.lightIndex).sorted(), [2, 3])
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

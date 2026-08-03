import XCTest
@testable import AtomicBase

/// Stable analytic-light selection under camera motion.
///
/// Selection was a strict per-frame argmax over `power · range² / distance²`, so an over-budget scene
/// re-ranked every frame: walking changed which lights survived (pools of light popping), and a burst of
/// transient lights evicted established room lighting for its duration. Incumbency makes both impossible
/// without a host-side reserve or a capped static set.
@MainActor
final class LightSelectionStabilityTests: XCTestCase {

    /// A camera dolly through an over-budget scene must not change the kept set. Under the old argmax
    /// this is exactly the failing case: distances change every frame, so the tail of the ranking
    /// reshuffles and lights pop.
    func testCameraDollyThroughOverBudgetSceneKeepsTheSameLights() throws {
        let budget = 16
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 60), lookAt: .zero, fov: 70, far: 400)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        // A grid of near-equal lights: the ranking differences between neighbours are small, which is
        // what makes an argmax selection oscillate under motion.
        for index in 0..<(budget + 12) {
            scene.addLight(
                type: .point,
                color: Vector3(1, 1, 1),
                intensity: 10,
                range: 30,
                position: Vector3(Float(index % 7) * 4 - 12, Float(index / 7) * 4 - 6, 0)
            )
        }
        let collector = SceneRenderCollector(maxLights: budget)

        let first = collector.collect(scene: scene, camera: camera)
        let keptFirst = keptIdentities(first)
        XCTAssertEqual(first.lights.count, budget)
        XCTAssertGreaterThan(first.droppedLightCount, 0, "the scene must actually be over budget")

        var totalChanges = 0
        for step in 1...12 {
            cameraNode.position = Vector3(0, 0, 60 - Float(step) * 2)
            let submission = collector.collect(scene: scene, camera: camera)
            totalChanges += submission.lightSelectionChangeCount
            XCTAssertEqual(
                keptIdentities(submission), keptFirst,
                "step \(step): moving the camera must not change which lights are kept"
            )
        }
        XCTAssertEqual(totalChanges, 0, "no budget slot may change hands on a pure camera dolly")
    }

    /// Transient lights must compete for the *remaining* budget before they compete with the
    /// established set — the property that lets a host stop reserving slots by guesswork.
    func testTransientLightsDoNotEvictEstablishedStatics() throws {
        let budget = 12
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 30), lookAt: .zero, fov: 70, far: 400)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        for index in 0..<budget {
            scene.addLight(type: .point, color: Vector3(1, 1, 1), intensity: 10, range: 25,
                           position: Vector3(Float(index) * 2 - 11, 0, 0))
        }
        let collector = SceneRenderCollector(maxLights: budget)

        let settled = collector.collect(scene: scene, camera: camera)
        let statics = keptIdentities(settled)
        XCTAssertEqual(statics.count, budget)

        // A burst of transients of *comparable* importance — slightly stronger than the statics, which
        // under a plain argmax would evict them outright.
        var transients: [Node] = []
        for index in 0..<8 {
            transients.append(scene.addLight(
                type: .point, color: Vector3(1, 1, 1), intensity: 12, range: 25,
                position: Vector3(Float(index) * 2 - 7, 3, 4)
            ))
        }
        let burst = collector.collect(scene: scene, camera: camera)

        XCTAssertEqual(
            keptIdentities(burst), statics,
            "a burst of comparable transients must not evict established room lighting"
        )
        XCTAssertEqual(burst.lightSelectionChangeCount, 0)
        XCTAssertEqual(burst.droppedLightCount, 8)

        // A decisively stronger transient *should* take a slot — hysteresis is a margin, not a lock.
        let flare = scene.addLight(type: .point, color: Vector3(1, 1, 1), intensity: 400, range: 40,
                                   position: Vector3(0, 0, 6))
        let withFlare = collector.collect(scene: scene, camera: camera)
        XCTAssertTrue(
            keptIdentities(withFlare).contains(ObjectIdentifier(flare)),
            "a light that decisively outranks the incumbents must still get in"
        )

        transients.forEach { $0.removeFromParent() }
        flare.removeFromParent()
    }

    /// Hysteresis must not keep a light alive: incumbency is rebuilt from the submitted set each frame.
    func testRemovedLightLeavesTheKeptSetImmediately() throws {
        let budget = 4
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 20), lookAt: .zero, fov: 70, far: 200)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        var nodes: [Node] = []
        for index in 0..<(budget + 2) {
            nodes.append(scene.addLight(type: .point, color: Vector3(1, 1, 1), intensity: 10, range: 30,
                                        position: Vector3(Float(index) * 2 - 5, 0, 0)))
        }
        let collector = SceneRenderCollector(maxLights: budget)

        let settled = collector.collect(scene: scene, camera: camera)
        let kept = keptIdentities(settled)
        let victim = try XCTUnwrap(nodes.first { kept.contains(ObjectIdentifier($0)) })

        victim.removeFromParent()
        let after = collector.collect(scene: scene, camera: camera)

        XCTAssertFalse(
            keptIdentities(after).contains(ObjectIdentifier(victim)),
            "a light that left the scene must leave the kept set the same frame"
        )
        XCTAssertEqual(after.lights.count, budget, "its slot is refilled immediately")
    }

    /// Under budget, selection is unobservable and must stay so: every light is kept and no slot churns.
    func testUnderBudgetSceneReportsNoSelectionChurn() throws {
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 20), lookAt: .zero, fov: 70, far: 200)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        for index in 0..<6 {
            scene.addLight(type: .point, color: Vector3(1, 1, 1), intensity: 10, range: 30,
                           position: Vector3(Float(index) * 2 - 5, 0, 0))
        }
        let collector = SceneRenderCollector(maxLights: RendererShadowSettings.maxAnalyticLights)

        _ = collector.collect(scene: scene, camera: camera)
        for step in 1...4 {
            cameraNode.position = Vector3(0, 0, 20 - Float(step))
            let submission = collector.collect(scene: scene, camera: camera)
            XCTAssertEqual(submission.lights.count, 6)
            XCTAssertEqual(submission.droppedLightCount, 0)
            XCTAssertEqual(submission.lightSelectionChangeCount, 0, "step \(step)")
        }
    }

    /// The regression this suite was missing: nothing asserted that a *many*-light scene actually reaches
    /// the renderer, so the budget could sit at 64 while the `lights512` fixture authored 512 and the
    /// committed Release baseline recorded `lightCount: 64` — a green frame time that measured a quarter
    /// of the intended workload. Fails on the original budget (128 submitted → 64 kept, 64 dropped).
    func testSceneWellAboveTheLegacySixtyFourLightBudgetIsSubmittedWhole() throws {
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 60), lookAt: .zero, fov: 70, far: 400)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        let lightCount = 128
        for index in 0..<lightCount {
            let angle = Float(index) / Float(lightCount) * 2 * .pi
            scene.addLight(type: .point, color: Vector3(1, 1, 1), intensity: 10, range: 30,
                           position: Vector3(cos(angle) * 20, sin(angle) * 20, 0))
        }
        let collector = SceneRenderCollector(maxLights: RendererShadowSettings.maxAnalyticLights)

        let submission = collector.collect(scene: scene, camera: camera)

        XCTAssertEqual(submission.lights.count, lightCount,
                       "every light is submitted: 128 is under the raised analytic budget")
        XCTAssertEqual(submission.droppedLightCount, 0)
    }

    /// The budget bounds *submitted* lights; per-fragment cost is bounded by the per-tile list instead.
    /// Pinning the pair here keeps a future budget bump from being read as a free per-fragment increase.
    func testAnalyticBudgetIsTheSubmissionBoundNotThePerFragmentBound() {
        XCTAssertEqual(RendererShadowSettings.maxAnalyticLights, 512)
        XCTAssertGreaterThan(RendererShadowSettings.maxAnalyticLights, 64,
                             "raised above the historical budget the tiled path was capped at")
    }

    private func keptIdentities(_ submission: SceneRenderSubmission) -> Set<ObjectIdentifier> {
        Set(submission.lights.compactMap(\.nodeID))
    }
}

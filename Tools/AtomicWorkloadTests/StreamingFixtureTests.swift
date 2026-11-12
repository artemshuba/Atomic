import AtomicStreamGrid
import Foundation
import XCTest
@testable import AtomicBase
@testable import AtomicWorkload

@MainActor
final class StreamingFixtureTests: XCTestCase {
    func testStreamingWorkloadParsesItsScenarios() throws {
        let options = try WorkloadOptions(arguments: ["--output", "/tmp/unused.json", "--workload", "streaming"])
        XCTAssertEqual(options.workload, .streaming)
        XCTAssertEqual(options.profileID, "naive")
        XCTAssertEqual(options.preferredFPS, 60)
        XCTAssertNoThrow(try WorkloadOptions(arguments: ["--output", "/tmp/x", "--workload", "streaming", "--scenario", "naive"]))
        let prepared = try WorkloadOptions(arguments: ["--output", "/tmp/x", "--workload", "streaming", "--scenario", "prepared"])
        XCTAssertEqual(prepared.profileID, "prepared")
        XCTAssertThrowsError(try WorkloadOptions(arguments: ["--output", "/tmp/x", "--workload", "streaming", "--scenario", "parked"]))
        XCTAssertThrowsError(try WorkloadOptions(arguments: ["--output", "/tmp/x", "--workload", "streaming", "--profile", "minimum"]))
    }

    func testOverlayFollowsCellStatesAndHUDReportsTheRun() throws {
        let renderer = try MetalRenderer()
        defer { renderer.teardown() }
        let assets = try StreamGridAssets.prepare(configuration: .reduced)
        let fixture = StreamingFixture(scenario: .naive, assets: assets, renderer: renderer)
        let driver = try XCTUnwrap(fixture.driver)
        let cells = assets.configuration.cellCount

        func assertOverlayMatchesStates(_ context: String) throws {
            let overlay = try XCTUnwrap(renderer.viewportOverlays, context)
            let attached = driver.attachedCells.count
            // A footprint per cell, plus a box (top rectangle and four posts) per attached cell.
            XCTAssertEqual(overlay.lines3D.count, cells * 4 + attached * 8, context)
            XCTAssertEqual(overlay.lines3DRevision, driver.stateRevision + 1, context)
            let attachedColor = StreamGridOverlay.color(for: .attached)
            XCTAssertEqual(overlay.lines3D.filter { $0.color == attachedColor }.count, attached * 12, context)
        }

        XCTAssertFalse(driver.attachedCells.isEmpty, "tick 0 attaches the first ring")
        try assertOverlayMatchesStates("tick 0")
        for tick in 1..<fixture.path.tickCount {
            fixture.advance(tick: tick, measuredFrame: tick, measuredFrames: 10_000, renderer: renderer)
            try assertOverlayMatchesStates("tick \(tick)")
        }
        let evictedColor = StreamGridOverlay.color(for: .evicted)
        XCTAssertGreaterThan(renderer.viewportOverlays?.lines3D.filter { $0.color == evictedColor }.count ?? 0, 0,
                             "a full pass leaves released cells drawn as evicted")

        var stats = RendererStats(frameIndex: 7)
        stats.synchronousTextureLoadCount = 3
        stats.textureRedecodeCount = 2
        stats.gpuCompletionPending = true
        let before = fixture.record.total
        fixture.observe(stats)
        stats.gpuCompletionPending = false
        fixture.observe(stats)
        XCTAssertEqual(fixture.record.total.frames, before.frames + 1, "a frame's pending and completed rows count once")
        XCTAssertEqual(fixture.record.total.synchronousTextureLoads, before.synchronousTextureLoads + 3)
        let hud = try XCTUnwrap(fixture.hudText?.string)
        XCTAssertTrue(hud.contains("leg teleportBack"), hud)
        XCTAssertTrue(hud.contains("attached \(driver.attachedCells.count)"), hud)
        XCTAssertTrue(hud.contains("sync loads 3"), hud)
        for state in StreamCellState.allCases { XCTAssertTrue(hud.contains(state.rawValue), "legend lists \(state)") }
        let legs = try XCTUnwrap(fixture.captureSummary["legs"] as? [String: Any])
        XCTAssertEqual(Set(legs.keys), Set(StreamGridLeg.allCases.map(\.rawValue)))
    }

    func testPreparedScenarioAttachesCellsOnlyAfterTheirPreparationAndShowsPreparingCells() async throws {
        let renderer = try MetalRenderer()
        defer { renderer.teardown() }
        let assets = try StreamGridAssets.prepare(configuration: .reduced)
        let fixture = StreamingFixture(scenario: .prepared, assets: assets, renderer: renderer)
        let driver = try XCTUnwrap(fixture.preparedDriver)
        XCTAssertNil(fixture.driver)
        XCTAssertTrue(driver.attachedCells.isEmpty, "tick 0 only starts preparation")
        let preparing = driver.states.values.filter { $0 == .preparing }.count
        XCTAssertGreaterThan(preparing, 0)
        let preparingColor = StreamGridOverlay.color(for: .preparing)
        XCTAssertEqual(renderer.viewportOverlays?.lines3D.filter { $0.color == preparingColor }.count, preparing * 4,
                       "preparing cells show their footprint in the preparing colour")

        for ticket in driver.pendingTickets { try await ticket.value }
        fixture.advance(tick: 0, measuredFrame: 0, measuredFrames: 10_000, renderer: renderer)
        XCTAssertEqual(driver.attachedCells.count, preparing, "prepared cells attach on the next tick")
        let hud = try XCTUnwrap(fixture.hudText?.string)
        XCTAssertTrue(hud.contains("prepared driver"), hud)
        XCTAssertTrue(hud.contains("preparing 0"), hud)
    }

    func testRestoredViewIsPixelIdenticalAfterTheCellsWereReleasedAndDecodedAgain() async throws {
        let renderer = try MetalRenderer()
        defer { renderer.teardown() }
        let assets = try StreamGridAssets.prepare(configuration: .reduced)
        let fixture = StreamingFixture(scenario: .naive, assets: assets, renderer: renderer)
        let size = CGSize(width: 192, height: 108)
        var pixels: [String: [UInt8]] = [:]
        var stats: [String: RendererStats] = [:]
        for step in fixture.visualSteps {
            fixture.prepareVisual(step, renderer: renderer)
            let image = await renderer.renderImage(scene: fixture.scene, camera: fixture.camera, size: size,
                                                   supersampleFactor: 1)
            pixels[step.name] = try XCTUnwrap(image).rgba8Pixels
            stats[step.name] = renderer.lastOffscreenRasterStats
        }
        XCTAssertEqual(fixture.continuityPair.0, "baseline")
        XCTAssertNotEqual(pixels["baseline"], pixels["away"], "the far corner shows other cells")
        XCTAssertEqual(pixels["baseline"], pixels["restored"], "re-decoded cells render exactly as before")
        let restored = try XCTUnwrap(stats["restored"])
        XCTAssertGreaterThan(restored.textureRedecodeCount, 0, "the restored view paid the decode again")
        XCTAssertEqual(restored.textureRedecodeCount, restored.synchronousTextureLoadCount)
    }
}

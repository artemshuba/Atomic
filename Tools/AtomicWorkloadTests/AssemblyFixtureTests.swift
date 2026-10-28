import Foundation
import XCTest
@testable import AtomicBase
@testable import AtomicWorkload

@MainActor
final class AssemblyFixtureTests: XCTestCase {
    func testRegisteredGeometryAndRepresentationIndependentContentIdentity() throws {
        let unique = AssemblyFixture(scenario: .unique)
        let shared = AssemblyFixture(scenario: .instanced)
        let a = try unique.contentDescriptor(), b = try shared.contentDescriptor()
        for content in [a, b] {
            XCTAssertEqual(content["sceneItems"] as? Int, 10_000)
            XCTAssertEqual(content["visibleItems"] as? Int, 10_000)
            XCTAssertEqual(content["sceneTriangles"] as? Int, 120_000)
            XCTAssertEqual(content["materials"] as? Int, 16)
            XCTAssertEqual(content["submittedLights"] as? Int, 1)
        }
        XCTAssertEqual(a["uniqueMeshIDs"] as? Int, 10_000)
        XCTAssertEqual(b["uniqueMeshIDs"] as? Int, 1)
        XCTAssertEqual(a["contentSHA256"] as? String, b["contentSHA256"] as? String)
        XCTAssertEqual(Set(unique.nodes.map { $0.getComponent(MeshComponent.self)!.mesh.bounds!.max.y }).count, 10_000)
    }

    func testEveryTickChangesExactlyOneHundredTargetsAndReturnsCamera() throws {
        let renderer = try MetalRenderer()
        defer { renderer.teardown() }
        let fixture = AssemblyFixture(scenario: .instanced)
        let originalPosition = fixture.camera.position
        let originalOrientation = fixture.camera.orientation
        let identities = fixture.nodes.map(ObjectIdentifier.init)
        for tick in 1...200 {
            fixture.advance(tick: tick, measuredFrame: tick, measuredFrames: 10_000, renderer: renderer)
            XCTAssertEqual(fixture.changedVisibilityCount, 100)
            let count = AssemblyFixture.visibleCount(at: tick)
            XCTAssertEqual(fixture.nodes.filter(\.isVisible).count, count)
            if count > 0 { XCTAssertTrue(fixture.nodes[count - 1].isVisible) }
            if count < 10_000 { XCTAssertFalse(fixture.nodes[count].isVisible) }
        }
        XCTAssertEqual(fixture.camera.position, originalPosition)
        XCTAssertEqual(fixture.camera.orientation, originalOrientation)
        XCTAssertEqual(fixture.nodes.map(ObjectIdentifier.init), identities)
    }

    func testFullAssemblyPixelsAndDrawsMatchBothRepresentationsWithAndWithoutShadows() async throws {
        let renderer = try MetalRenderer()
        defer { renderer.teardown() }
        for shadows in [false, true] {
            renderer.shadowSettings.isEnabled = shadows
            let unique = AssemblyFixture(scenario: shadows ? .uniqueShadows : .unique)
            let shared = AssemblyFixture(scenario: shadows ? .instancedShadows : .instanced)
            let aValue = await renderer.renderImage(scene: unique.scene, camera: unique.camera,
                size: CGSize(width: 2560, height: 1440), supersampleFactor: 1)
            let a = try XCTUnwrap(aValue)
            let aStats = renderer.lastOffscreenRasterStats
            let bValue = await renderer.renderImage(scene: shared.scene, camera: shared.camera,
                size: CGSize(width: 2560, height: 1440), supersampleFactor: 1)
            let b = try XCTUnwrap(bValue)
            let bStats = renderer.lastOffscreenRasterStats
            let parity = a.rgba8Pixels == b.rgba8Pixels
            XCTAssertTrue(parity, "Same corner positions and normals must render identically; shadows=\(shadows)")
            XCTAssertEqual(aStats.drawnMeshInstanceCount, 10_000)
            XCTAssertEqual(bStats.drawnMeshInstanceCount, 10_000)
            XCTAssertEqual(aStats.drawnTriangleCount, 120_000)
            XCTAssertEqual(bStats.drawnTriangleCount, 120_000)
            XCTAssertEqual(aStats.forwardMeshDrawCallCount, 10_000)
            XCTAssertEqual(bStats.forwardMeshDrawCallCount, 16)
            XCTAssertEqual(bStats.instancedDrawCallCount, 16)
            if shadows {
                XCTAssertGreaterThan(aStats.shadowDrawCallCount, 0)
                XCTAssertGreaterThan(bStats.shadowDrawCallCount, 0)
            } else {
                XCTAssertEqual(aStats.shadowDrawCallCount, 0)
                XCTAssertEqual(bStats.shadowDrawCallCount, 0)
            }
        }
    }

    func testPartialEmptyAndRestoredAssemblyCountsAndWarmUploads() async throws {
        let renderer = try MetalRenderer()
        defer { renderer.teardown() }
        for scenario in AssemblyScenario.allCases {
            renderer.shadowSettings.isEnabled = scenario.shadows
            let fixture = AssemblyFixture(scenario: scenario)
            var baseline: RenderedImage?
            for tick in [0, 50, 100, 101, 200, 200] {
                fixture.advance(tick: tick, measuredFrame: tick, measuredFrames: 10_000, renderer: renderer)
                let value = await renderer.renderImage(scene: fixture.scene, camera: fixture.camera,
                    size: CGSize(width: 512, height: 288), supersampleFactor: 1)
                let image = try XCTUnwrap(value)
                let stats = renderer.lastOffscreenRasterStats
                let count = AssemblyFixture.visibleCount(at: tick)
                XCTAssertEqual(stats.drawnMeshInstanceCount, count)
                XCTAssertEqual(stats.drawnTriangleCount, count * 12)
                if tick == 0 { baseline = image }
                if tick == 200 {
                    let restored = image.rgba8Pixels == baseline?.rgba8Pixels
                    XCTAssertTrue(restored)
                }
                print("ASSEMBLY_COUNTERS \(scenario.rawValue) tick=\(tick) visible=\(count) uploads=\(stats.meshUploadCount) draws=\(stats.forwardMeshDrawCallCount)")
            }
            XCTAssertEqual(renderer.lastOffscreenRasterStats.meshUploadCount, 0,
                           "An unchanged warm frame must not upload geometry")
        }
    }
}

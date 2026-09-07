import XCTest
@testable import AtomicBase
@testable import AtomicWorkload

@MainActor
final class DenseFixtureTests: XCTestCase {
    func testRegisteredGridCountsAndDeterministicContent() throws {
        let renderer = try MetalRenderer()
        defer { renderer.teardown() }
        let first = try DenseFixture(scenario: .parked, renderer: renderer)
        let second = try DenseFixture(scenario: .parked, renderer: renderer)
        let content = try first.contentDescriptor(), repeated = try second.contentDescriptor()
        for (key, expected) in [("sceneItems", 10_000), ("visibleItems", 10_000), ("sceneTriangles", 516_000),
            ("uniqueMeshIDs", 100), ("materials", 16), ("compatiblePairs", 1600), ("submittedLights", 1)] {
            XCTAssertEqual(content[key] as? Int, expected, key)
        }
        XCTAssertEqual(content["contentSHA256"] as? String, repeated["contentSHA256"] as? String)
        XCTAssertEqual(first.nodes[0].position.x, -100)
        XCTAssertEqual(first.nodes[9999].position.z, 98)
    }

    func testRegisteredMutationPopulationsPreserveFullGrid() throws {
        let renderer = try MetalRenderer()
        defer { renderer.teardown() }
        for scenario in DenseScenario.allCases where scenario != .lights {
            let fixture = try DenseFixture(scenario: scenario, renderer: renderer)
            let original = fixture.nodes.map(\.position)
            let generations = fixture.nodes.map { $0.getComponent(MeshComponent.self)!.mesh.contentVersion }
            fixture.advance(tick: 31, measuredFrame: 1, measuredFrames: 10_000, renderer: renderer)
            let moved = zip(original, fixture.nodes).filter { $0.0 != $0.1.position }.count
            XCTAssertEqual(moved, scenario.moverCount, scenario.rawValue)
            if scenario.moverCount > 0 { XCTAssertGreaterThan(fixture.nodes[0].position.y, original[0].y) }
            let components = fixture.nodes.map { $0.getComponent(MeshComponent.self)! }
            XCTAssertEqual(zip(generations, components).filter { $0.0 != $0.1.mesh.contentVersion }.count,
                           scenario.deformingMeshCount * 100, scenario.rawValue)
            if scenario.deformingMeshCount > 0 { XCTAssertGreaterThan(components[0].mesh.bounds!.max.y, 0.5) }
            XCTAssertEqual(fixture.nodes.filter(\.isVisible).count, scenario == .visibility ? 9000 : 10_000)
            if scenario == .visibility {
                XCTAssertFalse(fixture.nodes[37].isVisible)
                XCTAssertTrue(fixture.nodes[1].isVisible)
            }
            if scenario == .cameraPan { XCTAssertGreaterThan(fixture.camera.position.x, 0) }
            fixture.advance(tick: 0, measuredFrame: 0, measuredFrames: 10_000, renderer: renderer)
            XCTAssertEqual(fixture.nodes.map(\.position), original)
            XCTAssertEqual(fixture.nodes.filter(\.isVisible).count, 10_000)
        }
    }

    func testFullGridScalarInstancedPixelsAndCounters() async throws {
        let renderer = try MetalRenderer()
        defer { renderer.teardown() }
        let fixture = try DenseFixture(scenario: .parked, renderer: renderer)
        renderer.usesInstancedMeshDrawing = false
        let scalarValue = await renderer.renderImage(scene: fixture.scene, camera: fixture.camera,
            size: CGSize(width: 2560, height: 1440), supersampleFactor: 1)
        let scalar = try XCTUnwrap(scalarValue)
        let scalarStats = renderer.lastOffscreenRasterStats
        renderer.usesInstancedMeshDrawing = true
        let instancedValue = await renderer.renderImage(scene: fixture.scene, camera: fixture.camera,
            size: CGSize(width: 2560, height: 1440), supersampleFactor: 1)
        let instanced = try XCTUnwrap(instancedValue)
        let stats = renderer.lastOffscreenRasterStats
        XCTAssertEqual(instanced.rgba8Pixels, scalar.rgba8Pixels)
        XCTAssertEqual(scalarStats.forwardMeshDrawCallCount, 10_000)
        XCTAssertEqual(stats.forwardMeshDrawCallCount, 1600)
        XCTAssertEqual(stats.drawnMeshInstanceCount, 10_000)
        XCTAssertEqual(stats.drawnTriangleCount, 516_000)
        XCTAssertEqual(stats.instancedDrawCallCount, 1600)
        XCTAssertEqual(stats.meshUploadCount, 0)
    }

    func testMutationUploadsAndVisibilityMatchPresentedWork() async throws {
        let renderer = try MetalRenderer()
        defer { renderer.teardown() }
        for scenario in [DenseScenario.deformOne, .deformAll, .visibility, .cameraPan] {
            let fixture = try DenseFixture(scenario: scenario, renderer: renderer)
            _ = await renderer.renderImage(scene: fixture.scene, camera: fixture.camera,
                size: CGSize(width: 512, height: 288), supersampleFactor: 1)
            fixture.advance(tick: 31, measuredFrame: 1, measuredFrames: 10_000, renderer: renderer)
            let image = await renderer.renderImage(scene: fixture.scene, camera: fixture.camera,
                size: CGSize(width: 512, height: 288), supersampleFactor: 1)
            XCTAssertNotNil(image)
            let stats = renderer.lastOffscreenRasterStats
            XCTAssertEqual(stats.meshUploadCount, scenario.deformingMeshCount, scenario.rawValue)
            XCTAssertEqual(stats.drawnMeshInstanceCount, scenario == .visibility ? 9000 : 10000, scenario.rawValue)
            let hiddenTriangles = (0..<1000).reduce(0) { $0 + [12, 96, 48][(($1 * 37) % 10000 % 100) % 3] }
            let expectedTriangles = 516000 - (scenario == .visibility ? hiddenTriangles : 0)
            XCTAssertEqual(stats.drawnTriangleCount, expectedTriangles, scenario.rawValue)
            let collector = SceneRenderCollector()
            let submission = collector.collect(scene: fixture.scene, camera: fixture.camera.getComponent(CameraComponent.self)!)
            XCTAssertEqual(submission.sceneTriangleCount, expectedTriangles, scenario.rawValue)
        }
    }

    func testUnattributedTileOverflowCannotMasqueradeAsMeasuredZero() {
        var stats = RendererStats()
        stats.forwardTileLightOverflowCount = 0
        stats.usedGPULightTiling = true
        XCTAssertNil(FrameStatsRow(stats).tileOverflow)
        stats.usedGPULightTiling = false
        stats.forwardTileLightOverflowCount = 7
        XCTAssertNil(FrameStatsRow(stats).tileOverflow)
        XCTAssertEqual(FrameStatsRow(stats).laggedCPUTileOverflow, 7)
    }

    func testManyLightFixtureActuallySubmits512AndGrants16Shadows() async throws {
        var configuration = RenderConfiguration()
        configuration.shadowSettings.maxPointShadowLights = 16
        let renderer = try MetalRenderer(configuration: configuration)
        defer { renderer.teardown() }
        let fixture = try DenseFixture(scenario: .lights, renderer: renderer)
        let content = try fixture.contentDescriptor()
        XCTAssertEqual(content["submittedLights"] as? Int, 512)
        XCTAssertEqual(content["submittedShadowRequests"] as? Int, 16)
        XCTAssertEqual(content["visibleItems"] as? Int, 201)
        let image = await renderer.renderImage(scene: fixture.scene, camera: fixture.camera,
            size: CGSize(width: 512, height: 288), supersampleFactor: 1)
        XCTAssertNotNil(image)
        // Offscreen raster stats publish draw/upload counters, not live lightCount. The cold
        // collector above verifies submitted lights; native indexed stats verify the live path.
        XCTAssertEqual(renderer.shadowDiagnostics.pointShadowActiveCount, 16)
        XCTAssertEqual(renderer.shadowDiagnostics.pointShadowRequestedCount, 16)
    }
}

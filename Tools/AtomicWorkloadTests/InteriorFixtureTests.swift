import Foundation
import XCTest
@testable import AtomicBase
@testable import AtomicWorkload

@MainActor
final class InteriorFixtureTests: XCTestCase {
    func testRegisteredRoomGeometryAndDeterministicImportedInputs() async throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: root) }
        let first = try await InteriorAssets.prepare(at: root.appendingPathComponent("first"), textureSize: 32)
        let second = try await InteriorAssets.prepare(at: root.appendingPathComponent("second"), textureSize: 32)
        XCTAssertEqual(first.fileHashes, second.fileHashes)
        XCTAssertEqual(first.fileHashes.count, 42) // 25 maps, 16 material files and the scene.
        let fixture = try InteriorFixture(assets: first)
        let content = try fixture.contentDescriptor()
        XCTAssertEqual(content["sceneItems"] as? Int, 189)
        XCTAssertEqual(content["visibleItems"] as? Int, 189)
        XCTAssertGreaterThanOrEqual(try XCTUnwrap(content["visibleTriangles"] as? Int), 100_000)
        XCTAssertEqual(content["materials"] as? Int, 16)
        XCTAssertEqual(content["runtimeMaterialInstances"] as? Int, 189)
        XCTAssertEqual(content["submittedLights"] as? Int, 8)
        XCTAssertEqual(content["glassPlacements"] as? Int, 2)
        XCTAssertGreaterThan(try XCTUnwrap(content["mirroredUVPlacements"] as? Int), 0)
        for node in fixture.nodes {
            let material = try XCTUnwrap(node.getComponent(MeshComponent.self)?.material as? TextureMaterial)
            XCTAssertNotNil(material.displacementTexture?.fileURL)
            XCTAssertNotNil(material.occlusionRoughnessMetallicTexture?.fileURL)
            XCTAssertEqual(material.textureFactors.displacementScale, 0.015, accuracy: 0.0001)
        }
    }

    func testSparseRegenerationAndRestoredPixels() async throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: root) }
        let assets = try await InteriorAssets.prepare(at: root, textureSize: 32)
        let fixture = try InteriorFixture(assets: assets)
        let renderer = try MetalRenderer()
        defer { renderer.teardown() }
        let node = try XCTUnwrap(fixture.nodes.first { $0.name == "Vase-0" })
        let original = try XCTUnwrap(node.getComponent(MeshComponent.self)?.mesh)
        let baselineValue = await renderer.renderImage(scene: fixture.scene, camera: fixture.camera,
            size: CGSize(width: 512, height: 288), supersampleFactor: 1)
        let baseline = try XCTUnwrap(baselineValue)
        XCTAssertEqual(renderer.lastOffscreenRasterStats.drawnMeshInstanceCount, 189)
        fixture.advance(tick: 31, measuredFrame: 31, measuredFrames: 10_000, renderer: renderer)
        let changed = try XCTUnwrap(node.getComponent(MeshComponent.self)?.mesh)
        XCTAssertEqual(changed.bounds!.max.x, original.bounds!.max.x * 1.5, accuracy: 0.0001)
        let editedValue = await renderer.renderImage(scene: fixture.scene, camera: fixture.camera,
            size: CGSize(width: 512, height: 288), supersampleFactor: 1)
        let edited = try XCTUnwrap(editedValue)
        XCTAssertEqual(renderer.lastOffscreenRasterStats.meshUploadCount, 1)
        let editedDiffers = edited.rgba8Pixels != baseline.rgba8Pixels
        XCTAssertTrue(editedDiffers)
        fixture.advance(tick: 0, measuredFrame: 0, measuredFrames: 10_000, renderer: renderer)
        let restoredValue = await renderer.renderImage(scene: fixture.scene, camera: fixture.camera,
            size: CGSize(width: 512, height: 288), supersampleFactor: 1)
        let restored = try XCTUnwrap(restoredValue)
        let restoredMatches = restored.rgba8Pixels == baseline.rgba8Pixels
        XCTAssertTrue(restoredMatches)
        XCTAssertEqual(node.getComponent(MeshComponent.self)?.mesh.contentVersion, original.contentVersion)
    }
}

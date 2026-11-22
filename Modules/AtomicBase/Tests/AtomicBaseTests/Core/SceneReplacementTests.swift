import AtomicStreamGrid
import Metal
import XCTest
@testable import AtomicBase

/// A host that rebuilds the same model as a new scene replaces it without losing the GPU resources the
/// two share; switching to another scene still starts clean.
@MainActor
final class SceneReplacementTests: XCTestCase {
    private static let imageSize = CGSize(width: 96, height: 96)

    /// The stream grid with one cell, and a second scene drawing that same cell from the same camera:
    /// what a rebuild produces for content that did not change.
    private func makeScenes() throws -> (grid: StreamGrid, rebuilt: Scene, camera: Node) {
        let grid = try StressSceneFactory.streamGrid(scale: .ci)
        let cell = grid.cell(StreamGridCellID(column: 1, row: 1))
        grid.world.addChild(cell.root)
        grid.camera.position = cell.center + Vector3(0, 70, 0)
        grid.camera.lookAt(target: cell.center, up: Vector3(0, 0, -1))

        let rebuilt = Scene(environment: grid.scene.environment)
        let camera = rebuilt.addCamera(position: grid.camera.position, lookAt: cell.center, fov: 60)
        rebuilt.activeCamera = camera
        return (grid, rebuilt, camera)
    }

    private func render(_ scene: Scene, camera: Node, with renderer: MetalRenderer) async -> RendererStats {
        _ = await renderer.renderImage(scene: scene, camera: camera, size: Self.imageSize, supersampleFactor: 1)
        return renderer.lastOffscreenRasterStats
    }

    func testAReplacedSceneKeepsTheResourcesItShares() async throws {
        let renderer = try MetalRenderer()
        defer { renderer.teardown() }
        let loop = RenderLoop(renderer: renderer)
        let (grid, rebuilt, camera) = try makeScenes()
        let cell = grid.cell(StreamGridCellID(column: 1, row: 1))
        loop.setScene(grid.scene)
        _ = await render(grid.scene, camera: grid.camera, with: renderer)

        cell.root.removeFromParent()
        rebuilt.root.addChild(cell.root)
        loop.replaceScene(rebuilt)
        let replaced = await render(rebuilt, camera: camera, with: renderer)

        XCTAssertEqual(replaced.synchronousTextureLoadCount, 0, "the shared textures stay on the GPU")
        XCTAssertEqual(replaced.meshUploadCount, 0, "the shared meshes keep their buffers")
        XCTAssertGreaterThan(renderer.resourceCacheEntryCounts.textures, 0)
    }

    func testASetSceneStillStartsClean() async throws {
        let renderer = try MetalRenderer()
        defer { renderer.teardown() }
        let loop = RenderLoop(renderer: renderer)
        let (grid, rebuilt, camera) = try makeScenes()
        let cell = grid.cell(StreamGridCellID(column: 1, row: 1))
        loop.setScene(grid.scene)
        _ = await render(grid.scene, camera: grid.camera, with: renderer)

        cell.root.removeFromParent()
        rebuilt.root.addChild(cell.root)
        loop.setScene(rebuilt)
        let switched = await render(rebuilt, camera: camera, with: renderer)

        XCTAssertEqual(switched.synchronousTextureLoadCount, StreamGridConfiguration.texturesPerCell)
        XCTAssertEqual(switched.meshUploadCount, grid.configuration.meshesPerCell)
    }
}

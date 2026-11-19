import AtomicBase
import AtomicTerrain
import AtomicTerrainCore
import Foundation
import Testing

@MainActor
struct TerrainComponentTests {
    let extent = TerrainExtent(origin: SIMD2(1000, 2000), size: 512)
    let source = ProceduralTerrainSource(seed: 11, amplitude: 40, wavelength: 150)

    private func makeTerrain(pool: Int = 128) -> (Node, TerrainComponent) {
        var settings = TerrainComponent.Settings()
        settings.resolution = 17
        settings.poolCapacity = pool
        settings.commitsPerUpdate = 64
        settings.requestsPerUpdate = 64
        settings.maxLevel = 4
        let terrain = TerrainComponent(source: source, extent: extent, material: BasicMaterial(), settings: settings,
                                       executor: InlineTerrainPageExecutor(pagesPerCollection: 64))
        let root = Node(name: "Terrain")
        root.addComponent(terrain)
        return (root, terrain)
    }

    private func eye(_ x: Double, _ y: Double, _ z: Double) -> TerrainViewpoint {
        TerrainViewpoint(position: SIMD3(x, y, z), verticalFieldOfView: 1, viewportHeight: 1000)
    }

    /// Updates until two in a row commit and park nothing with no pages pending.
    private func converge(_ terrain: TerrainComponent, _ viewpoint: TerrainViewpoint) -> Int {
        var quiet = 0
        for update in 1...100 {
            terrain.update(viewpoint: viewpoint)
            let stats = terrain.stats
            quiet = stats.commitsLastUpdate == 0 && stats.parksLastUpdate == 0 && stats.pendingPages == 0 ? quiet + 1 : 0
            if quiet == 2 { return update }
        }
        return -1
    }

    @Test func aStillViewpointConvergesThenCommitsNothing() {
        let (root, terrain) = makeTerrain()
        #expect(root.children.count == 128, "the pool is built once, on attach")
        let viewpoint = eye(1100, 120, 2100)
        #expect(converge(terrain, viewpoint) > 0)
        let tiles = terrain.committedTiles
        #expect(tiles.count <= 96 && terrain.stats.poolExhaustions == 0, "selection stays within the pool")
        #expect(tiles.count > 4 && tiles.contains { $0.level == 4 })
        let area = tiles.reduce(0.0) { $0 + pow($1.region(in: extent).size, 2) }
        #expect(abs(area - extent.size * extent.size) < 1e-6, "the committed tiles cover the extent exactly")
        terrain.update(viewpoint: viewpoint)
        #expect(terrain.stats.commitsLastUpdate == 0)
        #expect(root.children.count == 128, "no node is added or removed")
    }

    @Test func committedVerticesFollowTheSource() throws {
        let (root, terrain) = makeTerrain()
        _ = converge(terrain, eye(1100, 120, 2100))
        var checked = 0
        for child in root.children {
            guard let mesh = child.getComponent(MeshComponent.self)?.mesh, mesh.vertices[0].position != .zero else { continue }
            for vertex in mesh.vertices.prefix(17 * 17) {
                let x = Double(child.position.x + vertex.position.x), z = Double(child.position.z + vertex.position.z)
                #expect(abs(vertex.position.y - source.height(atX: x, z: z)) < 1e-3)
                checked += 1
            }
        }
        #expect(checked > 0)
    }

    @Test func zoomingOutParksSlotsWithoutHoles() {
        let (root, terrain) = makeTerrain()
        _ = converge(terrain, eye(1100, 120, 2100))
        let near = terrain.committedTiles.count
        _ = converge(terrain, eye(1256, 50_000, 2256))
        #expect(terrain.committedTiles == [.root])
        #expect(near > 1)
        let parked = root.children.filter { child in
            child.getComponent(MeshComponent.self)!.mesh.vertices.allSatisfy { $0.position == .zero }
        }
        #expect(parked.count == 127)
    }

    @Test func theOriginOffsetMovesTilesNotVertices() {
        let (root, terrain) = makeTerrain()
        _ = converge(terrain, eye(1256, 50_000, 2256))
        let tile = root.children.first { $0.getComponent(MeshComponent.self)!.mesh.vertices[0].position != .zero }!
        #expect(tile.position == Vector3(1256, 0, 2256), "the root tile's centre")
        terrain.originOffset = SIMD3(1000, 10, 2000)
        #expect(tile.position == Vector3(256, -10, 256))
    }
}

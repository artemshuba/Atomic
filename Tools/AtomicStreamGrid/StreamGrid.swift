import AtomicBase
import Foundation

/// Size and content of a ``StreamGrid`` — the world-streaming referee fixture.
///
/// Every value is deterministic: the same configuration builds the same cells, meshes, texture bytes
/// and camera path on every run and machine. ``full`` is the measured size; ``reduced`` keeps the
/// same shape cheap enough for every `swift test`.
package struct StreamGridConfiguration: Sendable, Equatable, Codable {
    /// Cells along world X.
    package var columns: Int
    /// Cells along world Z.
    package var rows: Int
    /// Cell edge length in metres. Cell `(c, r)` covers `x ∈ [c·size, (c+1)·size)`, likewise `z`.
    package var cellSize: Float
    /// Ground-tile subdivisions per edge; the tile is a unique heightfield mesh per cell.
    package var groundSegments: Int
    /// Unique prop meshes per cell, all sharing the cell's material.
    package var propsPerCell: Int
    /// Edge of each square texture in pixels. Every cell owns an albedo and a roughness map.
    package var textureSize: Int
    /// The naive driver attaches a cell whose centre is within this horizontal distance of the camera.
    package var loadRadius: Float
    /// Ticks spent on each camera-path leg.
    package var legTicks: StreamGridLegTicks
    /// Layout seed.
    package var seed: UInt64

    package init(
        columns: Int, rows: Int, cellSize: Float, groundSegments: Int, propsPerCell: Int,
        textureSize: Int, loadRadius: Float, legTicks: StreamGridLegTicks, seed: UInt64
    ) {
        self.columns = max(6, columns)
        self.rows = max(6, rows)
        self.cellSize = cellSize
        self.groundSegments = max(1, groundSegments)
        self.propsPerCell = max(0, propsPerCell)
        self.textureSize = max(4, textureSize)
        self.loadRadius = loadRadius
        self.legTicks = legTicks
        self.seed = seed
    }

    /// The measured size: 256 cells, 1,024 unique meshes, 512 unique 512² textures.
    package static let full = StreamGridConfiguration(
        columns: 16, rows: 16, cellSize: 32, groundSegments: 32, propsPerCell: 3, textureSize: 512,
        loadRadius: 80, legTicks: StreamGridLegTicks(run: 600, turn: 120, away: 120, back: 120),
        seed: 0x5743_0001)
    /// ``full`` paced to 600 ticks — the performance gate's sample count — over the same grid,
    /// textures and legs (fixture `streamGrid`).
    package static let perfGate: StreamGridConfiguration = {
        var configuration = full
        configuration.legTicks = StreamGridLegTicks(run: 220, turn: 40, away: 60, back: 60)
        return configuration
    }()
    /// The `swift test` size: same shape, 64 cells, 64² textures, a short path.
    package static let reduced = StreamGridConfiguration(
        columns: 8, rows: 8, cellSize: 32, groundSegments: 4, propsPerCell: 3, textureSize: 64,
        loadRadius: 48, legTicks: StreamGridLegTicks(run: 30, turn: 8, away: 4, back: 4),
        seed: 0x5743_0001)

    /// Textures each cell owns (albedo + roughness).
    package static let texturesPerCell = 2
    /// Meshes each cell owns (ground tile + props).
    package var meshesPerCell: Int { 1 + propsPerCell }
    /// Total cells.
    package var cellCount: Int { columns * rows }

    /// Stable key naming this configuration's generated texture set.
    package var assetKey: String {
        "c\(columns)x\(rows)-t\(textureSize)-s\(String(seed, radix: 16))"
    }
}

/// Tick counts for the legs of ``StreamGridCameraPath``.
package struct StreamGridLegTicks: Sendable, Equatable, Codable {
    /// Each straight run: outbound, and back after the U-turn.
    package var run: Int
    /// The U-turn between the runs.
    package var turn: Int
    /// The hold after teleporting away.
    package var away: Int
    /// The hold after teleporting back.
    package var back: Int

    package init(run: Int, turn: Int, away: Int, back: Int) {
        self.run = max(2, run)
        self.turn = max(1, turn)
        self.away = max(1, away)
        self.back = max(1, back)
    }
}

/// Grid coordinates of one cell.
package struct StreamGridCellID: Hashable, Sendable, Comparable, CustomStringConvertible {
    package let column: Int
    package let row: Int

    package init(column: Int, row: Int) {
        self.column = column
        self.row = row
    }

    package static func < (lhs: Self, rhs: Self) -> Bool {
        (lhs.row, lhs.column) < (rhs.row, rhs.column)
    }

    package var description: String { "(\(column),\(row))" }
}

/// One streamable cell: a detached subtree a driver attaches to and detaches from the world.
@MainActor
package final class StreamGridCell {
    package let id: StreamGridCellID
    /// World-space footprint, from the ground's lowest point to the tallest prop.
    package let bounds: AxisAlignedBoundingBox
    /// The cell subtree. Never attached by the grid itself.
    package let root: Node
    /// The cell's own textures, in material-slot order (albedo, roughness).
    package let textures: [TextureReference]
    /// The cell's own meshes (ground first).
    package let meshes: [Mesh]

    init(id: StreamGridCellID, bounds: AxisAlignedBoundingBox, root: Node,
         textures: [TextureReference], meshes: [Mesh]) {
        self.id = id
        self.bounds = bounds
        self.root = root
        self.textures = textures
        self.meshes = meshes
    }

    /// Horizontal centre of the cell at ground level.
    package var center: Vector3 { Vector3(bounds.center.x, 0, bounds.center.z) }

    /// Bytes of this cell's vertex and index data, the mesh share of its first upload.
    package var meshByteCount: Int {
        meshes.reduce(0) {
            $0 + $1.vertices.count * MemoryLayout<Vertex>.stride + $1.indices.count * MemoryLayout<UInt32>.stride
        }
    }

    /// Whether the cell subtree is currently in a scene graph.
    package var isAttached: Bool { root.parent != nil }
}

/// The world-streaming referee fixture: a deterministic grid of cells, each with unique meshes and
/// unique file-backed textures, plus a scene that holds only the camera and the sun. Cells start
/// detached; a driver attaches them under ``world``.
///
/// Textures are real PNG files (``StreamGridAssets``), so a renderer that loads them pays real disk
/// I/O and decode. Meshes are built in memory once per grid and kept by the cells, so re-attaching a
/// cell re-uses the same mesh identities: any second upload or decode is the renderer's doing.
@MainActor
package final class StreamGrid {
    package let configuration: StreamGridConfiguration
    package let assets: StreamGridAssets
    package let scene: Scene
    /// Parent of every attached cell.
    package let world: Node
    package let camera: Node
    package let sun: Node
    /// Cells in row-major order (`row * columns + column`).
    package let cells: [StreamGridCell]

    package init(assets: StreamGridAssets) {
        let configuration = assets.configuration
        self.configuration = configuration
        self.assets = assets
        scene = Scene(environment: SceneEnvironment(
            background: .color(Vector3(0.36, 0.46, 0.58)),
            ambientLight: .color(Vector3(0.16, 0.17, 0.2))))
        let path = StreamGridCameraPath(configuration: configuration)
        camera = scene.addCamera(name: "Survey camera", position: Vector3(0, path.surveyHeight, 0),
                                 fov: StreamGridCameraPath.fieldOfView, near: 1, far: path.surveyHeight * 3)
        path.apply(path.sample(at: 0), to: camera)
        sun = scene.addLight(name: "Sun", type: .directional, intensity: 2.5, castsShadows: true,
                             rotation: Vector3(-0.9, 0.55, 0))
        world = scene.addNode(name: "Stream world")
        var cells: [StreamGridCell] = []
        cells.reserveCapacity(configuration.cellCount)
        for row in 0..<configuration.rows {
            for column in 0..<configuration.columns {
                cells.append(Self.makeCell(StreamGridCellID(column: column, row: row), assets: assets))
            }
        }
        self.cells = cells
    }

    package func cell(_ id: StreamGridCellID) -> StreamGridCell {
        cells[id.row * configuration.columns + id.column]
    }

    /// World-space centre of a cell at ground level.
    package func center(of id: StreamGridCellID) -> Vector3 {
        let size = configuration.cellSize
        return Vector3((Float(id.column) + 0.5) * size, 0, (Float(id.row) + 0.5) * size)
    }

    // MARK: Content

    /// Ground height at a world position: smooth, continuous across cell borders, so the tiles join.
    nonisolated static func groundHeight(x: Float, z: Float) -> Float {
        1.6 * sin(x * 0.045) * cos(z * 0.038) + 0.7 * sin((x + z) * 0.11)
    }

    private static func groundNormal(x: Float, z: Float) -> Vector3 {
        let e: Float = 0.25
        let dx = groundHeight(x: x + e, z: z) - groundHeight(x: x - e, z: z)
        let dz = groundHeight(x: x, z: z + e) - groundHeight(x: x, z: z - e)
        return Vector3(-dx, 2 * e, -dz).normalized()
    }

    private static func makeCell(_ id: StreamGridCellID, assets: StreamGridAssets) -> StreamGridCell {
        let configuration = assets.configuration
        let size = configuration.cellSize
        let origin = Vector3(Float(id.column) * size, 0, Float(id.row) * size)
        var rng = StreamGridRandom(seed: configuration.seed &+ UInt64(id.row * configuration.columns + id.column) &* 0x9E37)
        let root = Node(name: "Cell \(id.column),\(id.row)")
        root.position = origin

        let textures = assets.textures(for: id)
        let material = TextureMaterial(diffuse: textures[0], roughnessTexture: textures[1], roughness: 1)

        // Ground: a heightfield tile in cell-local coordinates, unique per cell.
        let segments = configuration.groundSegments
        var vertices: [Vertex] = []
        vertices.reserveCapacity((segments + 1) * (segments + 1))
        for z in 0...segments {
            for x in 0...segments {
                let local = Vector3(Float(x) / Float(segments) * size, 0, Float(z) / Float(segments) * size)
                let worldX = origin.x + local.x, worldZ = origin.z + local.z
                vertices.append(Vertex(
                    position: Vector3(local.x, groundHeight(x: worldX, z: worldZ), local.z),
                    color: Vector3(1, 1, 1), normal: groundNormal(x: worldX, z: worldZ),
                    uv: Vector2(Float(x) / Float(segments), Float(z) / Float(segments))))
            }
        }
        var indices: [UInt32] = []
        indices.reserveCapacity(segments * segments * 6)
        let stride = UInt32(segments + 1)
        for z in 0..<segments {
            for x in 0..<segments {
                let a = UInt32(z) * stride + UInt32(x), b = a + 1, d = a + stride, c = d + 1
                indices += [a, c, b, a, d, c]
            }
        }
        let ground = Mesh(vertices: vertices, indices: indices)
        var meshes = [ground]
        let groundNode = Node(name: "Ground")
        groundNode.addComponent(MeshComponent(mesh: ground, material: material, castsShadows: true))
        root.addChild(groundNode)

        var maxY = vertices.map(\.position.y).max() ?? 0
        let minY = vertices.map(\.position.y).min() ?? 0
        let unitCube = Primitives.cube(size: 1)
        for index in 0..<configuration.propsPerCell {
            let extent = Vector3(rng.float(1.5...4), rng.float(2...9), rng.float(1.5...4))
            let prop = Mesh(vertices: unitCube.vertices.map { vertex in
                var scaled = vertex
                scaled.position = Vector3(vertex.position.x * extent.x, vertex.position.y * extent.y,
                                          vertex.position.z * extent.z)
                scaled.uv = Vector2(vertex.uv.x * extent.x * 0.25, vertex.uv.y * extent.y * 0.25)
                return scaled
            }, indices: unitCube.indices)
            meshes.append(prop)
            let local = Vector3(rng.float(0.15...0.85) * size, 0, rng.float(0.15...0.85) * size)
            let baseY = groundHeight(x: origin.x + local.x, z: origin.z + local.z)
            let node = Node(name: "Prop \(index)")
            node.position = Vector3(local.x, baseY + extent.y * 0.5 - 0.2, local.z)
            node.rotation = Vector3(0, rng.float(0...Float.pi), 0)
            node.addComponent(MeshComponent(mesh: prop, material: material, castsShadows: true))
            root.addChild(node)
            maxY = max(maxY, baseY + extent.y)
        }
        let bounds = AxisAlignedBoundingBox(
            min: Vector3(origin.x, minY, origin.z), max: Vector3(origin.x + size, maxY, origin.z + size))
        return StreamGridCell(id: id, bounds: bounds, root: root, textures: textures, meshes: meshes)
    }
}

/// SplitMix64: a small seedable generator so the layout is reproducible across runs and machines.
struct StreamGridRandom: RandomNumberGenerator {
    private var state: UInt64

    init(seed: UInt64) { state = seed }

    mutating func next() -> UInt64 {
        state &+= 0x9E37_79B9_7F4A_7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
        z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
        return z ^ (z >> 31)
    }

    mutating func float(_ range: ClosedRange<Float>) -> Float {
        let unit = Float(next() >> 40) / Float(1 << 24)
        return range.lowerBound + unit * (range.upperBound - range.lowerBound)
    }
}

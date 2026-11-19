import AtomicBase
import AtomicTerrainCore
import Foundation
import QuartzCore
import simd

/// Counters for one terrain, refreshed by every ``TerrainComponent/update(viewpoint:)``.
public struct TerrainStats: Sendable, Equatable {
    /// Tiles on screen.
    public var committedTiles = 0
    /// Tiles written into slots by the last update.
    public var commitsLastUpdate = 0
    /// Slots emptied by the last update.
    public var parksLastUpdate = 0
    /// Tiles written since the component was created.
    public var totalCommits = 0
    /// Pages requested and not built yet.
    public var pendingPages = 0
    /// Pages in the cache.
    public var residentPages = 0
    /// Updates that wanted a slot when none was free.
    public var poolExhaustions = 0
}

/// Terrain on screen: a fixed pool of tile nodes that follows a quadtree selection.
///
/// Attach it to a node at the terrain's frame (no rotation or scale). It builds `poolCapacity` child
/// nodes once, each with one fixed-topology mesh — a `resolution²` grid plus a skirt ring that hides
/// cracks between levels — and the host's material. Every ``update(viewpoint:)`` collects finished
/// pages, selects tiles by screen-space error, requests missing pages and commits at most
/// `commitsPerUpdate` tiles by rewriting a slot's vertices in place
/// (`Mesh.mutateVertices(conservativeBounds:_:)`) and moving its node. Meshes never change identity or
/// topology and no node is added or removed after the pool is built, so a moving camera costs vertex
/// uploads, not scene rebuilds. A tile is released only once committed tiles cover its ground, so the
/// terrain never shows a hole; with a still viewpoint it converges and then commits nothing.
///
/// Vertices are relative to each tile's centre; the tile node sits at that centre minus
/// ``originOffset``, so a host with a floating origin moves the terrain by updating transforms only.
/// Vertex `uv` runs across the tile (onto the page texel centres when pages are on), `uv1` across the
/// whole extent (0…1).
///
/// With `Settings.pageResolution` above 0 every tile also gets baked pages (``TerrainShadingPage``): a
/// normal page, so shading no longer depends on the geometry level, and with a ``TerrainSurface`` an
/// albedo page composited from its layers. Each slot then draws with its own `TextureMaterial` (the
/// host material's surface values, the pages as its maps) and vertex normals point straight up.
@MainActor
public final class TerrainComponent: ComponentAttachable {
    public struct Settings: Sendable {
        /// Grid samples per tile side (vertices per side).
        public var resolution = 65
        /// Tile nodes in the pool. Selection holds at most three quarters of them, leaving the rest for
        /// tiles on their way out, so a small pool coarsens the far ground rather than leaving holes.
        public var poolCapacity = 256
        /// Tiles written per update.
        public var commitsPerUpdate = 16
        /// Pages requested per update.
        public var requestsPerUpdate = 32
        /// Projected error, in pixels, above which a tile splits.
        public var pixelError: Double = 1.5
        public var mergeFactor: Double = 0.7
        /// Deepest quadtree level; `nil` stops where the tile grid reaches `sampleSpacing`.
        public var maxLevel: Int?
        /// The source's own sample spacing, metres: below it, deeper levels add no detail.
        public var sampleSpacing: Double = 1
        public var pageBudgetBytes = 64 << 20
        public var castsShadows = true
        /// Texels per side of each tile's shading pages; 0 keeps vertex normals and the host material.
        public var pageResolution = 0

        public init() {}
    }

    public weak var node: Node?
    /// Driven explicitly (``update(viewpoint:)``, ``drive(from:camera:viewportHeight:)``).
    public var wantsFixedUpdate: Bool { false }

    public let extent: TerrainExtent
    public let source: any TerrainHeightSource
    public let settings: Settings
    /// The world position that sits at the terrain node's local origin (a floating-origin offset).
    public var originOffset: SIMD3<Double> = .zero {
        didSet { for index in slots.indices { place(index) } }
    }
    public private(set) var stats = TerrainStats()
    /// The tiles currently on screen.
    public var committedTiles: Set<TerrainTileAddress> { Set(committed.keys) }

    private struct Slot {
        let node: Node
        let component: MeshComponent
        var mesh: Mesh
        var address: TerrainTileAddress?
        /// The slot's page textures, when pages are on.
        var albedo: DynamicTextureAsset?
        var normal: DynamicTextureAsset?
    }

    /// The layers the albedo pages are baked from, if any.
    public let surface: TerrainSurface?
    private let material: any Material
    private let selector: TerrainSelector
    private let cache: TerrainPageCache
    private let executor: any TerrainPageExecutor
    private var slots: [Slot] = []
    private var committed: [TerrainTileAddress: Int] = [:]
    private var lastSelection: Set<TerrainTileAddress> = []
    private let skirtStart: Int

    /// - Parameters:
    ///   - material: The tiles' material; with pages on, its surface values are copied into each slot's
    ///     `TextureMaterial`.
    ///   - surface: Layers for the albedo pages (needs `Settings.pageResolution` above 0).
    ///   - executor: Where pages are built; a concurrent executor by default.
    public init(source: any TerrainHeightSource, extent: TerrainExtent, material: any Material,
                surface: TerrainSurface? = nil, settings: Settings = Settings(),
                executor: (any TerrainPageExecutor)? = nil) {
        precondition(settings.resolution >= 3 && settings.poolCapacity > 0, "invalid terrain settings")
        precondition(surface == nil || settings.pageResolution > 1, "a surface needs pages")
        self.surface = surface
        self.source = source
        self.extent = extent
        self.material = material
        self.settings = settings
        let maxLevel = settings.maxLevel ?? TerrainSelector.finestLevel(
            extentSize: extent.size, resolution: settings.resolution, sampleSpacing: settings.sampleSpacing)
        selector = TerrainSelector(extent: extent, maxLevel: maxLevel, pixelError: settings.pixelError,
                                   mergeFactor: settings.mergeFactor)
        cache = TerrainPageCache(byteBudget: settings.pageBudgetBytes)
        self.executor = executor ?? ConcurrentTerrainPageExecutor()
        skirtStart = settings.resolution * settings.resolution
    }

    public func onAttach() {
        guard slots.isEmpty, let node else { return }
        let template = Self.templateMesh(resolution: settings.resolution)
        let pages = settings.pageResolution
        for index in 0..<settings.poolCapacity {
            let child = Node(name: "Terrain tile \(index)")
            var albedo: DynamicTextureAsset?, normal: DynamicTextureAsset?
            var look = material
            if pages > 1 {
                // Flat up normals until the tile's first page lands.
                var flat = [UInt8](repeating: 255, count: pages * pages * 4)
                for texel in 0..<(pages * pages) { flat[texel * 4] = 128; flat[texel * 4 + 1] = 128 }
                let normalPage = DynamicTextureAsset(width: pages, height: pages, initialBytes: flat)
                let albedoPage = surface.map { _ in
                    DynamicTextureAsset(width: pages, height: pages,
                                        initialBytes: [UInt8](repeating: 128, count: pages * pages * 4))
                }
                look = Self.pageMaterial(template: material, albedo: albedoPage, normal: normalPage)
                albedo = albedoPage
                normal = normalPage
            }
            let component = MeshComponent(mesh: template, material: look, isSelectable: false,
                                          castsShadows: settings.castsShadows)
            child.addComponent(component)
            node.addChild(child)
            slots.append(Slot(node: child, component: component, mesh: template, address: nil,
                              albedo: albedo, normal: normal))
        }
    }

    /// The source's height at a world position.
    public func height(atX x: Double, z: Double) -> Float { source.height(atX: x, z: z) }

    // MARK: Updating

    /// A viewpoint for `camera` (a node with a `CameraComponent`) in this terrain's world coordinates.
    public func viewpoint(camera: Node, viewportHeight: Double) -> TerrainViewpoint {
        let eye = camera.worldPosition
        let frame = node?.worldPosition ?? .zero
        let fov = camera.getComponent(CameraComponent.self).map { Double($0.fieldOfViewYRadians) } ?? .pi / 3
        return TerrainViewpoint(
            position: SIMD3(Double(eye.x - frame.x), Double(eye.y - frame.y), Double(eye.z - frame.z)) + originOffset,
            verticalFieldOfView: fov, viewportHeight: viewportHeight)
    }

    /// Advances the terrain toward the right tiles for `viewpoint`.
    public func update(viewpoint: TerrainViewpoint) {
        for page in executor.collect() { cache.insert(page) }
        // A quarter of the pool stays free for tiles on their way out during transitions.
        let selection = selector.select(viewpoint: viewpoint, previous: lastSelection,
                                        maxTiles: max(1, settings.poolCapacity * 3 / 4), page: cache.page)
        lastSelection = selection.tiles
        for address in selection.missingPages.prefix(settings.requestsPerUpdate) {
            let extent = self.extent, resolution = settings.resolution, source = self.source
            let shading = settings.pageResolution > 1 ? (resolution: settings.pageResolution, surface: surface) : nil
            executor.request(address) {
                TerrainPage.build(address, extent: extent, resolution: resolution, source: source, shading: shading)
            }
        }

        var commits = 0, parks = 0
        let additions = selection.tiles.subtracting(committed.keys).sorted {
            selector.distanceForOrdering(from: viewpoint.position, to: $0) < selector.distanceForOrdering(from: viewpoint.position, to: $1)
        }
        for address in additions.prefix(settings.commitsPerUpdate) {
            guard let slot = slots.firstIndex(where: { $0.address == nil }) else {
                stats.poolExhaustions += 1
                break
            }
            guard let page = cache.peek(address) else { continue }
            write(page, into: slot)
            committed[address] = slot
            commits += 1
        }
        // Release tiles that left the selection once committed tiles cover their ground.
        let shown = Set(committed.keys).intersection(selection.tiles)
        var ancestorsOfShown = Set<TerrainTileAddress>()
        for tile in shown {
            var ancestor = tile.parent
            while let node = ancestor, ancestorsOfShown.insert(node).inserted { ancestor = node.parent }
        }
        func covered(_ address: TerrainTileAddress) -> Bool {
            if shown.contains(address) { return true }
            var ancestor = address.parent
            while let node = ancestor {
                if shown.contains(node) { return true }
                ancestor = node.parent
            }
            return ancestorsOfShown.contains(address) && address.children.allSatisfy(covered)
        }
        for (address, slot) in committed where !selection.tiles.contains(address) && covered(address) {
            park(slot)
            committed[address] = nil
            parks += 1
        }
        cache.setPinned(Set(committed.keys).union(selection.tiles))
        stats.committedTiles = committed.count
        stats.commitsLastUpdate = commits
        stats.parksLastUpdate = parks
        stats.totalCommits += commits
        stats.pendingPages = executor.pendingCount
        stats.residentPages = cache.count
    }

    /// Updates once per presented frame from `camera`. Keep the returned subscription alive.
    public func drive(from runtime: SceneRuntime, camera: Node, viewportHeight: Double = 1080) -> EventSubscription {
        runtime.addRenderObserver { [weak self, weak camera] in
            guard let self, let camera else { return }
            self.update(viewpoint: self.viewpoint(camera: camera, viewportHeight: viewportHeight))
        }
    }

    // MARK: Slots

    private func write(_ page: TerrainPage, into index: Int) {
        let resolution = settings.resolution
        let region = page.address.region(in: extent)
        let half = region.size / 2
        let spacing = Float(page.spacing)
        let skirt = max(spacing, 2 * page.geometricError)
        let extent = self.extent
        let pageTexels = Float(page.shading?.resolution ?? 0)
        /// Tile position 0…1 onto the page's texel centres (or unchanged without pages).
        func pageCoordinate(_ t: Float) -> Float {
            pageTexels > 1 ? (t * (pageTexels - 1) + 0.5) / pageTexels : t
        }
        slots[index].address = page.address
        let bounds = AxisAlignedBoundingBox(min: Vector3(Float(-half), page.minHeight - skirt, Float(-half)),
                                            max: Vector3(Float(half), page.maxHeight, Float(half)))
        slots[index].mesh.mutateVertices(conservativeBounds: bounds) { vertices in
            for j in 0..<resolution {
                for i in 0..<resolution {
                    let h = page.height(i: i, j: j)
                    let dx = (page.height(i: i + 1, j: j) - page.height(i: i - 1, j: j)) / (2 * spacing)
                    let dz = (page.height(i: i, j: j + 1) - page.height(i: i, j: j - 1)) / (2 * spacing)
                    let normal = pageTexels > 1 ? SIMD3<Float>(0, 1, 0) : simd_normalize(SIMD3<Float>(-dx, 1, -dz))
                    let local = SIMD2(Double(i) * page.spacing, Double(j) * page.spacing)
                    let world = region.origin + local
                    vertices[j * resolution + i].position = Vector3(Float(local.x - half), h, Float(local.y - half))
                    vertices[j * resolution + i].normal = Vector3(normal.x, normal.y, normal.z)
                    vertices[j * resolution + i].uv = Vector2(pageCoordinate(Float(i) / Float(resolution - 1)),
                                                              pageCoordinate(Float(j) / Float(resolution - 1)))
                    vertices[j * resolution + i].uv1 = Vector2(Float((world.x - extent.origin.x) / extent.size),
                                                               Float((world.y - extent.origin.y) / extent.size))
                }
            }
            // Skirt: a copy of the border ring hanging below it.
            for (ring, grid) in Self.borderRing(resolution: resolution).enumerated() {
                var vertex = vertices[grid]
                vertex.position.y -= skirt
                vertices[skirtStart + ring] = vertex
            }
        }
        slots[index].component.mesh = slots[index].mesh
        if let pages = page.shading {
            slots[index].normal?.replaceSlice(pages.normal)
            if let albedo = pages.albedo { slots[index].albedo?.replaceSlice(albedo) }
        }
        place(index)
    }

    /// A slot's material with pages: the template's surface values, the pages as its maps.
    private static func pageMaterial(template: any Material, albedo: DynamicTextureAsset?,
                                     normal: DynamicTextureAsset) -> TextureMaterial {
        let surface: SurfaceProperties
        switch template {
        case let textured as TextureMaterial: surface = textured.surface
        case let basic as BasicMaterial: surface = basic.surface
        default: surface = SurfaceProperties()
        }
        return TextureMaterial(diffuse: albedo.map { .dynamic($0, colorEncoding: .sRGB) },
                               normal: .dynamic(normal, colorEncoding: .linear),
                               cullMode: template.cullMode, surface: surface)
    }

    /// Empties a slot: every vertex at its centre, so it draws nothing and bounds nothing.
    private func park(_ index: Int) {
        slots[index].address = nil
        let point = AxisAlignedBoundingBox(min: .zero, max: .zero)
        slots[index].mesh.mutateVertices(conservativeBounds: point) { vertices in
            for vertex in vertices.indices { vertices[vertex].position = .zero }
        }
        slots[index].component.mesh = slots[index].mesh
    }

    private func place(_ index: Int) {
        guard let address = slots[index].address else { return }
        let region = address.region(in: extent)
        let center = region.origin + SIMD2(repeating: region.size / 2)
        slots[index].node.position = Vector3(Float(center.x - originOffset.x), Float(-originOffset.y),
                                             Float(center.y - originOffset.z))
    }

    /// Grid indices around the border, counter-clockwise seen from above.
    private static func borderRing(resolution r: Int) -> [Int] {
        var ring = [Int]()
        for i in 0..<(r - 1) { ring.append(i) }                          // z = 0 edge
        for j in 0..<(r - 1) { ring.append(j * r + r - 1) }              // x = max edge
        for i in stride(from: r - 1, to: 0, by: -1) { ring.append((r - 1) * r + i) } // z = max edge
        for j in stride(from: r - 1, to: 0, by: -1) { ring.append(j * r) }          // x = 0 edge
        return ring
    }

    /// The fixed topology every slot shares: the grid, then the skirt ring (two-sided).
    private static func templateMesh(resolution r: Int) -> Mesh {
        let ring = borderRing(resolution: r)
        let vertexCount = r * r + ring.count
        let vertices = [AtomicBase.Vertex](repeating: AtomicBase.Vertex(position: .zero, color: Vector3(1, 1, 1)),
                                           count: vertexCount)
        var indices = [UInt32]()
        indices.reserveCapacity(6 * (r - 1) * (r - 1) + 12 * ring.count)
        for j in 0..<(r - 1) {
            for i in 0..<(r - 1) {
                let a = UInt32(j * r + i), b = a + 1, c = a + UInt32(r), d = c + 1
                indices += [a, c, b, b, c, d]
            }
        }
        let skirtStart = r * r
        for k in 0..<ring.count {
            let p = UInt32(ring[k]), q = UInt32(ring[(k + 1) % ring.count])
            let ps = UInt32(skirtStart + k), qs = UInt32(skirtStart + (k + 1) % ring.count)
            indices += [p, q, qs, p, qs, ps, p, qs, q, p, ps, qs]
        }
        return Mesh(vertices: vertices, indices: indices)
    }
}

extension TerrainSelector {
    /// Distance from a point to a tile's ground region (heights ignored), for commit ordering.
    func distanceForOrdering(from point: SIMD3<Double>, to tile: TerrainTileAddress) -> Double {
        let region = tile.region(in: extent)
        let dx = max(region.origin.x - point.x, 0, point.x - (region.origin.x + region.size))
        let dz = max(region.origin.y - point.z, 0, point.z - (region.origin.y + region.size))
        return (dx * dx + dz * dz).squareRoot()
    }
}

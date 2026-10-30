import AtomicStreamGrid
import Foundation
@testable import AtomicBase

/// Deterministic, in-memory stress-scene generator for the scalability baselines.
///
/// Every fixture is built procedurally from a fixed seed so runs are reproducible and no
/// multi-megabyte assets are committed. Each fixture is sized by a ``StressSceneFactory/Scale``
/// so the same generator drives both the full-size perf report
/// (`ATOMIC_PERF_REPORT=1 swift test --filter ScaleBaselineTests`) and the cheap CI functional
/// check (a reduced scale that still exercises the same code path).
///
/// The fixtures map 1:1 onto the engine's scale targets:
/// `grid10k` → T1 (many objects), `tris5m` → T2 (heavy geometry), `lights512` → T3 (many lights),
/// `farfield10km` → T4 (big worlds), `deepHierarchy50k` → T6 (editor at scale).
///
/// - Note: Lives in the test target, not `AtomicBase`: these are regression/measurement fixtures,
///   not a reusable engine capability.
/// - Note: `@MainActor`-isolated because `Scene`'s imperative building helpers (`addMesh`, `addNode`,
///   …) are, and the fixtures build scenes directly. The tests that drive them are `@MainActor` too.
@MainActor
enum StressSceneFactory {

    // MARK: - Scale

    /// A fraction of a fixture's nominal (full) size, in `0 < value ≤ 1`.
    ///
    /// The perf report uses ``full`` (100%); plain `swift test` uses a sharply reduced scale so the
    /// same fixture builds and renders quickly while still asserting only functional correctness —
    /// never wall-clock timing.
    struct Scale: Equatable {
        /// Fraction of the nominal fixture size (clamped to `0 < value ≤ 1`).
        let value: Double

        /// Creates a scale, clamping to `(0, 1]`.
        init(_ value: Double) {
            self.value = min(1, max(0.0001, value))
        }

        /// The full-size fixture used for the recorded baseline numbers.
        static let full = Scale(1.0)
        /// The cheap CI size (~2% of full) — enough to exercise the path, fast enough for every run.
        static let ci = Scale(0.02)

        /// Scales a nominal count, never dropping below `1` so the fixture is never empty.
        func count(_ nominal: Int) -> Int {
            max(1, Int((Double(nominal) * value).rounded()))
        }
    }

    // MARK: - Deterministic PRNG

    /// Small seedable PRNG (SplitMix64) so fixture layout is reproducible across runs and machines.
    /// Mirrors the generator used by `ProceduralStarfield`/`ParticleEmitterComponent`; kept local so
    /// the factory has no hidden dependency on private engine internals.
    private struct SplitMix64: RandomNumberGenerator {
        private var state: UInt64
        init(seed: UInt64) { state = seed }
        mutating func next() -> UInt64 {
            state &+= 0x9E37_79B9_7F4A_7C15
            var z = state
            z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
            z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
            return z ^ (z >> 31)
        }
    }

    private static func randomFloat(in range: ClosedRange<Float>, using rng: inout SplitMix64) -> Float {
        let unit = Float(rng.next() >> 11) * (1.0 / Float(1 << 53))
        return range.lowerBound + unit * (range.upperBound - range.lowerBound)
    }

    // MARK: - Fixtures

    /// A summary of what a built fixture actually contains, for the perf-report header and for
    /// asserting the CI-reduced build is non-trivial without hard-coding sizes in the test.
    struct FixtureInfo: Equatable {
        var meshInstances: Int = 0
        var uniqueMeshes: Int = 0
        var uniqueMaterials: Int = 0
        var meshMaterialCombinations: Int = 0
        var triangles: Int = 0
        var lights: Int = 0
        var nodes: Int = 0
    }

    /// A built fixture: its scene plus a description of its contents.
    struct Fixture {
        let scene: Scene
        let info: FixtureInfo
    }

    /// The stress fixtures. `rawValue` is the row label used in `PERFORMANCE_BASELINES.md`.
    enum Kind: String, CaseIterable {
        case grid10k
        case grid10kMovers
        case tris5m
        case lights512
        case farfield10km
        case deepHierarchy50k
    }

    /// Builds the requested fixture at `scale`. Deterministic for a given `(kind, scale)`.
    static func make(_ kind: Kind, scale: Scale) -> Fixture {
        switch kind {
        case .grid10k: return makeGrid10k(scale: scale)
        case .grid10kMovers: return makeGrid10kMovers(scale: scale).fixture
        case .tris5m: return makeTris5m(scale: scale)
        case .lights512: return makeLights512(scale: scale)
        case .farfield10km: return makeFarfield10km(scale: scale)
        case .deepHierarchy50k: return makeDeepHierarchy50k(scale: scale)
        }
    }

    /// The default fraction of `grid10kMovers` instances that move each frame (a "handful of dynamic
    /// objects in a large mostly-static world").
    static let defaultMovingFraction = 0.02

    /// A `grid10kMovers` build plus the specific nodes designated as per-frame movers, so a baseline
    /// test can animate exactly the moving fraction and measure the incremental-index cost.
    struct MoverFixture {
        let fixture: Fixture
        /// Nodes the test should re-position each frame (a fraction of the grid).
        let movers: [Node]
    }

    /// `grid10k` (T1 layout) with a configurable fraction of instances marked as per-frame movers.
    /// This is the workload the incremental `SceneRenderIndex` targets: N movers in an M-entry scene.
    /// The scene itself is
    /// identical in shape to `grid10k`; the mover set is just a deterministic subset by index.
    static func makeGrid10kMovers(scale: Scale, movingFraction: Double = defaultMovingFraction) -> MoverFixture {
        let built = makeGrid10k(scale: scale)
        let scene = built.scene
        // Collect mesh nodes in creation order, then pick an evenly-spaced subset as movers so they are
        // spread across the grid (worst case for the BVH refit's ancestor-chain spread).
        var meshNodes: [Node] = []
        meshNodes.reserveCapacity(built.info.meshInstances)
        var stack: [Node] = [scene.root]
        while let node = stack.popLast() {
            if node.getComponent(MeshComponent.self) != nil { meshNodes.append(node) }
            stack.append(contentsOf: node.children)
        }
        // Sort by name suffix so the mover subset is deterministic regardless of traversal order.
        meshNodes.sort { ($0.name) < ($1.name) }
        let moverCount = max(1, Int((Double(meshNodes.count) * min(1, max(0, movingFraction))).rounded()))
        let stride = max(1, meshNodes.count / moverCount)
        var movers: [Node] = []
        var i = 0
        while i < meshNodes.count && movers.count < moverCount {
            movers.append(meshNodes[i])
            i += stride
        }
        return MoverFixture(fixture: built, movers: movers)
    }

    /// A built rigged-crowd fixture plus the root of each articulated rig, so a measurement can drive
    /// the rigs the way a host animates them: move the root, let the hierarchy inherit.
    struct RiggedCrowdFixture {
        let fixture: Fixture
        /// One node per rig — the node a host would drive. Its descendants inherit the transform.
        let rigRoots: [Node]
        /// Every joint under every rig root, so a measurement can also drive joints individually.
        let rigJoints: [Node]
        /// The shadow-casting sun, so a measurement can switch it between shadow techniques.
        let sun: Node
    }

    /// A crowd of small articulated rigs walking through a field of static props, lit by a
    /// **shadow-casting** directional light.
    ///
    /// This exists because `grid10k` cannot see two costs a real animated scene pays. Its instances are
    /// flat, so it never propagates a transform down a hierarchy — a rig moves one root and dirties
    /// every joint beneath it. And its directional light does not cast, so the shadow caster set,
    /// shadow-map fitting, and the scalar per-item shadow encoding never run. A workload of many small
    /// moving hierarchies under a sun is a distinct shape, not a bigger `grid10k`.
    ///
    /// Nominal full size: 2,000 static props plus 300 rigs of 20 joints (6,000 animated nodes).
    static func makeRiggedCrowd(
        scale: Scale,
        rigCount: Int = 300,
        jointsPerRig: Int = 20,
        staticPropCount: Int = 2_000
    ) -> RiggedCrowdFixture {
        let rigs = max(1, scale.count(rigCount))
        let joints = max(1, jointsPerRig)
        let props = max(1, scale.count(staticPropCount))
        var rng = SplitMix64(seed: 0xC0FFEE_C0FFEE)

        let scene = Scene()
        scene.addCamera(
            position: Vector3(0, 26, 60), lookAt: Vector3(0, 0, 0), fov: 65, far: 800)
        // Casting sun: the caster set, the cascade fit, and the shadow encode all become live work.
        let sunNode = scene.addLight(
            type: .directional,
            intensity: 3,
            castsShadows: true,
            rotation: Vector3(-0.85, 0.5, 0))
        scene.environment = SceneEnvironment(
            background: .color(Vector3(0.35, 0.45, 0.55)),
            ambientLight: .color(Vector3(0.08, 0.09, 0.11)))

        // A small shared palette: many small objects over few mesh and material identities is the shape
        // this workload has, and it keeps the draw path batching rather than measuring mesh variety.
        let propMeshes = (0..<8).map { index in
            Primitives.cube(size: 0.6 + Float(index) * 0.12)
        }
        let jointMesh = Primitives.cube(size: 0.22)
        let propMaterials: [any Material] = (0..<4).map { index in
            BasicMaterial(color: Vector3(0.28 + Float(index) * 0.12, 0.34, 0.24))
        }
        let rigMaterial = BasicMaterial(color: Vector3(0.72, 0.58, 0.42))

        let fieldExtent: Float = 90
        var info = FixtureInfo()
        for index in 0..<props {
            let mesh = propMeshes[index % propMeshes.count]
            scene.addMesh(
                name: "prop\(index)",
                mesh: mesh,
                material: propMaterials[index % propMaterials.count],
                position: Vector3(
                    randomFloat(in: -fieldExtent...fieldExtent, using: &rng),
                    0.3,
                    randomFloat(in: -fieldExtent...fieldExtent, using: &rng))
            )
            info.meshInstances += 1
            info.triangles += mesh.indices.count / 3
        }

        // Each rig is a chain: root -> joint0 -> joint1 -> ... Moving the root propagates down the whole
        // chain, which is the cost a flat fixture cannot express.
        var rigRoots: [Node] = []
        var rigJoints: [Node] = []
        rigRoots.reserveCapacity(rigs)
        rigJoints.reserveCapacity(rigs * joints)
        for rigIndex in 0..<rigs {
            let root = Node(name: "rig\(rigIndex)")
            root.position = Vector3(
                randomFloat(in: -fieldExtent...fieldExtent, using: &rng),
                0,
                randomFloat(in: -fieldExtent...fieldExtent, using: &rng))
            scene.root.addChild(root)
            rigRoots.append(root)

            var parent = root
            for jointIndex in 0..<joints {
                let joint = Node(name: "rig\(rigIndex).joint\(jointIndex)")
                joint.position = Vector3(0, 0.25, 0)
                let component = MeshComponent(mesh: jointMesh, material: rigMaterial)
                joint.addComponent(component)
                parent.addChild(joint)
                parent = joint
                rigJoints.append(joint)
                info.meshInstances += 1
                info.triangles += jointMesh.indices.count / 3
            }
        }

        info.uniqueMeshes = propMeshes.count + 1
        info.uniqueMaterials = propMaterials.count + 1
        info.meshMaterialCombinations = propMeshes.count * propMaterials.count + 1
        info.lights = 1
        info.nodes = props + rigs * (joints + 1) + 2
        return RiggedCrowdFixture(
            fixture: Fixture(scene: scene, info: info),
            rigRoots: rigRoots,
            rigJoints: rigJoints,
            sun: sunNode
        )
    }

    // MARK: streamGrid — world-streaming referee

    /// The world-streaming referee: a grid of
    /// cells, each with unique meshes and unique file-backed textures, that a streaming driver
    /// attaches and detaches along ``StreamGridCameraPath``. The content is built by the shared
    /// `AtomicStreamGrid` target so the `streaming` fixture in `Tools/AtomicWorkload` walks the same
    /// cells. ``Scale/full`` builds the measured 16×16 grid with 512² textures; any other scale the
    /// 8×8 reduced grid. Textures are written once per configuration to a per-user cache directory
    /// and reused, so decode cost is real but generation is paid once.
    ///
    /// Unlike the ``Kind`` fixtures this is not a static scene: cells start detached.
    static func streamGrid(scale: Scale) throws -> StreamGrid {
        let configuration: StreamGridConfiguration = scale == .full ? .full : .reduced
        return StreamGrid(assets: try StreamGridAssets.prepare(configuration: configuration))
    }

    // MARK: grid10k (T1) — ~10,000 instances, ~100 unique meshes, 16 shared materials

    private static func makeGrid10k(scale: Scale) -> Fixture {
        let instanceCount = scale.count(10_000)
        // Keep ~100 unique meshes at full scale; scale the palette down with the instance count but
        // never below a handful so materials/meshes stay genuinely "mixed".
        let uniqueMeshes = max(4, min(100, scale.count(100)))
        let uniqueMaterials = min(16, instanceCount)
        var rng = SplitMix64(seed: 0xA70_10_10)

        let scene = Scene(environment: SceneEnvironment(
            background: .color(Vector3(0.02, 0.03, 0.05)),
            ambientLight: .color(Vector3(0.05, 0.05, 0.06))
        ))
        // Camera high and back with enough vertical/horizontal coverage for every grid corner. T1 is
        // explicitly 10,000 *visible* instances, so the full fixture must not silently benchmark only
        // the central subset while reporting the total scene count.
        _ = scene.addCamera(position: Vector3(0, 160, 240), lookAt: Vector3(0, 0, 0), fov: 75, far: 4000)
        scene.addLight(type: .directional, intensity: 1, rotation: Vector3(-0.9, 0.6, 0))

        // A small palette of low-poly meshes (cube / sphere / low-res sphere) shared across instances.
        var meshPalette: [Mesh] = []
        meshPalette.reserveCapacity(uniqueMeshes)
        var triangleTotal = 0
        for index in 0..<uniqueMeshes {
            let mesh: Mesh
            switch index % 3 {
            case 0: mesh = Primitives.cube(size: 1)
            case 1: mesh = Primitives.sphere(radius: 0.5, latitudeSegments: 6, longitudeSegments: 8)
            default: mesh = Primitives.sphere(radius: 0.5, latitudeSegments: 4, longitudeSegments: 6)
            }
            meshPalette.append(mesh)
        }

        // T1 is specifically a draw-submission fixture: material identities are shared deliberately
        // so the scene contains a fixed, finite render-state vocabulary instead of 10,000 unique
        // identities that no identity-safe batcher may merge. Material values remain varied, but are
        // generated once from the fixed seed and then reused by reference.
        var materialPalette: [BasicMaterial] = []
        materialPalette.reserveCapacity(uniqueMaterials)
        for materialIndex in 0..<uniqueMaterials {
            let material = BasicMaterial(color: Vector3(
                randomFloat(in: 0.2...0.9, using: &rng),
                randomFloat(in: 0.2...0.9, using: &rng),
                randomFloat(in: 0.2...0.9, using: &rng)))
            material.roughness = randomFloat(in: 0.1...0.9, using: &rng)
            material.metallic = (materialIndex % 4 == 0) ? 0.9 : 0.0
            materialPalette.append(material)
        }

        // Lay instances out on a near-square grid so the whole set is on-screen.
        let columns = Int(Double(instanceCount).squareRoot().rounded(.up))
        let spacing: Float = 2.0
        var occupiedCombinations = Set<Int>()
        for index in 0..<instanceCount {
            let meshIndex = index % uniqueMeshes
            // Advance the material once per complete mesh palette so full-size grid10k covers all
            // 100 x 16 combinations exactly and each combination remains a contiguous sorted run.
            let materialIndex = (index / uniqueMeshes) % uniqueMaterials
            let mesh = meshPalette[meshIndex]
            let material = materialPalette[materialIndex]
            occupiedCombinations.insert(materialIndex * uniqueMeshes + meshIndex)

            let col = index % columns
            let row = index / columns
            let x = (Float(col) - Float(columns) * 0.5) * spacing
            let z = (Float(row) - Float(columns) * 0.5) * spacing
            scene.addMesh(
                name: "grid\(index)",
                mesh: mesh,
                material: material,
                position: Vector3(x, randomFloat(in: -0.3...0.3, using: &rng), z),
                castsShadows: false)
            triangleTotal += mesh.indices.count / 3
        }

        let info = FixtureInfo(
            meshInstances: instanceCount, uniqueMeshes: uniqueMeshes,
            uniqueMaterials: uniqueMaterials,
            meshMaterialCombinations: occupiedCombinations.count,
            triangles: triangleTotal, lights: 1, nodes: instanceCount + 2)
        return Fixture(scene: scene, info: info)
    }

    // MARK: tris5m (T2) — ~5M triangles in-frustum across a few dense meshes

    private static func makeTris5m(scale: Scale) -> Fixture {
        let targetTriangles = scale.count(5_000_000)
        let denseMeshCount = 6

        // A high-res UV sphere gives lat*lon*2 triangles. Size each of the `denseMeshCount` spheres so
        // their combined triangle count lands near the target.
        let perMesh = max(1, targetTriangles / denseMeshCount)
        // triangles ≈ lat * (2*lat) * 2 = 4*lat² → lat ≈ sqrt(perMesh / 4)
        let latitude = max(4, Int((Double(perMesh) / 4.0).squareRoot().rounded()))
        let longitude = latitude * 2

        var rng = SplitMix64(seed: 0x7415_5000)
        let scene = Scene(environment: SceneEnvironment(
            background: .color(Vector3(0.02, 0.03, 0.05)),
            ambientLight: .color(Vector3(0.06, 0.06, 0.07))
        ))
        _ = scene.addCamera(position: Vector3(0, 0, 14), lookAt: Vector3(0, 0, 0), fov: 65, far: 200)
        scene.addLight(type: .directional, intensity: 1, rotation: Vector3(-0.8, 0.5, 0))

        var triangleTotal = 0
        for index in 0..<denseMeshCount {
            let mesh = Primitives.sphere(radius: 1.4, latitudeSegments: latitude, longitudeSegments: longitude)
            let material = BasicMaterial(color: Vector3(
                randomFloat(in: 0.3...0.8, using: &rng),
                randomFloat(in: 0.3...0.8, using: &rng),
                randomFloat(in: 0.3...0.8, using: &rng)))
            material.roughness = 0.4
            // Cluster the dense meshes near the origin so they are all in-frustum.
            let angle = Float(index) / Float(denseMeshCount) * 2 * .pi
            scene.addMesh(
                name: "dense\(index)",
                mesh: mesh,
                material: material,
                position: Vector3(cos(angle) * 3.5, sin(angle) * 2.0, 0),
                castsShadows: false)
            triangleTotal += mesh.indices.count / 3
        }

        let info = FixtureInfo(
            meshInstances: denseMeshCount, uniqueMeshes: denseMeshCount,
            triangles: triangleTotal, lights: 1, nodes: denseMeshCount + 2)
        return Fixture(scene: scene, info: info)
    }

    // MARK: lights512 (T3) — 512 active point/spot lights in a lit scene

    private static func makeLights512(scale: Scale) -> Fixture {
        let lightCount = scale.count(512)
        var rng = SplitMix64(seed: 0x1163_512)

        let scene = Scene(environment: SceneEnvironment(
            background: .color(Vector3(0.01, 0.01, 0.02)),
            ambientLight: .color(Vector3(0.01, 0.01, 0.01))
        ))
        // Include the entire receiver/light field, even at the square CI viewport. A culled light
        // is not part of the promised 512 submitted-light workload.
        _ = scene.addCamera(position: Vector3(0, 110, 160), lookAt: Vector3(0, 0, 0), fov: 75, far: 500)

        // A large lit floor plus scattered receiver boxes so the lights have surfaces to shade.
        let floor = BasicMaterial(color: Vector3(0.5, 0.5, 0.55))
        floor.roughness = 0.6
        scene.addMesh(
            name: "floor", mesh: Primitives.cube(size: 1), material: floor,
            position: Vector3(0, -1, 0), scale: Vector3(120, 0.2, 120), castsShadows: true)
        let receiverCount = max(8, scale.count(200))
        for index in 0..<receiverCount {
            let material = BasicMaterial(color: Vector3(0.6, 0.6, 0.6))
            material.roughness = 0.5
            scene.addMesh(
                name: "receiver\(index)", mesh: Primitives.cube(size: 1.5), material: material,
                position: Vector3(
                    randomFloat(in: -55...55, using: &rng),
                    randomFloat(in: 0...4, using: &rng),
                    randomFloat(in: -55...55, using: &rng)),
                castsShadows: true)
        }

        // Scatter point + spot lights over the floor; a handful shadowed (T3 gate: 16 shadowed).
        let shadowedBudget = max(1, scale.count(16))
        for index in 0..<lightCount {
            let isSpot = index >= shadowedBudget && index % 3 == 0
            scene.addLight(
                type: isSpot ? .spot : .point,
                color: Vector3(
                    randomFloat(in: 0.4...1, using: &rng),
                    randomFloat(in: 0.4...1, using: &rng),
                    randomFloat(in: 0.4...1, using: &rng)),
                intensity: randomFloat(in: 0.5...1.5, using: &rng),
                range: randomFloat(in: 8...18, using: &rng),
                castsShadows: index < shadowedBudget,
                position: Vector3(
                    randomFloat(in: -55...55, using: &rng),
                    randomFloat(in: 2...10, using: &rng),
                    randomFloat(in: -55...55, using: &rng)),
                rotation: Vector3(-1.2, randomFloat(in: 0...6.28, using: &rng), 0))
        }

        let info = FixtureInfo(
            meshInstances: receiverCount + 1, uniqueMeshes: receiverCount + 1,
            triangles: (receiverCount + 1) * 12, lights: lightCount, nodes: receiverCount + lightCount + 2)
        return Fixture(scene: scene, info: info)
    }

    // MARK: farfield10km (T4) — content at up-to-10km camera distances

    private static func makeFarfield10km(scale: Scale) -> Fixture {
        let instanceCount = scale.count(400)
        var rng = SplitMix64(seed: 0xFA4_10_C0)

        let scene = Scene(environment: SceneEnvironment(
            background: .color(Vector3(0.02, 0.02, 0.04)),
            ambientLight: .color(Vector3(0.04, 0.04, 0.05))
        ))
        // Far plane must reach past 10 km; camera sits back so distant content is in-frustum.
        _ = scene.addCamera(position: Vector3(0, 200, 500), lookAt: Vector3(0, 0, 3000), fov: 55, far: 20_000)
        scene.addLight(type: .directional, intensity: 1, rotation: Vector3(-0.7, 0.4, 0))

        // Content strung out along +Z from near the camera to ~10 km away, sizes growing with distance
        // so the far ones stay resolvable — this is the precision/large-coordinate stress (T4).
        let maxDistance: Float = 10_000
        let mesh = Primitives.cube(size: 1)
        var triangleTotal = 0
        for index in 0..<instanceCount {
            let t = Float(index) / Float(max(1, instanceCount - 1))
            let distance = t * maxDistance
            let sizeAtDistance = 5 + distance * 0.02
            let material = BasicMaterial(color: Vector3(
                randomFloat(in: 0.3...0.9, using: &rng),
                randomFloat(in: 0.3...0.9, using: &rng),
                randomFloat(in: 0.3...0.9, using: &rng)))
            material.roughness = 0.5
            scene.addMesh(
                name: "far\(index)",
                mesh: mesh,
                material: material,
                position: Vector3(
                    randomFloat(in: -200...200, using: &rng),
                    randomFloat(in: -50...50, using: &rng),
                    distance),
                scale: Vector3(sizeAtDistance, sizeAtDistance, sizeAtDistance),
                castsShadows: false)
            triangleTotal += mesh.indices.count / 3
        }

        let info = FixtureInfo(
            meshInstances: instanceCount, uniqueMeshes: 1,
            triangles: triangleTotal, lights: 1, nodes: instanceCount + 2)
        return Fixture(scene: scene, info: info)
    }

    // MARK: deepHierarchy50k (T6) — ~50k-node deep/wide hierarchy

    private static func makeDeepHierarchy50k(scale: Scale) -> Fixture {
        let targetNodes = scale.count(50_000)
        var rng = SplitMix64(seed: 0xDEE_50_C0)

        let scene = Scene(environment: SceneEnvironment(
            background: .color(Vector3(0.02, 0.03, 0.05)),
            ambientLight: .color(Vector3(0.05, 0.05, 0.06))
        ))
        _ = scene.addCamera(position: Vector3(0, 6, 24), lookAt: Vector3(0, 0, 0), fov: 60, far: 500)
        scene.addLight(type: .directional, intensity: 1, rotation: Vector3(-0.9, 0.6, 0))

        // A mix of depth and width: several deep spines, each with periodic branching, so the tree is
        // both deep (transform propagation) and wide (sibling iteration) — the T6 editor stress.
        // A fraction of nodes carry a low-poly mesh so the collect walk touches renderables too.
        let mesh = Primitives.cube(size: 0.4)
        let spines = 8
        var createdNodes = 0
        var meshInstances = 0
        var frontier: [Node] = []
        for spine in 0..<spines {
            let root = scene.addNode(name: "spine\(spine)", position: Vector3(Float(spine) * 2 - 8, 0, 0))
            frontier.append(root)
            createdNodes += 1
        }

        var depth = 0
        while createdNodes < targetNodes {
            var nextFrontier: [Node] = []
            for parent in frontier {
                if createdNodes >= targetNodes { break }
                // Branch every few levels; otherwise extend the spine (one child).
                let childCount = (depth % 4 == 3) ? 3 : 1
                for _ in 0..<childCount {
                    if createdNodes >= targetNodes { break }
                    let attachMesh = (createdNodes % 20 == 0)
                    let node: Node
                    if attachMesh {
                        let material = BasicMaterial(color: Vector3(
                            randomFloat(in: 0.3...0.9, using: &rng),
                            randomFloat(in: 0.3...0.9, using: &rng),
                            randomFloat(in: 0.3...0.9, using: &rng)))
                        node = scene.addMesh(
                            name: "node\(createdNodes)", mesh: mesh, material: material,
                            position: Vector3(0, 0.3, 0), castsShadows: false, parent: parent)
                        meshInstances += 1
                    } else {
                        node = scene.addNode(name: "node\(createdNodes)", position: Vector3(0, 0.3, 0), parent: parent)
                    }
                    nextFrontier.append(node)
                    createdNodes += 1
                }
            }
            if nextFrontier.isEmpty { break }
            frontier = nextFrontier
            depth += 1
        }

        let info = FixtureInfo(
            meshInstances: meshInstances, uniqueMeshes: 1,
            triangles: meshInstances * (mesh.indices.count / 3), lights: 1, nodes: createdNodes + 2)
        return Fixture(scene: scene, info: info)
    }
}

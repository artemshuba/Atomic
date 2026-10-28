import XCTest
import AtomicBase
import AtomicGravity
@testable import AtomicDestruction

/// Phase B3: progressive bond-graph fracture. Most acceptance criteria are pure topology, tested
/// directly on ``BondGraph`` over a synthetic uniform grid of chunks; two integration tests exercise
/// the ``BondGraphSystem`` node-rebuild path off the scene contact bus.
final class BondGraphTests: XCTestCase {

    // MARK: - Grid helpers

    /// Bonds of an `rows × cols` row-major grid (`index = r*cols + c`), every shared face area `area`.
    private func gridBonds(rows: Int, cols: Int, area: Float = 1) -> [FractureBond] {
        var bonds: [FractureBond] = []
        for r in 0..<rows {
            for c in 0..<cols {
                let index = r * cols + c
                if c + 1 < cols {
                    bonds.append(FractureBond(chunkA: index, chunkB: index + 1, area: area, centroid: .zero))
                }
                if r + 1 < rows {
                    bonds.append(FractureBond(chunkA: index, chunkB: index + cols, area: area, centroid: .zero))
                }
            }
        }
        return bonds
    }

    private func gridMembers(rows: Int, cols: Int) -> [Int] { Array(0..<(rows * cols)) }

    /// Chunks not in the largest resulting component — the "detached" pieces.
    private func detachedCount(_ result: BondGraphFractureResult) -> Int {
        let total = result.components.reduce(0) { $0 + $1.chunks.count }
        let largest = result.components.map(\.chunks.count).max() ?? 0
        return total - largest
    }

    // MARK: - Pure BondGraph

    /// A moderate hit at a corner breaks only that corner's two bonds, detaching it as a lone piece
    /// while the rest stays one component.
    func testModerateHitDetachesOnlyStruckCorner() {
        let result = BondGraph.fracture(
            members: gridMembers(rows: 4, cols: 4),
            bonds: gridBonds(rows: 4, cols: 4),
            supported: [],
            hitChunk: 0,
            impulse: 1.0,
            toughness: 0.6,
            falloff: 0.45,
            maxRingDepth: 4
        )
        XCTAssertEqual(result.components.count, 2)
        XCTAssertEqual(detachedCount(result), 1)
        XCTAssertTrue(result.components.contains { $0.chunks == [0] }, "the struck corner detaches alone")
        XCTAssertTrue(result.components.contains { $0.chunks.count == 15 }, "the remainder stays one body")
    }

    /// A larger impulse breaks bonds farther out, detaching a larger region: detached-chunk count is
    /// monotonically non-decreasing in impulse and strictly grows across the range.
    func testHarderHitDetachesMoreChunks() {
        func detach(_ impulse: Float) -> Int {
            detachedCount(BondGraph.fracture(
                members: gridMembers(rows: 5, cols: 5), bonds: gridBonds(rows: 5, cols: 5),
                supported: [], hitChunk: 12, impulse: impulse,
                toughness: 0.6, falloff: 0.5, maxRingDepth: 5
            ))
        }
        let levels: [Float] = [0.5, 1.0, 2.5, 6.0]
        let detached = levels.map(detach)
        for i in 1..<detached.count {
            XCTAssertGreaterThanOrEqual(detached[i], detached[i - 1], "detachment grows with impulse")
        }
        XCTAssertGreaterThan(detached.last!, detached.first!, "the hardest hit detaches strictly more than the softest")
    }

    /// A component keeping a supported chunk stays anchored; the struck unsupported region breaks free.
    func testSupportedRemainderStaysAnchored() {
        let result = BondGraph.fracture(
            members: gridMembers(rows: 4, cols: 4),
            bonds: gridBonds(rows: 4, cols: 4),
            supported: [0, 1, 2, 3], // top row anchored
            hitChunk: 15,            // bottom-right corner
            impulse: 1.0,
            toughness: 0.6,
            falloff: 0.45,
            maxRingDepth: 4
        )
        let supportedComponents = result.components.filter(\.isSupported)
        XCTAssertEqual(supportedComponents.count, 1, "exactly one anchored component")
        XCTAssertTrue(supportedComponents[0].chunks.contains(0), "the anchored component keeps the top row")
        XCTAssertTrue(result.components.contains { !$0.isSupported && $0.chunks.contains(15) },
                      "the struck corner breaks free, unsupported")
    }

    /// Damage accumulates: a second hit on the graph the first hit left detaches an additional piece
    /// the pristine structure would not have lost from that hit alone.
    func testDamageAccumulatesAcrossHits() {
        let members = gridMembers(rows: 4, cols: 4)
        let first = BondGraph.fracture(
            members: members, bonds: gridBonds(rows: 4, cols: 4), supported: [],
            hitChunk: 5, impulse: 1.0, toughness: 0.6, falloff: 0.45, maxRingDepth: 4
        )
        XCTAssertEqual(first.components.count, 2, "first hit isolates the struck chunk")

        let second = BondGraph.fracture(
            members: members, bonds: first.survivingBonds, supported: [],
            hitChunk: 6, impulse: 1.0, toughness: 0.6, falloff: 0.45, maxRingDepth: 4
        )
        XCTAssertGreaterThan(second.components.count, first.components.count,
                             "the weakened structure fragments further on the next hit")
    }

    /// Same geometry, same impact: a brittle (low-toughness) material loses more than a tough one.
    func testBrittleMaterialDetachesMoreThanTough() {
        func detach(toughness: Float) -> Int {
            detachedCount(BondGraph.fracture(
                members: gridMembers(rows: 4, cols: 4), bonds: gridBonds(rows: 4, cols: 4),
                supported: [], hitChunk: 5, impulse: 2.0,
                toughness: toughness, falloff: 0.5, maxRingDepth: 4
            ))
        }
        XCTAssertGreaterThan(detach(toughness: 0.6), detach(toughness: 2.4),
                             "brittle detaches more chunks than tough under the same hit")
    }

    /// Every chunk ends in exactly one component; none is lost or duplicated.
    func testPartitionConservesEveryChunk() {
        let members = gridMembers(rows: 4, cols: 4)
        let result = BondGraph.fracture(
            members: members, bonds: gridBonds(rows: 4, cols: 4), supported: [],
            hitChunk: 5, impulse: 3.0, toughness: 0.6, falloff: 0.5, maxRingDepth: 4
        )
        let all = result.components.flatMap(\.chunks).sorted()
        XCTAssertEqual(all, members, "union of components is exactly the members, no dup/loss")
        XCTAssertEqual(all.count, Set(all).count, "no chunk appears twice")
    }

    /// The same inputs partition identically every time.
    func testFractureIsDeterministic() {
        func run() -> BondGraphFractureResult {
            BondGraph.fracture(
                members: gridMembers(rows: 5, cols: 5), bonds: gridBonds(rows: 5, cols: 5),
                supported: [2], hitChunk: 12, impulse: 3.0, toughness: 0.6, falloff: 0.5, maxRingDepth: 5
            )
        }
        XCTAssertEqual(run(), run())
    }

    // MARK: - System integration

    /// A hard hit on a bonded structure replaces its node with several piece nodes that together keep
    /// every chunk, each a compound rigid body — the wall-hole rebuild path.
    @MainActor
    func testSystemRebuildsStructureIntoMultipleCompoundBodies() {
        let scene = Scene()
        let bake = VoronoiFracture.bakeCube(size: 2, chunkCount: 12, color: Vector3(1, 1, 1), seed: 5)
        let node = BondGraphSystem.makeStructureNode(name: "Wall", bake: bake, profile: .brittle)
        node.position = Vector3(0, 5, 0)
        scene.root.addChild(node)

        let system = BondGraphSystem()
        let hitChunk = 0
        let hitPoint = node.position + bake.chunks[hitChunk].localCenter
        scene.publishContact(ContactEvent(
            nodeA: node, nodeB: nil, point: hitPoint, normal: Vector3(0, 1, 0), penetration: 0, impulse: 500
        ))
        system.update(scene: scene, context: SceneUpdateContext(deltaTime: 1.0 / 60, simulationTime: 0, frameIndex: 0))

        XCTAssertNil(node.parent, "the intact structure node was replaced")
        let pieces = scene.root.children.compactMap { $0.getComponent(BondedStructureComponent.self) }
        XCTAssertGreaterThanOrEqual(pieces.count, 2, "the hit split the wall into multiple pieces")
        XCTAssertEqual(pieces.reduce(0) { $0 + $1.members.count }, bake.chunks.count, "no chunk lost or duplicated")
        for piece in pieces {
            guard let collider = piece.node?.getComponent(ColliderComponent.self) else {
                return XCTFail("piece has no collider")
            }
            guard case .compound = collider.shape else { return XCTFail("piece collider is not compound") }
        }
    }

    /// Destruction debris must not flood the editor outliner (Destructible v2, Variant 1): the authored
    /// structure stays a normal object, but its per-chunk render children and every spawned fracture piece
    /// are `isEditorHidden` so they render/simulate without cluttering the hierarchy's SwiftUI list.
    @MainActor
    func testFractureDebrisIsHiddenFromEditorHierarchy() {
        let scene = Scene()
        let bake = VoronoiFracture.bakeCube(size: 2, chunkCount: 12, color: Vector3(1, 1, 1), seed: 5)
        let node = BondGraphSystem.makeStructureNode(name: "Wall", bake: bake, profile: .brittle)
        node.position = Vector3(0, 5, 0)
        scene.root.addChild(node)

        // Intact structure: itself a normal outliner object, but one row — its chunk visuals are hidden.
        XCTAssertFalse(node.isEditorHidden, "the authored structure is a normal outliner object")
        XCTAssertFalse(node.children.isEmpty)
        XCTAssertTrue(node.children.allSatisfy { $0.isEditorHidden }, "chunk render children are hidden")

        let system = BondGraphSystem()
        let hitPoint = node.position + bake.chunks[0].localCenter
        scene.publishContact(ContactEvent(
            nodeA: node, nodeB: nil, point: hitPoint, normal: Vector3(0, 1, 0), penetration: 0, impulse: 500
        ))
        system.update(scene: scene, context: SceneUpdateContext(deltaTime: 1.0 / 60, simulationTime: 0, frameIndex: 0))

        let pieces = scene.root.children.filter { $0.getComponent(BondedStructureComponent.self) != nil }
        XCTAssertGreaterThanOrEqual(pieces.count, 2)
        XCTAssertTrue(pieces.allSatisfy { $0.isEditorHidden }, "every fracture piece is hidden debris")
    }

    /// A contact below the structure's impact threshold leaves it intact.
    @MainActor
    func testSubThresholdHitLeavesStructureIntact() {
        let scene = Scene()
        let bake = VoronoiFracture.bakeCube(size: 2, chunkCount: 8, color: Vector3(1, 1, 1), seed: 3)
        let node = BondGraphSystem.makeStructureNode(name: "Wall", bake: bake, profile: .brittle)
        scene.root.addChild(node)
        let membersBefore = node.getComponent(BondedStructureComponent.self)?.members.count

        let system = BondGraphSystem()
        scene.publishContact(ContactEvent(
            nodeA: node, nodeB: nil, point: node.position, normal: Vector3(0, 1, 0),
            penetration: 0, impulse: StructureProfile.brittle.impactThreshold * 0.5
        ))
        system.update(scene: scene, context: SceneUpdateContext(deltaTime: 1.0 / 60, simulationTime: 0, frameIndex: 0))

        XCTAssertNotNil(node.parent, "a sub-threshold hit does not fracture")
        XCTAssertEqual(node.getComponent(BondedStructureComponent.self)?.members.count, membersBefore)
    }

    /// End-to-end demo path (mirrors the editor's `Create ▸ Simulation ▸ Destructible`): a bottom-anchored
    /// bonded cube with a heavy sphere dropped onto it, driven by the real `PhysicsSystem` +
    /// `BondGraphSystem` under gravity. Asserts the structure actually fractures from a *simulated* impact
    /// (not a synthetic contact) and the supported base survives — the thing a build pass can't prove.
    @MainActor
    func testDroppedSphereFracturesStructureAndSupportedBaseSurvives() {
        let scene = Scene()
        scene.addSystem(PhysicsSystem())
        scene.addSystem(BondGraphSystem())

        let size: Float = 2
        let bake = VoronoiFracture.bakeCube(size: size, chunkCount: 12, color: Vector3(0.7, 0.7, 0.7), seed: 0x0D06_F00D)
        var supported: Set<Int> = []
        for (index, chunk) in bake.chunks.enumerated() where chunk.localCenter.y < -size * 0.25 {
            supported.insert(index)
        }
        let origin = Vector3(0, size * 0.5, 0)
        let structure = BondGraphSystem.makeStructureNode(name: "Wall", bake: bake, profile: .brittle, supported: supported)
        structure.position = origin
        scene.root.addChild(structure)

        let impactor = Node(name: "Impactor")
        impactor.position = origin + Vector3(0, size * 0.5 + 2.5, 0)
        impactor.addComponent(ColliderComponent(shape: .sphere(radius: 0.5), material: PhysicsMaterial(friction: 0.5, restitution: 0.1)))
        impactor.addComponent(RigidBodyComponent(bodyType: .dynamic, mass: 8))
        scene.root.addChild(impactor)

        for _ in 0..<120 { scene.update(1.0 / 60) }

        XCTAssertNil(structure.parent, "the dropped sphere fractured the intact structure")
        let pieces = scene.root.children.compactMap { $0.getComponent(BondedStructureComponent.self) }
        XCTAssertGreaterThanOrEqual(pieces.count, 2, "the impact split the structure into pieces")
        XCTAssertEqual(pieces.reduce(0) { $0 + $1.members.count }, bake.chunks.count, "no chunk lost or duplicated")

        // Robust invariants (independent of how hard the tuning shatters it): the anchored chunks stay in
        // immovable bodies (a support never falls), and at least one piece broke free as a dynamic body.
        let anchored = pieces.filter(\.isSupported)
        XCTAssertGreaterThanOrEqual(anchored.count, 1, "a supported remainder survives")
        for base in anchored {
            XCTAssertEqual(base.node?.getComponent(RigidBodyComponent.self)?.bodyType, .static,
                           "every supported piece is an immovable body — a support never falls")
        }
        XCTAssertTrue(pieces.contains { !$0.isSupported }, "at least one unsupported piece broke free")
        XCTAssertEqual(anchored.reduce(0) { $0 + $1.members.count }, supported.count,
                       "the supported chunks are exactly conserved across the anchored pieces")
    }
}

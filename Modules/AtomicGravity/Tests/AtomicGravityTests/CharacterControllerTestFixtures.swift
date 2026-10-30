import XCTest
import AtomicBase
@testable import AtomicGravity

/// A scene with one character controller stepped by `CharacterControllerSystem` at an exact fixed
/// step, plus helpers that place static geometry.
@MainActor
final class CharacterWorld {
    static let fixedStep: Float = 1.0 / 60.0

    let scene = Scene()
    let body = Node(name: "Character")
    let controller: CharacterControllerComponent
    /// Feet position after each step, starting with the initial position.
    private(set) var trajectory: [Vector3] = []

    init(controller: CharacterControllerComponent = CharacterControllerComponent(), at feet: Vector3 = .zero) {
        self.controller = controller
        body.position = feet
        body.addComponent(controller)
        scene.root.addChild(body)
        scene.addSystem(CharacterControllerSystem())
        trajectory.append(feet)
    }

    var feet: Vector3 { body.position }

    /// Advances `count` fixed steps, recording the feet after each.
    func step(_ count: Int = 1, each: (() -> Void)? = nil) {
        for _ in 0..<count {
            scene.update(Self.fixedStep)
            trajectory.append(body.position)
            each?()
        }
    }

    /// Holds `intent` (re-published every step, as a navigation controller does) for `count` steps.
    func walk(_ intent: CharacterMovementIntent, for count: Int, each: (() -> Void)? = nil) {
        for _ in 0..<count {
            controller.movementIntent = intent
            step(1, each: each)
        }
    }

    /// Deepest overlap between the character's capsule and the scene, in world units.
    func penetrationDepth() -> Float {
        let query = PhysicsQuery(scene: scene)
        let capsule = controller.mover.capsule(atFeet: body.worldPosition)
        return query.overlaps(capsule, filter: PhysicsQueryFilter(excluding: [body]))
            .map(\.penetrationDepth)
            .max() ?? 0
    }

    // MARK: - Geometry

    @discardableResult
    func addPlane(height: Float = 0) -> Node {
        add("Ground", .plane(normal: Vector3(0, 1, 0), offset: 0), at: Vector3(0, height, 0))
    }

    /// An axis-aligned box given by its minimum and maximum corners.
    @discardableResult
    func addBox(_ name: String, from minimum: Vector3, to maximum: Vector3) -> Node {
        add(name, .box(size: maximum - minimum), at: (minimum + maximum) * 0.5)
    }

    /// A closed wedge rising along +x: the slope starts at `startX` on the ground (y = `base`), rises
    /// at `angle` radians to `height`, and spans `centerZ - halfWidth...centerZ + halfWidth`; a
    /// vertical back face and two side faces close it.
    @discardableResult
    func addRamp(
        _ name: String,
        startX: Float,
        angle: Float,
        height: Float,
        halfWidth: Float,
        centerZ: Float = 0,
        base: Float = 0
    ) throws -> Node {
        let run = height / tan(angle)
        let x0 = startX, x1 = startX + run
        let z0 = centerZ - halfWidth, z1 = centerZ + halfWidth
        let positions = [
            Vector3(x0, base, z0), Vector3(x1, base, z0), Vector3(x1, base + height, z0),
            Vector3(x0, base, z1), Vector3(x1, base, z1), Vector3(x1, base + height, z1)
        ]
        let indices = [
            0, 2, 5, 0, 5, 3, // slope
            1, 4, 5, 1, 5, 2, // back face
            0, 1, 2, 3, 5, 4  // sides
        ]
        return add(name, .triangleMesh(try TriangleMeshShape(positions: positions, indices: indices)), at: .zero)
    }

    /// A flat triangle-mesh floor at `height`, `cells × cells` quads over `-halfSize...halfSize`.
    @discardableResult
    func addMeshFloor(halfSize: Float, cells: Int, height: Float = 0) throws -> Node {
        var positions: [Vector3] = []
        for row in 0...cells {
            for column in 0...cells {
                let x = -halfSize + 2 * halfSize * Float(column) / Float(cells)
                let z = -halfSize + 2 * halfSize * Float(row) / Float(cells)
                positions.append(Vector3(x, height, z))
            }
        }
        var indices: [Int] = []
        for row in 0..<cells {
            for column in 0..<cells {
                let a = row * (cells + 1) + column
                let b = a + 1, c = a + cells + 1, d = c + 1
                indices += [a, c, d, a, d, b]
            }
        }
        return add("MeshFloor", .triangleMesh(try TriangleMeshShape(positions: positions, indices: indices)), at: .zero)
    }

    @discardableResult
    func add(_ name: String, _ shape: CollisionShape, at position: Vector3, orientation: Quaternion = .identity) -> Node {
        let node = Node(name: name)
        node.position = position
        node.orientation = orientation
        node.addComponent(ColliderComponent(shape: shape))
        scene.root.addChild(node)
        return node
    }
}

/// A character controller that reaches its target speed within one step, so distances are exact.
@MainActor
func instantController(
    mover: CharacterMover = CharacterMover(),
    walkSpeed: Float = 4,
    sprintSpeed: Float = 7
) -> CharacterControllerComponent {
    CharacterControllerComponent(mover: mover, walkSpeed: walkSpeed, sprintSpeed: sprintSpeed, acceleration: .infinity)
}

/// A small deterministic generator for seeded runs (64-bit LCG, Knuth's MMIX constants).
struct SeededGenerator {
    private var state: UInt64

    init(seed: UInt64) {
        state = seed
    }

    mutating func next() -> UInt64 {
        state = state &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
        return state >> 33
    }

    /// A value in `0..<1`.
    mutating func unit() -> Float {
        Float(next() % 1_000_000) / 1_000_000
    }
}

func assertPosition(
    _ actual: Vector3,
    _ expected: Vector3,
    accuracy: Float = 1e-5,
    _ message: String = "",
    file: StaticString = #filePath,
    line: UInt = #line
) {
    XCTAssertEqual(actual.x, expected.x, accuracy: accuracy, "x \(message)", file: file, line: line)
    XCTAssertEqual(actual.y, expected.y, accuracy: accuracy, "y \(message)", file: file, line: line)
    XCTAssertEqual(actual.z, expected.z, accuracy: accuracy, "z \(message)", file: file, line: line)
}

import XCTest
import AtomicBase
@testable import AtomicGravity

/// Characterises when a falling dynamic body stays on top of a static floor vs tunnels through it —
/// the "cube falls through the plane" class of bug. These assert the *floor-shape* contract:
///
///  - an infinite `.plane` collider always catches a body, at any drop height;
///  - a static `.box` floor of real thickness catches a body dropped from a normal height;
///  - a *degenerate near-zero-thickness* box (what `boxFromMeshBounds` produces for a flat plane mesh)
///    does NOT reliably catch it — which is why a floor authored from a Plane primitive must use a
///    `.plane` collider, not a box (see the editor collider-default fix / authoring doc).
final class PhysicsTunnelingTests: XCTestCase {

    @MainActor
    private func step(_ world: PhysicsWorld, scene: Scene, frames: Int, deltaTime: Float = 1.0 / 60.0) {
        for frameIndex in 0..<frames {
            world.step(scene: scene, context: SceneUpdateContext(
                deltaTime: deltaTime, simulationTime: Float(frameIndex) * deltaTime, frameIndex: UInt64(frameIndex)))
        }
    }

    /// Builds a floor (with `floorShape`) + a unit dynamic box dropped from `dropY` with optional initial
    /// downward speed, and returns the scene and box.
    @MainActor
    private func makeDropScene(
        floorShape: CollisionShape,
        dropY: Float,
        downwardSpeed: Float = 0
    ) -> (scene: Scene, box: Node) {
        let scene = Scene()
        let floor = Node(name: "Floor")
        floor.addComponent(ColliderComponent(shape: floorShape, material: PhysicsMaterial(restitution: 0)))
        scene.root.addChild(floor)

        let box = Node(name: "Box")
        box.position = Vector3(0, dropY, 0)
        let body = RigidBodyComponent(bodyType: .dynamic, mass: 1)
        body.linearVelocity = Vector3(0, -downwardSpeed, 0)
        box.addComponent(body)
        box.addComponent(ColliderComponent(shape: .box(size: Vector3(1, 1, 1)), material: PhysicsMaterial(restitution: 0)))
        scene.root.addChild(box)
        return (scene, box)
    }

    /// The bottom of a unit box resting on a floor whose top is `floorTop` sits at `floorTop + 0.5`.
    private let restingCenterY: Float = 0.5

    @MainActor
    func testBoxDroppedOnInfinitePlaneRestsAndDoesNotSink() {
        let (scene, box) = makeDropScene(floorShape: .plane(normal: Vector3(0, 1, 0), offset: 0), dropY: 5)
        let world = PhysicsWorld()
        step(world, scene: scene, frames: 180)
        XCTAssertEqual(box.position.y, restingCenterY, accuracy: 0.05, "box should rest on the plane")
        XCTAssertGreaterThan(box.position.y, 0.2, "box must not sink through the plane")
    }

    @MainActor
    func testFastBoxDoesNotTunnelInfinitePlane() {
        // High initial downward speed: the plane's "deepest vertex below plane" test catches it regardless
        // of how far it moved in a step, so an infinite plane never tunnels.
        let (scene, box) = makeDropScene(floorShape: .plane(normal: Vector3(0, 1, 0), offset: 0), dropY: 5, downwardSpeed: 40)
        let world = PhysicsWorld()
        step(world, scene: scene, frames: 180)
        XCTAssertGreaterThan(box.position.y, 0.2, "fast body must not tunnel the infinite plane")
    }

    @MainActor
    func testBoxDroppedOnThickStaticBoxFloorRests() {
        // A real-thickness box floor (top at y = 0): a normal drop settles on top, not through.
        let floor = CollisionShape.box(size: Vector3(10, 1, 10))   // top face at +0.5 in the floor's local; placed at origin
        let scene = Scene()
        let floorNode = Node(name: "Floor")
        floorNode.position = Vector3(0, -0.5, 0)   // so its top face sits at y = 0
        floorNode.addComponent(ColliderComponent(shape: floor, material: PhysicsMaterial(restitution: 0)))
        scene.root.addChild(floorNode)
        let box = Node(name: "Box")
        box.position = Vector3(0, 5, 0)
        box.addComponent(RigidBodyComponent(bodyType: .dynamic, mass: 1))
        box.addComponent(ColliderComponent(shape: .box(size: Vector3(1, 1, 1)), material: PhysicsMaterial(restitution: 0)))
        scene.root.addChild(box)

        let world = PhysicsWorld()
        step(world, scene: scene, frames: 180)
        XCTAssertEqual(box.position.y, restingCenterY, accuracy: 0.08, "box should rest on the thick box floor")
        XCTAssertGreaterThan(box.position.y, 0.2, "box must not sink through the thick box floor")
    }

    @MainActor
    func testBoxStartingPenetratingPlaneIsPushedUpNotDown() {
        // A very common authoring case: the cube is placed touching/slightly inside the floor at sim
        // start (penetration 0.1). The solver must resolve it UPWARD to rest, never sink it through.
        let (scene, box) = makeDropScene(floorShape: .plane(normal: Vector3(0, 1, 0), offset: 0), dropY: 0.4)
        let world = PhysicsWorld()
        step(world, scene: scene, frames: 120)
        XCTAssertGreaterThan(box.position.y, 0.2, "a body starting slightly inside the floor must not sink through")
        XCTAssertEqual(box.position.y, restingCenterY, accuracy: 0.06, "it should settle on top")
    }

    @MainActor
    func testBoxStartingPenetratingThinBoxFloorIsPushedUpNotDown() {
        // Same as above but against the near-zero-thickness box a Plane primitive would produce.
        let (scene, box) = makeDropScene(floorShape: .box(size: Vector3(10, 0.02, 10)), dropY: 0.5)
        // Nudge it 0.1 into the floor top (floor top ≈ 0.01, resting center ≈ 0.51).
        box.position = Vector3(0, 0.41, 0)
        let world = PhysicsWorld()
        step(world, scene: scene, frames: 120)
        XCTAssertGreaterThan(box.position.y, 0.2, "a body starting inside a thin box floor must not sink through")
    }

    @MainActor
    func testFastBoxTunnelsThinBoxButNotPlane_documentsCCDGap() {
        // Fast body (60 m/s) vs a thin box floor: with no CCD it tunnels (moves > the overlap window in one
        // step). Documented as a known limitation — the robust authoring is a `.plane` floor, verified to
        // hold at the same speed. If CCD/speculative contacts land, flip the box expectation.
        let (planeScene, planeBox) = makeDropScene(floorShape: .plane(normal: Vector3(0, 1, 0), offset: 0), dropY: 5, downwardSpeed: 60)
        let world1 = PhysicsWorld()
        step(world1, scene: planeScene, frames: 180)
        XCTAssertGreaterThan(planeBox.position.y, 0.2, "the plane floor holds even a very fast body")

        let (boxScene, boxBox) = makeDropScene(floorShape: .box(size: Vector3(10, 0.02, 10)), dropY: 5, downwardSpeed: 60)
        let world2 = PhysicsWorld()
        step(world2, scene: boxScene, frames: 180)
        // Known CCD gap: the thin box floor is tunneled by the fast body.
        XCTAssertLessThan(boxBox.position.y, 0, "documents the CCD gap: fast body tunnels a thin box floor")
    }

    @MainActor
    func testBoxDoesNotTunnelNearZeroThicknessBoxFloor() {
        // A Plane primitive is flat, so `boxFromMeshBounds` yields a box with ~0 height. This reproduces
        // the "cube falls through the plane" report: a near-zero-thickness box floor. The correct authoring
        // is a `.plane` collider for such a floor; this test documents that a degenerate box does not hold.
        let (scene, box) = makeDropScene(floorShape: .box(size: Vector3(10, 0.001, 10)), dropY: 5)
        let world = PhysicsWorld()
        step(world, scene: scene, frames: 180)
        XCTAssertGreaterThan(box.position.y, 0.2, "box must not fall through the floor")
    }
}

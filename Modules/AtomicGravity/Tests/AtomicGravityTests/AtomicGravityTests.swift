import XCTest
import AtomicBase
@testable import AtomicGravity

final class AtomicGravityTests: XCTestCase {
    @MainActor
    func testDynamicBodyIntegratesGravity() {
        let scene = Scene()
        let node = Node(name: "Body")
        let body = RigidBodyComponent(mass: 2, linearDamping: 0)
        node.addComponent(body)
        node.addComponent(ColliderComponent(shape: .sphere(radius: 0.5)))
        scene.root.addChild(node)

        let world = PhysicsWorld()
        world.step(scene: scene, context: SceneUpdateContext(deltaTime: 1, simulationTime: 0, frameIndex: 0))

        XCTAssertEqual(body.linearVelocity.y, -9.81, accuracy: 0.001)
        XCTAssertEqual(node.position.y, -9.81, accuracy: 0.001)
    }

    @MainActor
    func testMassDoesNotChangeGravityAcceleration() {
        let scene = Scene()
        let light = Node(name: "Light Body")
        let lightBody = RigidBodyComponent(mass: 1, linearDamping: 0)
        light.addComponent(lightBody)
        light.addComponent(ColliderComponent(shape: .sphere(radius: 0.5)))
        scene.root.addChild(light)

        let heavy = Node(name: "Heavy Body")
        let heavyBody = RigidBodyComponent(mass: 10, linearDamping: 0)
        heavy.addComponent(heavyBody)
        heavy.addComponent(ColliderComponent(shape: .sphere(radius: 0.5)))
        scene.root.addChild(heavy)

        let world = PhysicsWorld()
        world.step(scene: scene, context: SceneUpdateContext(deltaTime: 1, simulationTime: 0, frameIndex: 0))

        XCTAssertEqual(lightBody.linearVelocity.y, heavyBody.linearVelocity.y, accuracy: 0.001)
        XCTAssertEqual(light.position.y, heavy.position.y, accuracy: 0.001)
    }

    @MainActor
    func testAngularVelocityRotatesBodyAboutWorldAxis() {
        // A world-frame angular velocity must rotate the body about that world axis: spinning about
        // +Y carries the local +X axis through the XZ plane by the integrated angle, rather than the
        // rate leaking into unrelated Euler components.
        let scene = Scene()
        let node = Node(name: "Body")
        let body = RigidBodyComponent(
            angularVelocity: Vector3(0, 1, 0),
            linearDamping: 0,
            angularDamping: 0
        )
        node.addComponent(body)
        node.addComponent(ColliderComponent(shape: .box(size: Vector3(1, 1, 1))))
        scene.root.addChild(node)

        let world = PhysicsWorld(gravity: .zero)
        world.step(scene: scene, context: SceneUpdateContext(deltaTime: 0.5, simulationTime: 0, frameIndex: 0))

        let angle: Float = 0.5 // |angularVelocity| * deltaTime
        let localX = node.worldDirection(local: Vector3(1, 0, 0))
        XCTAssertEqual(localX.x, cos(angle), accuracy: 0.0001)
        XCTAssertEqual(localX.y, 0, accuracy: 0.0001)
        XCTAssertEqual(localX.z, -sin(angle), accuracy: 0.0001)
        XCTAssertEqual(body.angularVelocity.length(), 1, accuracy: 0.0001) // torque-free: speed preserved
    }

    @MainActor
    func testAngularVelocityIsClampedByWorldSettings() {
        let scene = Scene()
        let node = Node(name: "Body")
        let body = RigidBodyComponent(
            angularVelocity: Vector3(0, 40, 0),
            linearDamping: 0,
            angularDamping: 0
        )
        node.addComponent(body)
        node.addComponent(ColliderComponent(shape: .box(size: Vector3(1, 1, 1))))
        scene.root.addChild(node)

        let world = PhysicsWorld(
            gravity: .zero,
            settings: PhysicsWorldSettings(maximumAngularSpeed: 3)
        )
        world.step(scene: scene, context: SceneUpdateContext(deltaTime: 0.1, simulationTime: 0, frameIndex: 0))

        XCTAssertEqual(body.angularVelocity.length(), 3, accuracy: 0.001)
        XCTAssertEqual(node.rotation.y, 0.3, accuracy: 0.001)
    }

    @MainActor
    func testDynamicBoxStopsOnStaticPlane() {
        let scene = Scene()
        let floor = Node(name: "Floor")
        floor.addComponent(ColliderComponent(shape: .plane(), material: PhysicsMaterial(restitution: 0)))
        scene.root.addChild(floor)

        let box = Node(name: "Box")
        box.position = Vector3(0, 0.2, 0)
        let body = RigidBodyComponent(linearVelocity: Vector3(0, -1, 0), linearDamping: 0)
        box.addComponent(body)
        box.addComponent(ColliderComponent(
            shape: .box(size: Vector3(1, 1, 1)),
            material: PhysicsMaterial(restitution: 0)
        ))
        scene.root.addChild(box)

        let world = PhysicsWorld(gravity: .zero)
        world.step(scene: scene, context: SceneUpdateContext(deltaTime: 0.25, simulationTime: 0, frameIndex: 0))

        XCTAssertEqual(box.position.y, 0.5, accuracy: 0.001)
        XCTAssertEqual(body.linearVelocity.y, 0, accuracy: 0.001)
        XCTAssertEqual(world.contactEvents.count, 1)
        XCTAssertEqual(world.contactEvents.first?.normal, Vector3(0, 1, 0))
    }

    @MainActor
    func testDefaultRestingThresholdSuppressesGravityStepBounce() {
        let scene = Scene()
        let floor = Node(name: "Floor")
        floor.addComponent(ColliderComponent(
            shape: .plane(),
            material: PhysicsMaterial(restitution: 0.2)
        ))
        scene.root.addChild(floor)

        let box = Node(name: "Box")
        box.position = Vector3(0, 0.5, 0)
        let body = RigidBodyComponent(linearDamping: 0, angularDamping: 0)
        box.addComponent(body)
        box.addComponent(ColliderComponent(
            shape: .box(size: Vector3(1, 1, 1)),
            material: PhysicsMaterial(restitution: 0.2)
        ))
        scene.root.addChild(box)

        let world = PhysicsWorld()
        world.step(
            scene: scene,
            context: SceneUpdateContext(deltaTime: 1.0 / 60.0, simulationTime: 0, frameIndex: 0)
        )

        XCTAssertEqual(box.position.y, 0.5, accuracy: 0.001)
        XCTAssertEqual(body.linearVelocity, .zero)
        XCTAssertEqual(body.angularVelocity, .zero)
    }

    @MainActor
    func testNearlyFlatBoxPlaneContactDoesNotInjectAngularJitter() {
        let scene = Scene()
        let floor = Node(name: "Floor")
        floor.addComponent(ColliderComponent(
            shape: .plane(),
            material: PhysicsMaterial(friction: 0.8, restitution: 0.2)
        ))
        scene.root.addChild(floor)

        let box = Node(name: "Box")
        box.position = Vector3(0, 0.5, 0)
        box.rotation = Vector3(0.005, 0, 0.004)
        let body = RigidBodyComponent(linearDamping: 0, angularDamping: 0)
        box.addComponent(body)
        box.addComponent(ColliderComponent(
            shape: .box(size: Vector3(1, 1, 1)),
            material: PhysicsMaterial(friction: 0.8, restitution: 0.2)
        ))
        scene.root.addChild(box)

        let world = PhysicsWorld()
        for frameIndex in 0..<4 {
            world.step(
                scene: scene,
                context: SceneUpdateContext(
                    deltaTime: 1.0 / 60.0,
                    simulationTime: Float(frameIndex) / 60.0,
                    frameIndex: UInt64(frameIndex)
                )
            )
        }

        XCTAssertEqual(body.linearVelocity, .zero)
        XCTAssertEqual(body.angularVelocity, .zero)
    }

    @MainActor
    func testTiltedBoxPlaneContactDoesNotBecomeStableRestingContact() {
        let scene = Scene()
        let floor = Node(name: "Floor")
        floor.addComponent(ColliderComponent(shape: .plane(), material: PhysicsMaterial(restitution: 0)))
        scene.root.addChild(floor)

        let box = Node(name: "Box")
        box.position = Vector3(0, 0.53, 0)
        box.rotation = Vector3(0, 0, 0.08)
        let body = RigidBodyComponent(
            angularVelocity: Vector3(0, 0, 0.02),
            linearDamping: 0,
            angularDamping: 0
        )
        box.addComponent(body)
        box.addComponent(ColliderComponent(
            shape: .box(size: Vector3(1, 1, 1)),
            material: PhysicsMaterial(restitution: 0)
        ))
        scene.root.addChild(box)

        let world = PhysicsWorld(settings: PhysicsWorldSettings(sleepDelayFrames: 1))
        for frameIndex in 0..<3 {
            world.step(
                scene: scene,
                context: SceneUpdateContext(
                    deltaTime: 1.0 / 60.0,
                    simulationTime: Float(frameIndex) / 60.0,
                    frameIndex: UInt64(frameIndex)
                )
            )
        }

        XCTAssertFalse(body.isSleeping)
        XCTAssertGreaterThan(abs(body.angularVelocity.z), 0.001)
    }

    @MainActor
    func testTiltedBoxesSettleFlushOnPlaneAcrossInitialAngles() {
        let initialRotations = [
            Vector3(0, 0, 0.08),
            Vector3(0, 0, -0.12),
            Vector3(0.09, 0, 0),
            Vector3(0.06, 0.02, 0.07)
        ]

        for initialRotation in initialRotations {
            let scene = Scene()
            let floor = Node(name: "Floor")
            floor.addComponent(ColliderComponent(
                shape: .plane(),
                material: PhysicsMaterial(friction: 0.8, restitution: 0)
            ))
            scene.root.addChild(floor)

            let box = Node(name: "Box")
            box.position = Vector3(0, 0.5, 0)
            box.rotation = initialRotation
            let body = RigidBodyComponent(
                linearDamping: 0.03,
                angularDamping: 0.02
            )
            box.addComponent(body)
            box.addComponent(ColliderComponent(
                shape: .box(size: Vector3(1, 1, 1)),
                material: PhysicsMaterial(friction: 0.8, restitution: 0)
            ))
            scene.root.addChild(box)

            let world = PhysicsWorld(settings: PhysicsWorldSettings(sleepDelayFrames: 4))
            step(world, scene: scene, frames: 360)

            XCTAssertGreaterThan(
                verticalAxisAlignment(for: box),
                0.9999,
                "Box settled with a visible tilt from initial rotation \(initialRotation)"
            )
            XCTAssertEqual(
                minimumWorldY(forBox: box, size: Vector3(1, 1, 1)),
                0,
                accuracy: 0.005
            )
            XCTAssertTrue(body.isSleeping)
        }
    }

    @MainActor
    func testUnstableBoxPlaneContactDoesNotSleepOrZeroAngularVelocity() {
        let scene = Scene()
        let floor = Node(name: "Floor")
        floor.addComponent(ColliderComponent(shape: .plane(), material: PhysicsMaterial(restitution: 0)))
        scene.root.addChild(floor)

        let box = Node(name: "Box")
        box.position = Vector3(0, Float(2).squareRoot() * 0.5, 0)
        box.rotation = Vector3(0, 0, .pi / 4)
        let body = RigidBodyComponent(
            angularVelocity: Vector3(0, 0, 0.02),
            linearDamping: 0,
            angularDamping: 0
        )
        box.addComponent(body)
        box.addComponent(ColliderComponent(
            shape: .box(size: Vector3(1, 1, 1)),
            material: PhysicsMaterial(restitution: 0)
        ))
        scene.root.addChild(box)

        let initialRotation = box.rotation.z
        let world = PhysicsWorld()
        for frameIndex in 0..<4 {
            world.step(
                scene: scene,
                context: SceneUpdateContext(
                    deltaTime: 1.0 / 60.0,
                    simulationTime: Float(frameIndex) / 60.0,
                    frameIndex: UInt64(frameIndex)
                )
            )
        }

        XCTAssertFalse(body.isSleeping)
        XCTAssertGreaterThan(abs(body.angularVelocity.z), 0.001)
        XCTAssertNotEqual(box.rotation.z, initialRotation, accuracy: 0.0001)
    }

    @MainActor
    func testRotatedBoxUsesOrientedSupportAgainstPlane() {
        let scene = Scene()
        let floor = Node(name: "Floor")
        floor.addComponent(ColliderComponent(shape: .plane(), material: PhysicsMaterial(restitution: 0)))
        scene.root.addChild(floor)

        let box = Node(name: "Box")
        box.position = Vector3(0, 0.4, 0)
        box.rotation = Vector3(0, 0, .pi / 4)
        box.addComponent(RigidBodyComponent(linearDamping: 0, angularDamping: 0))
        box.addComponent(ColliderComponent(
            shape: .box(size: Vector3(1, 1, 1)),
            material: PhysicsMaterial(restitution: 0)
        ))
        scene.root.addChild(box)

        let world = PhysicsWorld(gravity: .zero)
        world.step(scene: scene, context: SceneUpdateContext(deltaTime: 0, simulationTime: 0, frameIndex: 0))

        let expectedSupportHeight = Float(2).squareRoot() * 0.5
        XCTAssertEqual(box.position.y, expectedSupportHeight, accuracy: 0.001)
        guard let contact = world.contactEvents.first else {
            XCTFail("Expected a plane contact")
            return
        }
        XCTAssertEqual(contact.point.y, 0, accuracy: 0.001)
    }

    @MainActor
    func testPlaneContactPointIsProjectedOntoPlane() {
        let scene = Scene()
        let floor = Node(name: "Floor")
        floor.addComponent(ColliderComponent(shape: .plane(), material: PhysicsMaterial(restitution: 0)))
        scene.root.addChild(floor)

        let box = Node(name: "Box")
        box.position = Vector3(0, -0.2, 0)
        box.addComponent(RigidBodyComponent(linearVelocity: Vector3(0, -1, 0), linearDamping: 0))
        box.addComponent(ColliderComponent(shape: .box(size: Vector3(1, 1, 1))))
        scene.root.addChild(box)

        let world = PhysicsWorld(gravity: .zero)
        world.step(scene: scene, context: SceneUpdateContext(deltaTime: 0, simulationTime: 0, frameIndex: 0))

        guard let contact = world.contactEvents.first else {
            XCTFail("Expected a plane contact")
            return
        }
        XCTAssertEqual(contact.point.y, 0, accuracy: 0.001)
    }

    @MainActor
    func testStaticContactFrictionReducesTangentialVelocity() {
        let scene = Scene()
        let floor = Node(name: "Floor")
        floor.addComponent(ColliderComponent(
            shape: .plane(),
            material: PhysicsMaterial(friction: 1, restitution: 0)
        ))
        scene.root.addChild(floor)

        let box = Node(name: "Box")
        box.position = Vector3(0, 0.49, 0)
        let body = RigidBodyComponent(
            linearVelocity: Vector3(3, -1, 0),
            linearDamping: 0,
            angularDamping: 0
        )
        box.addComponent(body)
        box.addComponent(ColliderComponent(
            shape: .box(size: Vector3(1, 1, 1)),
            material: PhysicsMaterial(friction: 1, restitution: 0)
        ))
        scene.root.addChild(box)

        let world = PhysicsWorld(gravity: .zero)
        world.step(scene: scene, context: SceneUpdateContext(deltaTime: 0, simulationTime: 0, frameIndex: 0))

        XCTAssertLessThan(body.linearVelocity.x, 3)
        XCTAssertGreaterThan(body.linearVelocity.x, 0)
    }

    @MainActor
    func testRestingBodyGoesToSleepAfterStablePlaneContacts() {
        let scene = Scene()
        let floor = Node(name: "Floor")
        floor.addComponent(ColliderComponent(shape: .plane(), material: PhysicsMaterial(restitution: 0)))
        scene.root.addChild(floor)

        let box = Node(name: "Box")
        box.position = Vector3(0, 0.5, 0)
        let body = RigidBodyComponent(linearDamping: 0, angularDamping: 0)
        box.addComponent(body)
        box.addComponent(ColliderComponent(
            shape: .box(size: Vector3(1, 1, 1)),
            material: PhysicsMaterial(restitution: 0)
        ))
        scene.root.addChild(box)

        let world = PhysicsWorld(settings: PhysicsWorldSettings(sleepDelayFrames: 2))
        for frameIndex in 0..<3 {
            world.step(
                scene: scene,
                context: SceneUpdateContext(
                    deltaTime: 1.0 / 60.0,
                    simulationTime: Float(frameIndex) / 60.0,
                    frameIndex: UInt64(frameIndex)
                )
            )
        }

        XCTAssertTrue(body.isSleeping)
        XCTAssertEqual(body.linearVelocity, .zero)
        XCTAssertEqual(body.angularVelocity, .zero)

        let sleepingPosition = box.position
        world.step(scene: scene, context: SceneUpdateContext(deltaTime: 1, simulationTime: 1, frameIndex: 4))
        XCTAssertEqual(box.position, sleepingPosition)
        XCTAssertEqual(body.linearVelocity, .zero)
    }

    @MainActor
    func testSleepingBodyWakesWhenImpulseIsApplied() {
        let scene = Scene()
        let floor = Node(name: "Floor")
        floor.addComponent(ColliderComponent(shape: .plane(), material: PhysicsMaterial(restitution: 0)))
        scene.root.addChild(floor)

        let box = Node(name: "Box")
        box.position = Vector3(0, 0.5, 0)
        let body = RigidBodyComponent(linearDamping: 0, angularDamping: 0)
        box.addComponent(body)
        box.addComponent(ColliderComponent(
            shape: .box(size: Vector3(1, 1, 1)),
            material: PhysicsMaterial(restitution: 0)
        ))
        scene.root.addChild(box)

        let world = PhysicsWorld(settings: PhysicsWorldSettings(sleepDelayFrames: 2))
        for frameIndex in 0..<3 {
            world.step(
                scene: scene,
                context: SceneUpdateContext(
                    deltaTime: 1.0 / 60.0,
                    simulationTime: Float(frameIndex) / 60.0,
                    frameIndex: UInt64(frameIndex)
                )
            )
        }
        XCTAssertTrue(body.isSleeping)

        body.applyImpulse(Vector3(0, 1, 0))
        XCTAssertFalse(body.isSleeping)

        let positionBeforeWakeStep = box.position
        world.gravity = .zero
        world.step(scene: scene, context: SceneUpdateContext(deltaTime: 1.0 / 60.0, simulationTime: 1, frameIndex: 4))
        XCTAssertGreaterThan(box.position.y, positionBeforeWakeStep.y)
    }

    @MainActor
    func testFastDynamicContactWakesSleepingBody() {
        let scene = Scene()
        let sleeper = makeDynamicBox(name: "Sleeper", position: Vector3(0, 0, 0))
        let mover = makeDynamicBox(
            name: "Mover",
            position: Vector3(0.9, 0, 0),
            velocity: Vector3(-1, 0, 0),
            material: PhysicsMaterial(restitution: 0)
        )
        scene.root.addChild(sleeper.node)
        scene.root.addChild(mover.node)

        sleeper.body.sleep()

        let world = PhysicsWorld(gravity: .zero)
        world.step(scene: scene, context: SceneUpdateContext(deltaTime: 0, simulationTime: 0, frameIndex: 0))

        XCTAssertFalse(sleeper.body.isSleeping)
        XCTAssertLessThan(sleeper.node.position.x, 0)
    }

    @MainActor
    func testSlowDynamicContactLeavesSleepingBodyParked() {
        let scene = Scene()
        let sleeper = makeDynamicBox(name: "Sleeper", position: Vector3(0, 0, 0))
        let mover = makeDynamicBox(
            name: "Mover",
            position: Vector3(0.9, 0, 0),
            velocity: Vector3(-0.1, 0, 0),
            material: PhysicsMaterial(restitution: 0)
        )
        scene.root.addChild(sleeper.node)
        scene.root.addChild(mover.node)

        sleeper.body.sleep()

        let world = PhysicsWorld(gravity: .zero)
        world.step(scene: scene, context: SceneUpdateContext(deltaTime: 0, simulationTime: 0, frameIndex: 0))

        XCTAssertTrue(sleeper.body.isSleeping)
        XCTAssertEqual(sleeper.node.position.x, 0, accuracy: 0.001)
    }

    @MainActor
    func testRestingSphereStopsLowAngularDriftWhenSleeping() {
        let scene = Scene()
        let floor = Node(name: "Floor")
        floor.addComponent(ColliderComponent(shape: .plane(), material: PhysicsMaterial(restitution: 0)))
        scene.root.addChild(floor)

        let sphere = Node(name: "Sphere")
        sphere.position = Vector3(0, 0.5, 0)
        let body = RigidBodyComponent(
            angularVelocity: Vector3(0.04, 0.03, 0),
            linearDamping: 0,
            angularDamping: 0
        )
        sphere.addComponent(body)
        sphere.addComponent(ColliderComponent(
            shape: .sphere(radius: 0.5),
            material: PhysicsMaterial(restitution: 0)
        ))
        scene.root.addChild(sphere)

        let world = PhysicsWorld(settings: PhysicsWorldSettings(sleepDelayFrames: 2))
        for frameIndex in 0..<3 {
            world.step(
                scene: scene,
                context: SceneUpdateContext(
                    deltaTime: 1.0 / 60.0,
                    simulationTime: Float(frameIndex) / 60.0,
                    frameIndex: UInt64(frameIndex)
                )
            )
        }

        XCTAssertTrue(body.isSleeping)
        XCTAssertEqual(body.angularVelocity, .zero)

        let sleepingRotation = sphere.rotation
        world.step(scene: scene, context: SceneUpdateContext(deltaTime: 1, simulationTime: 1, frameIndex: 4))
        XCTAssertEqual(sphere.rotation, sleepingRotation)
    }

    @MainActor
    func testOffCenterStaticBoxContactAddsAngularVelocity() throws {
        let scene = Scene()
        let platform = Node(name: "Platform")
        platform.addComponent(ColliderComponent(
            shape: .box(size: Vector3(1, 1, 1)),
            material: PhysicsMaterial(restitution: 0)
        ))
        scene.root.addChild(platform)

        let box = Node(name: "Box")
        box.position = Vector3(0.75, 0.8, 0)
        let body = RigidBodyComponent(
            linearVelocity: Vector3(0, -1, 0),
            linearDamping: 0,
            angularDamping: 0
        )
        box.addComponent(body)
        box.addComponent(ColliderComponent(
            shape: .box(size: Vector3(1, 1, 1)),
            material: PhysicsMaterial(restitution: 0)
        ))
        scene.root.addChild(box)

        let world = PhysicsWorld(gravity: .zero)
        world.step(scene: scene, context: SceneUpdateContext(deltaTime: 0, simulationTime: 0, frameIndex: 0))

        XCTAssertEqual(box.position.y, 1, accuracy: 0.001)
        XCTAssertLessThan(body.angularVelocity.z, -0.01)
        // Unified static narrowphase (Step 0c): the SAT manifold sits on the mid-penetration contact
        // plane (box bottom 0.3 and static top 0.5 → y = 0.4), off-center in +x toward the overhanging
        // box — that off-center push is what produces the negative z spin. The old hardcoded top-face
        // path instead reported the clamped platform corner (0.5, 0.5, 0).
        let contactPoint = try XCTUnwrap(world.contactEvents.first?.point)
        XCTAssertEqual(contactPoint.y, 0.4, accuracy: 0.001, "manifold on the mid-penetration contact plane")
        XCTAssertGreaterThan(contactPoint.x, 0, "contact is off-center toward the overhanging box")
        XCTAssertLessThanOrEqual(contactPoint.x, 0.5, "contact stays within the static box top face")
        XCTAssertEqual(contactPoint.z, 0, accuracy: 0.001)
    }

    @MainActor
    func testManualTransformOverridePreventsSolverFromMovingBody() {
        let scene = Scene()
        let node = Node(name: "Body")
        node.position = Vector3(0, 5, 0)
        let body = RigidBodyComponent(linearVelocity: Vector3(0, -10, 0), linearDamping: 0)
        node.addComponent(body)
        node.addComponent(ColliderComponent(shape: .sphere(radius: 0.5)))
        scene.root.addChild(node)

        body.beginManualTransform()
        node.position = Vector3(0, 3, 0)

        let world = PhysicsWorld()
        world.step(scene: scene, context: SceneUpdateContext(deltaTime: 1, simulationTime: 0, frameIndex: 0))

        XCTAssertEqual(node.position, Vector3(0, 3, 0))
        XCTAssertEqual(body.linearVelocity, .zero)

        body.endManualTransform()
        world.step(scene: scene, context: SceneUpdateContext(deltaTime: 1, simulationTime: 1, frameIndex: 1))

        XCTAssertLessThan(node.position.y, 3)
    }

    @MainActor
    func testDynamicBoxesSeparateInsteadOfPassingThroughEachOther() {
        let scene = Scene()
        let first = makeDynamicBox(name: "First", position: Vector3(0, 0, 0))
        let second = makeDynamicBox(name: "Second", position: Vector3(0.75, 0, 0))
        scene.root.addChild(first.node)
        scene.root.addChild(second.node)

        let world = PhysicsWorld(gravity: .zero)
        world.step(scene: scene, context: SceneUpdateContext(deltaTime: 0, simulationTime: 0, frameIndex: 0))

        XCTAssertEqual(abs(second.node.position.x - first.node.position.x), 1, accuracy: 0.001)
        XCTAssertLessThan(first.node.position.x, 0)
        XCTAssertGreaterThan(second.node.position.x, 0.75)
        XCTAssertEqual(world.contactEvents.count, 1)
        XCTAssertEqual(world.contactEvents.first?.normal, Vector3(-1, 0, 0))
    }

    @MainActor
    func testRotatedDynamicBoxesDoNotCollideByAABBAlone() {
        let scene = Scene()
        let first = makeDynamicBox(name: "First", position: Vector3(0, 0, 0))
        let second = makeDynamicBox(name: "Second", position: Vector3(0.9, 0, 0.9))
        first.node.rotation = Vector3(0, .pi / 4, 0)
        second.node.rotation = Vector3(0, .pi / 4, 0)
        scene.root.addChild(first.node)
        scene.root.addChild(second.node)

        let world = PhysicsWorld(gravity: .zero)
        world.step(scene: scene, context: SceneUpdateContext(deltaTime: 0, simulationTime: 0, frameIndex: 0))

        XCTAssertTrue(world.contactEvents.isEmpty)
        XCTAssertEqual(first.node.position, Vector3(0, 0, 0))
        XCTAssertEqual(second.node.position, Vector3(0.9, 0, 0.9))
    }

    @MainActor
    func testRotatedDynamicBoxesSeparateAlongOrientedAxis() {
        let scene = Scene()
        let first = makeDynamicBox(name: "First", position: Vector3(0, 0, 0))
        first.node.rotation = Vector3(0, .pi / 4, 0)
        let separationAxis = first.node.worldDirection(local: Vector3(1, 0, 0))
        let second = makeDynamicBox(name: "Second", position: separationAxis * 0.8)
        second.node.rotation = first.node.rotation
        scene.root.addChild(first.node)
        scene.root.addChild(second.node)

        let world = PhysicsWorld(gravity: .zero)
        world.step(scene: scene, context: SceneUpdateContext(deltaTime: 0, simulationTime: 0, frameIndex: 0))

        let separatedDelta = second.node.position - first.node.position
        XCTAssertEqual(Vector3.dot(separatedDelta, separationAxis), 1, accuracy: 0.001)
        XCTAssertEqual(world.contactEvents.first?.normal, -separationAxis)
    }

    @MainActor
    func testDynamicPairAppliesCollisionImpulse() {
        let scene = Scene()
        let material = PhysicsMaterial(restitution: 1)
        let first = makeDynamicBox(
            name: "First",
            position: Vector3(-0.45, 0, 0),
            velocity: Vector3(2, 0, 0),
            material: material
        )
        let second = makeDynamicBox(
            name: "Second",
            position: Vector3(0.45, 0, 0),
            velocity: Vector3(-2, 0, 0),
            material: material
        )
        scene.root.addChild(first.node)
        scene.root.addChild(second.node)

        let world = PhysicsWorld(gravity: .zero)
        world.step(scene: scene, context: SceneUpdateContext(deltaTime: 0, simulationTime: 0, frameIndex: 0))

        XCTAssertLessThan(first.body.linearVelocity.x, 0)
        XCTAssertGreaterThan(second.body.linearVelocity.x, 0)
        XCTAssertLessThanOrEqual(abs(first.body.linearVelocity.x), 2.001)
        XCTAssertLessThanOrEqual(abs(second.body.linearVelocity.x), 2.001)
    }

    @MainActor
    func testMassChangesDynamicCollisionResponse() {
        let scene = Scene()
        let material = PhysicsMaterial(restitution: 0)
        let heavy = makeDynamicBox(
            name: "Heavy",
            position: Vector3(0, 0, 0),
            mass: 10,
            material: material
        )
        let light = makeDynamicBox(
            name: "Light",
            position: Vector3(0.9, 0, 0),
            velocity: Vector3(-2, 0, 0),
            mass: 1,
            material: material
        )
        scene.root.addChild(heavy.node)
        scene.root.addChild(light.node)

        let world = PhysicsWorld(gravity: .zero)
        world.step(scene: scene, context: SceneUpdateContext(deltaTime: 0, simulationTime: 0, frameIndex: 0))

        XCTAssertLessThan(abs(heavy.body.linearVelocity.x), 0.3)
        XCTAssertGreaterThan(light.body.linearVelocity.x, -0.5)
    }

    @MainActor
    func testBoxBoxFaceContactDoesNotInjectAngularVelocityWhenCentered() {
        let scene = Scene()
        let material = PhysicsMaterial(restitution: 0)
        let lower = makeDynamicBox(name: "Lower", position: Vector3(0, 0, 0), material: material)
        let upper = makeDynamicBox(
            name: "Upper",
            position: Vector3(0, 0.9, 0),
            velocity: Vector3(0, -1, 0),
            material: material
        )
        scene.root.addChild(lower.node)
        scene.root.addChild(upper.node)

        let world = PhysicsWorld(gravity: .zero)
        world.step(scene: scene, context: SceneUpdateContext(deltaTime: 0, simulationTime: 0, frameIndex: 0))

        XCTAssertEqual(lower.body.angularVelocity.length(), 0, accuracy: 0.001)
        XCTAssertEqual(upper.body.angularVelocity.length(), 0, accuracy: 0.001)
        guard let contact = world.contactEvents.first else {
            XCTFail("Expected a box-box contact")
            return
        }
        XCTAssertEqual(contact.point.x, 0, accuracy: 0.001)
        XCTAssertEqual(contact.point.z, 0, accuracy: 0.001)
    }

    @MainActor
    func testManualTransformBodyActsAsImmovableDynamicObstacle() {
        let scene = Scene()
        let edited = makeDynamicBox(name: "Edited", position: Vector3(0, 0, 0))
        let simulated = makeDynamicBox(name: "Simulated", position: Vector3(0.75, 0, 0))
        scene.root.addChild(edited.node)
        scene.root.addChild(simulated.node)

        edited.body.beginManualTransform()

        let world = PhysicsWorld(gravity: .zero)
        world.step(scene: scene, context: SceneUpdateContext(deltaTime: 0, simulationTime: 0, frameIndex: 0))

        XCTAssertEqual(edited.node.position.x, 0, accuracy: 0.001)
        XCTAssertEqual(simulated.node.position.x, 1, accuracy: 0.001)
    }

    @MainActor
    func testRenderMeshWithoutColliderDoesNotCollide() {
        let scene = Scene()
        let floor = scene.addMesh(name: "Visual Floor", mesh: Primitives.plane(width: 4, depth: 4))
        XCTAssertNotNil(floor.getComponent(MeshComponent.self))

        let sphere = Node(name: "Sphere")
        sphere.position = Vector3(0, 0.2, 0)
        let body = RigidBodyComponent(linearVelocity: Vector3(0, -1, 0), linearDamping: 0)
        sphere.addComponent(body)
        sphere.addComponent(ColliderComponent(shape: .sphere(radius: 0.25)))
        scene.root.addChild(sphere)

        let world = PhysicsWorld(gravity: .zero)
        world.step(scene: scene, context: SceneUpdateContext(deltaTime: 0.5, simulationTime: 0, frameIndex: 0))

        XCTAssertEqual(sphere.position.y, -0.3, accuracy: 0.001)
        XCTAssertTrue(world.contactEvents.isEmpty)
    }

    @MainActor
    func testSandboxSceneInstallsPhysicsSystemAndBodies() {
        let scene = PhysicsSandboxSceneBuilder.makeScene()

        XCTAssertTrue(scene.systems.contains { $0 is PhysicsSystem })
        XCTAssertGreaterThan(countComponents(RigidBodyComponent.self, in: scene.root), 0)
        XCTAssertGreaterThan(countComponents(ColliderComponent.self, in: scene.root), 0)
    }

    /// Contact materials combine both colliders: a dead ball (restitution 0) dropped on a bouncy
    /// plane must bounce, because the pair's restitution is `max(ball, plane)`, not the ball's alone.
    @MainActor
    func testPlaneMaterialParticipatesInContactRestitution() {
        let scene = Scene()
        let floor = Node(name: "Floor")
        floor.addComponent(ColliderComponent(shape: .plane(), material: PhysicsMaterial(restitution: 0.9)))
        scene.root.addChild(floor)

        let ball = Node(name: "Ball")
        ball.position = Vector3(0, 1, 0)
        ball.addComponent(RigidBodyComponent(mass: 1, linearDamping: 0))
        ball.addComponent(ColliderComponent(
            shape: .sphere(radius: 0.2),
            material: PhysicsMaterial(restitution: 0)
        ))
        scene.root.addChild(ball)
        let body = ball.getComponent(RigidBodyComponent.self)!

        let world = PhysicsWorld()
        var maximumUpwardSpeed: Float = 0
        for frame in 0..<120 {
            world.step(scene: scene, context: SceneUpdateContext(
                deltaTime: 1.0 / 60.0, simulationTime: Float(frame) / 60.0, frameIndex: UInt64(frame)
            ))
            maximumUpwardSpeed = max(maximumUpwardSpeed, body.linearVelocity.y)
        }

        XCTAssertGreaterThan(
            maximumUpwardSpeed, 1.0,
            "the bouncy plane's restitution must apply to the contact"
        )
    }

    @MainActor
    private func countComponents<T: Component>(_ type: T.Type, in node: Node) -> Int {
        let selfCount = node.getComponent(type) == nil ? 0 : 1
        return node.children.reduce(selfCount) { total, child in
            total + countComponents(type, in: child)
        }
    }

    @MainActor
    private func makeDynamicBox(
        name: String,
        position: Vector3,
        velocity: Vector3 = .zero,
        mass: Float = 1,
        material: PhysicsMaterial = PhysicsMaterial()
    ) -> (node: Node, body: RigidBodyComponent) {
        let node = Node(name: name)
        node.position = position
        let body = RigidBodyComponent(mass: mass, linearVelocity: velocity, linearDamping: 0)
        node.addComponent(body)
        node.addComponent(ColliderComponent(shape: .box(size: Vector3(1, 1, 1)), material: material))
        return (node, body)
    }

    @MainActor
    private func step(_ world: PhysicsWorld, scene: Scene, frames: Int, deltaTime: Float = 1.0 / 60.0) {
        for frameIndex in 0..<frames {
            world.step(
                scene: scene,
                context: SceneUpdateContext(
                    deltaTime: deltaTime,
                    simulationTime: Float(frameIndex) * deltaTime,
                    frameIndex: UInt64(frameIndex)
                )
            )
        }
    }

    @MainActor
    private func verticalAxisAlignment(for node: Node) -> Float {
        let worldUp = Vector3(0, 1, 0)
        return [
            abs(Vector3.dot(node.worldDirection(local: Vector3(1, 0, 0)), worldUp)),
            abs(Vector3.dot(node.worldDirection(local: Vector3(0, 1, 0)), worldUp)),
            abs(Vector3.dot(node.worldDirection(local: Vector3(0, 0, 1)), worldUp))
        ].max() ?? 0
    }

    @MainActor
    private func minimumWorldY(forBox node: Node, size: Vector3) -> Float {
        let half = Vector3(abs(size.x), abs(size.y), abs(size.z)) * 0.5
        var minimumY = Float.greatestFiniteMagnitude

        for xSign in [-1.0 as Float, 1.0 as Float] {
            for ySign in [-1.0 as Float, 1.0 as Float] {
                for zSign in [-1.0 as Float, 1.0 as Float] {
                    let local = Vector3(half.x * xSign, half.y * ySign, half.z * zSign)
                    let world = node.worldMatrix * Vector4(local.x, local.y, local.z, 1)
                    minimumY = min(minimumY, world.y)
                }
            }
        }

        return minimumY
    }
}

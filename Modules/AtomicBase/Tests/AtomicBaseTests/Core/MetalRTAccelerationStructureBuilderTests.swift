import Metal
import XCTest
@testable import AtomicBase

@MainActor
final class MetalRTAccelerationStructureBuilderTests: XCTestCase {
    func testEmptySnapshotProducesNoFrameAndKeepsMemoryEmpty() throws {
        let device = try makeRaytracingDevice()
        let commandBuffer = try makeCommandBuffer(device: device)
        let builder = MetalRTAccelerationStructureBuilder(device: device)

        let result = builder.makeFrameResult(snapshot: try makeEmptySnapshot(), commandBuffer: commandBuffer)

        XCTAssertNil(result.frame)
        XCTAssertFalse(result.didReuseCachedFrame)
        XCTAssertEqual(builder.memoryByteCount, 0)
    }

    func testBuildsAccelerationStructuresFromSnapshotGeometry() throws {
        let device = try makeRaytracingDevice()
        let commandBuffer = try makeCommandBuffer(device: device)
        let builder = MetalRTAccelerationStructureBuilder(device: device)
        let snapshot = try makeGeometrySnapshot()

        let frame = try XCTUnwrap(builder.makeFrame(snapshot: snapshot, commandBuffer: commandBuffer))
        commandBuffer.commit()
        commandBuffer.waitUntilCompleted()

        XCTAssertEqual(commandBuffer.status, .completed)
        XCTAssertNil(commandBuffer.error)
        XCTAssertEqual(frame.primitiveCount, snapshot.items.reduce(0) { $0 + $1.triangleCount })
        XCTAssertEqual(frame.instanceCount, snapshot.items.count)
        XCTAssertEqual(frame.bottomLevelAccelerationStructures.count, snapshot.items.count)
        XCTAssertEqual(frame.instanceGeometryIndices, Array(snapshot.items.indices))
        XCTAssertEqual(frame.instancePrimitiveOffsetBuffer.length, snapshot.items.count * MemoryLayout<UInt32>.stride)
        let offsets = UnsafeBufferPointer(
            start: frame.instancePrimitiveOffsetBuffer.contents().bindMemory(to: UInt32.self, capacity: frame.instanceCount),
            count: frame.instanceCount
        )
        XCTAssertEqual(Array(offsets), [0, UInt32(snapshot.items[0].triangleCount)])
        XCTAssertGreaterThan(frame.memoryByteCount, 0)
        XCTAssertEqual(builder.memoryByteCount, frame.memoryByteCount)
    }

    func testReusesCachedFrameForUnchangedSnapshotGeometry() throws {
        let device = try makeRaytracingDevice()
        let builder = MetalRTAccelerationStructureBuilder(device: device)
        let snapshot = try makeGeometrySnapshot()

        let firstCommandBuffer = try makeCommandBuffer(device: device)
        let firstResult = builder.makeFrameResult(snapshot: snapshot, commandBuffer: firstCommandBuffer)
        let firstFrame = try XCTUnwrap(firstResult.frame)
        firstCommandBuffer.commit()
        firstCommandBuffer.waitUntilCompleted()

        let secondCommandBuffer = try makeCommandBuffer(device: device)
        let secondResult = builder.makeFrameResult(snapshot: snapshot, commandBuffer: secondCommandBuffer)
        let secondFrame = try XCTUnwrap(secondResult.frame)
        secondCommandBuffer.commit()
        secondCommandBuffer.waitUntilCompleted()

        XCTAssertFalse(firstResult.didReuseCachedFrame)
        XCTAssertTrue(secondResult.didReuseCachedFrame)
        XCTAssertEqual(resourceIdentity(firstFrame.topLevelAccelerationStructure), resourceIdentity(secondFrame.topLevelAccelerationStructure))
        XCTAssertEqual(firstFrame.memoryByteCount, secondFrame.memoryByteCount)
        XCTAssertEqual(firstFrame.primitiveCount, secondFrame.primitiveCount)
        XCTAssertEqual(firstFrame.instanceCount, secondFrame.instanceCount)
    }

    func testMovingObjectReusesCachedBLASRebuildingOnlyTheTopLevel() throws {
        let device = try makeRaytracingDevice()
        let builder = MetalRTAccelerationStructureBuilder(device: device)

        let scene = Scene(environment: SceneEnvironment(background: .color(Vector3(0, 0, 0), colorEncoding: .linear)))
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 8), lookAt: Vector3(0, 0, 0), fov: 45, far: 20)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        scene.addMesh(
            name: "Static",
            mesh: Primitives.cube(size: 1),
            material: BasicMaterial(color: Vector3(0.8, 0.8, 0.8), colorEncoding: .linear),
            position: Vector3(-1, 0, 0)
        )
        let movingNode = scene.addMesh(
            name: "Moving",
            mesh: Primitives.cube(size: 1),
            material: BasicMaterial(color: Vector3(0.2, 0.4, 0.6), colorEncoding: .linear),
            position: Vector3(1, 0, 0)
        )

        let firstCommandBuffer = try makeCommandBuffer(device: device)
        let firstFrame = try XCTUnwrap(builder.makeFrame(
            snapshot: SceneRenderSnapshot.make(scene: scene, camera: camera),
            commandBuffer: firstCommandBuffer
        ))
        firstCommandBuffer.commit()
        firstCommandBuffer.waitUntilCompleted()
        let blasBefore = firstFrame.bottomLevelAccelerationStructures.map(resourceIdentity)
        let tlasBefore = resourceIdentity(firstFrame.topLevelAccelerationStructure)
        XCTAssertEqual(blasBefore.count, 2)

        // Move one object: its transform changes, but its mesh geometry (meshContentVersion) does not.
        movingNode.position = Vector3(3, 0, 0)
        let secondCommandBuffer = try makeCommandBuffer(device: device)
        let secondResult = builder.makeFrameResult(
            snapshot: SceneRenderSnapshot.make(scene: scene, camera: camera),
            commandBuffer: secondCommandBuffer
        )
        let secondFrame = try XCTUnwrap(secondResult.frame)
        secondCommandBuffer.commit()
        secondCommandBuffer.waitUntilCompleted()

        // A moved transform means the whole frame can't be reused — the (cheap) TLAS is rebuilt...
        XCTAssertFalse(secondResult.didReuseCachedFrame)
        XCTAssertNotEqual(tlasBefore, resourceIdentity(secondFrame.topLevelAccelerationStructure))
        // ...but every BLAS is reused: moving an object never rebuilds bottom-level geometry.
        XCTAssertEqual(secondFrame.bottomLevelAccelerationStructures.map(resourceIdentity), blasBefore)
    }

    private func makeRaytracingDevice() throws -> MTLDevice {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal device unavailable")
        }
        guard device.supportsRaytracing else {
            throw XCTSkip("Metal ray tracing is unavailable on this device")
        }
        return device
    }

    private func makeCommandBuffer(device: MTLDevice) throws -> MTLCommandBuffer {
        let queue = try XCTUnwrap(device.makeCommandQueue())
        return try XCTUnwrap(queue.makeCommandBuffer())
    }

    private func resourceIdentity(_ resource: any MTLAccelerationStructure) -> ObjectIdentifier {
        ObjectIdentifier(resource as AnyObject)
    }

    private func makeEmptySnapshot() throws -> SceneRenderSnapshot {
        let scene = Scene(environment: SceneEnvironment(background: .color(Vector3(0, 0, 0), colorEncoding: .linear)))
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 6), lookAt: Vector3(0, 0, 0), fov: 45, far: 20)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        return SceneRenderSnapshot.make(scene: scene, camera: camera)
    }

    private func makeGeometrySnapshot() throws -> SceneRenderSnapshot {
        let scene = Scene(environment: SceneEnvironment(background: .color(Vector3(0, 0, 0), colorEncoding: .linear)))
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 8), lookAt: Vector3(0, 0, 0), fov: 45, far: 20)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        scene.addMesh(
            name: "Indexed cube",
            mesh: Primitives.cube(size: 1),
            material: BasicMaterial(color: Vector3(0.8, 0.8, 0.8), colorEncoding: .linear),
            position: Vector3(-1, 0, 0)
        )
        scene.addMesh(
            name: "Triangle",
            mesh: Mesh(vertices: [
                Vertex(position: Vector3(0, 0, 0), color: Vector3(1, 1, 1)),
                Vertex(position: Vector3(1, 0, 0), color: Vector3(1, 1, 1)),
                Vertex(position: Vector3(0, 1, 0), color: Vector3(1, 1, 1))
            ]),
            material: BasicMaterial(color: Vector3(0.2, 0.4, 0.6), colorEncoding: .linear),
            position: Vector3(1, 0, 0)
        )
        return SceneRenderSnapshot.make(scene: scene, camera: camera)
    }
}

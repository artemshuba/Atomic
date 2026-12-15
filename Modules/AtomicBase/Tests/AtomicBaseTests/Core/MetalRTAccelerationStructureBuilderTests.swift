import Metal
import XCTest
@testable import AtomicBase

@MainActor
final class MetalRTAccelerationStructureBuilderTests: XCTestCase {
    func testSharedBufferAllocationFailureRejectsWholeFrameAndRecovers() throws {
        let device = try makeRaytracingDevice()
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 8), lookAt: .zero)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        scene.addMesh(name: "First", mesh: Primitives.cube(), position: Vector3(-1, 0, 0))
        scene.addMesh(name: "Second", mesh: Primitives.cube(), position: Vector3(1, 0, 0))
        let snapshot = SceneRenderSnapshot.make(scene: scene, camera: camera)
        XCTAssertEqual(snapshot.items.count, 2)

        // Vertex/index/primitive-data buffers for both distinct meshes, followed by both instance-data
        // buffers. Fail after an earlier BLAS was encoded as well as before the first one exists.
        for failedAllocation in 1...8 {
            var allocations = 0
            var shouldFail = true
            let builder = MetalRTAccelerationStructureBuilder(device: device) { bytes, count in
                allocations += 1
                if shouldFail && allocations == failedAllocation { return nil }
                return device.makeBuffer(bytes: bytes, length: count, options: .storageModeShared)
            }
            let failedCommand = try makeCommandBuffer(device: device)
            let failed = builder.makeFrameResult(snapshot: snapshot, commandBuffer: failedCommand)
            XCTAssertNil(failed.frame, "Allocation \(failedAllocation) must not publish a partial frame")
            XCTAssertFalse(failed.didReuseCachedFrame)
            XCTAssertEqual(builder.memoryByteCount, 0)
            failedCommand.commit()
            failedCommand.waitUntilCompleted()
            XCTAssertEqual(failedCommand.status, .completed)
            XCTAssertNil(failedCommand.error)

            shouldFail = false
            let recoveryCommand = try makeCommandBuffer(device: device)
            let recovered = builder.makeFrameResult(snapshot: snapshot, commandBuffer: recoveryCommand)
            let frame = try XCTUnwrap(recovered.frame)
            XCTAssertFalse(recovered.didReuseCachedFrame, "A failed attempt must not publish its cache key")
            XCTAssertEqual(frame.instanceCount, 2)
            XCTAssertEqual(frame.primitiveCount, 24)
            XCTAssertEqual(frame.instanceGeometryIndices, [0, 1])
            XCTAssertEqual(recovered.buildStats.bottomLevelBuilt, 2)
            recoveryCommand.commit()
            recoveryCommand.waitUntilCompleted()
            XCTAssertEqual(recoveryCommand.status, .completed)
            XCTAssertNil(recoveryCommand.error)
        }
    }

    /// A scene met for the first time builds its meshes over several frames, then costs a top level only.
    func testMissingMeshesAreBuiltInPortions() throws {
        let device = try makeRaytracingDevice()
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 8), lookAt: .zero)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        let meshCount = MetalRTAccelerationStructureBuilder.portionMeshCount * 2 + 3
        for index in 0..<meshCount {
            scene.addMesh(name: "Cube \(index)", mesh: Primitives.cube(size: 1 + Float(index) / 100))
        }
        let snapshot = SceneRenderSnapshot.make(scene: scene, camera: camera)
        let builder = MetalRTAccelerationStructureBuilder(device: device)
        func portion() throws -> MetalRTAccelerationStructureBuilder.PortionResult {
            let command = try makeCommandBuffer(device: device)
            let result = builder.buildMissingMeshes(of: snapshot, commandBuffer: command)
            command.commit()
            command.waitUntilCompleted()
            XCTAssertNil(command.error)
            return result
        }

        XCTAssertEqual(try portion(), .partial)
        let firstPortionBytes = builder.memoryByteCount
        XCTAssertGreaterThan(firstPortionBytes, 0)
        XCTAssertEqual(try portion(), .partial)
        XCTAssertGreaterThan(builder.memoryByteCount, firstPortionBytes)
        XCTAssertEqual(try portion(), .partial)
        XCTAssertEqual(try portion(), .complete)

        let command = try makeCommandBuffer(device: device)
        let result = builder.makeFrameResult(snapshot: snapshot, commandBuffer: command)
        command.commit()
        command.waitUntilCompleted()
        XCTAssertNil(command.error)
        XCTAssertEqual(try XCTUnwrap(result.frame).instanceCount, meshCount)
        XCTAssertEqual(result.buildStats.bottomLevelBuilt, 0)
        XCTAssertEqual(builder.memoryByteCount, result.frame?.memoryByteCount, "No portion is counted twice")
        XCTAssertEqual(try portion(), .complete)
    }

    func testSharedMeshBuildsOneBLASOnColdFrame() throws {
        let device = try makeRaytracingDevice()
        guard device.supportsRaytracing else { throw XCTSkip("Hardware ray tracing unavailable") }
        let queue = try XCTUnwrap(device.makeCommandQueue())
        let commandBuffer = try XCTUnwrap(queue.makeCommandBuffer())
        let builder = MetalRTAccelerationStructureBuilder(device: device)
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 8), lookAt: .zero)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        let sharedMesh = Primitives.cube(size: 1)
        for index in 0..<4 {
            scene.addMesh(
                name: "Instance \(index)",
                mesh: sharedMesh,
                position: Vector3(Float(index) - 1.5, 0, 0)
            )
        }
        let snapshot = SceneRenderSnapshot.make(scene: scene, camera: camera)
        XCTAssertEqual(Set(snapshot.items.map(\.meshID)).count, 1)
        let result = builder.makeFrameResult(snapshot: snapshot, commandBuffer: commandBuffer)
        let frame = try XCTUnwrap(result.frame)
        commandBuffer.commit()
        commandBuffer.waitUntilCompleted()
        XCTAssertEqual(commandBuffer.status, .completed)
        XCTAssertNil(commandBuffer.error)
        XCTAssertEqual(frame.instanceCount, 4)
        XCTAssertEqual(result.buildStats.bottomLevelBuilt, 1, "BLAS construction must scale with unique mesh revisions, not instance count.")
        XCTAssertEqual(
            Set(frame.bottomLevelAccelerationStructures.map { ObjectIdentifier($0 as AnyObject) }).count,
            1,
            "All four instances must reference the same local-space acceleration structure."
        )
    }

    func testCoexistingGenerationsReuseIndependentlyThenSharedDeformationBuildsOnce() throws {
        let device = try makeRaytracingDevice()
        let builder = MetalRTAccelerationStructureBuilder(device: device)
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 10), lookAt: .zero)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        let original = Primitives.cube(size: 1)
        var deformed = original
        deformed.mutateVertices { vertices in
            for index in vertices.indices { vertices[index].position.y *= 1.5 }
        }
        XCTAssertEqual(original.id, deformed.id)
        XCTAssertNotEqual(original.contentVersion, deformed.contentVersion)
        let nodes = [original, deformed, original, deformed].enumerated().map { index, mesh in
            scene.addMesh(name: "Generation \(index)", mesh: mesh, position: Vector3(Float(index) - 1.5, 0, 0))
        }
        func build() throws -> (MetalRTAccelerationStructureBuildResult, [UInt64: ObjectIdentifier]) {
            let snapshot = SceneRenderSnapshot.make(scene: scene, camera: camera)
            let command = try makeCommandBuffer(device: device)
            let result = builder.makeFrameResult(snapshot: snapshot, commandBuffer: command)
            let frame = try XCTUnwrap(result.frame)
            command.commit()
            command.waitUntilCompleted()
            XCTAssertEqual(command.status, .completed)
            XCTAssertNil(command.error)
            XCTAssertEqual(frame.instanceCount, 4)
            XCTAssertEqual(frame.primitiveCount, 48)
            XCTAssertEqual(frame.instanceGeometryIndices, [0, 1, 2, 3])
            let offsets = UnsafeBufferPointer(start: frame.instancePrimitiveOffsetBuffer.contents()
                .assumingMemoryBound(to: UInt32.self), count: 4)
            XCTAssertEqual(Array(offsets), [0, 12, 24, 36])
            var identities: [UInt64: ObjectIdentifier] = [:]
            for (item, structure) in zip(snapshot.items, frame.bottomLevelAccelerationStructures) {
                let identity = resourceIdentity(structure)
                if let previous = identities[item.meshContentVersion] { XCTAssertEqual(identity, previous) }
                identities[item.meshContentVersion] = identity
            }
            return (result, identities)
        }
        let (cold, firstIDs) = try build()
        XCTAssertEqual(cold.buildStats.bottomLevelBuilt, 2)
        XCTAssertEqual(Set(firstIDs.values).count, 2)
        nodes[0].position.y = 0.25
        let (moved, movedIDs) = try build()
        XCTAssertEqual(moved.buildStats.bottomLevelBuilt, 0)
        XCTAssertEqual(moved.buildStats.bottomLevelReused, 4)
        XCTAssertEqual(movedIDs, firstIDs)
        deformed.mutateVertices { vertices in
            for index in vertices.indices { vertices[index].position.x *= 1.2 }
        }
        for node in nodes { node.getComponent(MeshComponent.self)?.mesh = deformed }
        let (changed, changedIDs) = try build()
        XCTAssertEqual(changed.buildStats.bottomLevelBuilt, 1)
        XCTAssertEqual(changed.buildStats.bottomLevelReused, 3)
        XCTAssertEqual(changedIDs.count, 1)
    }

    func testSharedFrameMemoryIsUniqueAndUnsubmittedResidencyIsIncluded() throws {
        let device = try makeRaytracingDevice()
        let builder = MetalRTAccelerationStructureBuilder(device: device)
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 10), lookAt: .zero)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        let mesh = Primitives.cube(size: 1)
        let nodes = (0..<4).map { scene.addMesh(name: "Shared \($0)", mesh: mesh) }
        func build() throws -> MetalRTAccelerationStructureFrame {
            let command = try makeCommandBuffer(device: device)
            let frame = try XCTUnwrap(builder.makeFrame(
                snapshot: SceneRenderSnapshot.make(scene: scene, camera: camera), commandBuffer: command))
            command.commit()
            command.waitUntilCompleted()
            XCTAssertEqual(command.status, .completed)
            XCTAssertNil(command.error)
            return frame
        }
        _ = try build()
        nodes[0].position.y = 0.1
        let warm = try build() // TLAS build only: no bottom-level scratch in this frame.
        let geometryBytes = mesh.vertices.count * MemoryLayout<SIMD3<Float>>.stride
            + mesh.indices.count * MemoryLayout<UInt32>.stride
            + (mesh.indices.count / 3) * MetalRTPrimitiveVertexData.stride
        let uniqueBLASBytes = warm.bottomLevelAccelerationStructures[0].allocatedSize + geometryBytes
        let instanceBytes = 4 * MemoryLayout<MTLAccelerationStructureInstanceDescriptor>.stride
        let descriptor = MTLInstanceAccelerationStructureDescriptor()
        descriptor.usage = [.preferFastBuild]
        descriptor.instancedAccelerationStructures = warm.bottomLevelAccelerationStructures
        descriptor.instanceCount = 4
        descriptor.instanceDescriptorBuffer = try XCTUnwrap(device.makeBuffer(length: instanceBytes))
        let topLevelScratchBytes = device.accelerationStructureSizes(descriptor: descriptor).buildScratchBufferSize
        let expected = uniqueBLASBytes + warm.topLevelAccelerationStructure.allocatedSize
            + instanceBytes + warm.instancePrimitiveOffsetBuffer.length + topLevelScratchBytes
        XCTAssertEqual(warm.memoryByteCount, expected, "Four references must count one shared allocation")
        XCTAssertEqual(builder.memoryByteCount, expected)

        for node in nodes { node.removeFromParent() }
        scene.addMesh(name: "Replacement", mesh: Primitives.cube(size: 0.5))
        let replacement = try build()
        XCTAssertEqual(builder.memoryByteCount, replacement.memoryByteCount + uniqueBLASBytes,
                       "Retained unsubmitted generations are still builder-owned memory")
        builder.reset()
        XCTAssertEqual(builder.memoryByteCount, 0, "External frames may outlive builder residency")
        withExtendedLifetime(warm) {}
    }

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

    func testFirstFrameBuildsEveryBottomLevelAndTheTopLevel() throws {
        let device = try makeRaytracingDevice()
        let builder = MetalRTAccelerationStructureBuilder(device: device)
        let snapshot = try makeGeometrySnapshot()

        let commandBuffer = try makeCommandBuffer(device: device)
        let result = builder.makeFrameResult(snapshot: snapshot, commandBuffer: commandBuffer)
        commandBuffer.commit()
        commandBuffer.waitUntilCompleted()

        XCTAssertNotNil(result.frame)
        XCTAssertFalse(result.didReuseCachedFrame)
        // Cold cache: every mesh's BLAS is built, none reused, and the TLAS is built.
        XCTAssertEqual(result.buildStats.bottomLevelBuilt, snapshot.items.count)
        XCTAssertEqual(result.buildStats.bottomLevelReused, 0)
        XCTAssertTrue(result.buildStats.topLevelRebuilt)
    }

    func testUnchangedStaticSceneRebuildsNothingAfterWarmUp() throws {
        let device = try makeRaytracingDevice()
        let builder = MetalRTAccelerationStructureBuilder(device: device)
        let snapshot = try makeGeometrySnapshot()

        let firstCommandBuffer = try makeCommandBuffer(device: device)
        _ = builder.makeFrameResult(snapshot: snapshot, commandBuffer: firstCommandBuffer)
        firstCommandBuffer.commit()
        firstCommandBuffer.waitUntilCompleted()

        // A second identical snapshot must reuse the whole frame: no BLAS work, no TLAS work.
        let secondCommandBuffer = try makeCommandBuffer(device: device)
        let secondResult = builder.makeFrameResult(snapshot: snapshot, commandBuffer: secondCommandBuffer)
        secondCommandBuffer.commit()
        secondCommandBuffer.waitUntilCompleted()

        XCTAssertTrue(secondResult.didReuseCachedFrame)
        XCTAssertEqual(secondResult.buildStats.bottomLevelBuilt, 0)
        XCTAssertEqual(secondResult.buildStats.bottomLevelReused, 0)
        XCTAssertFalse(secondResult.buildStats.topLevelRebuilt)
    }

    func testRigidMoverRebuildsOnlyTheTopLevelRegardlessOfSceneSize() throws {
        let device = try makeRaytracingDevice()
        let builder = MetalRTAccelerationStructureBuilder(device: device)

        // A large static set (many meshes) plus one small rigid mover.
        let scene = Scene(environment: SceneEnvironment(background: .color(Vector3(0, 0, 0), colorEncoding: .linear)))
        let cameraNode = scene.addCamera(position: Vector3(0, 4, 40), lookAt: Vector3(0, 0, 0), fov: 45, far: 200)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        let staticCount = 24
        for index in 0..<staticCount {
            scene.addMesh(
                name: "Static\(index)",
                mesh: Primitives.cube(size: 1),
                material: BasicMaterial(color: Vector3(0.8, 0.8, 0.8), colorEncoding: .linear),
                position: Vector3(Float(index) - 12, 0, 0)
            )
        }
        let mover = scene.addMesh(
            name: "Mover",
            mesh: Primitives.cube(size: 1),
            material: BasicMaterial(color: Vector3(0.2, 0.4, 0.6), colorEncoding: .linear),
            position: Vector3(0, 2, 0)
        )
        let totalMeshes = staticCount + 1

        let firstCommandBuffer = try makeCommandBuffer(device: device)
        let firstResult = builder.makeFrameResult(
            snapshot: SceneRenderSnapshot.make(scene: scene, camera: camera),
            commandBuffer: firstCommandBuffer
        )
        firstCommandBuffer.commit()
        firstCommandBuffer.waitUntilCompleted()
        XCTAssertEqual(firstResult.buildStats.bottomLevelBuilt, totalMeshes)

        // Move only the mover (and the camera) — nothing deforms.
        mover.position = Vector3(3, 2, 0)
        cameraNode.position = Vector3(2, 4, 40)
        let secondCommandBuffer = try makeCommandBuffer(device: device)
        let secondResult = builder.makeFrameResult(
            snapshot: SceneRenderSnapshot.make(scene: scene, camera: camera),
            commandBuffer: secondCommandBuffer
        )
        secondCommandBuffer.commit()
        secondCommandBuffer.waitUntilCompleted()

        // The whole scene is reused at the bottom level; only the (cheap) top level rebuilds. The cost
        // is proportional to instance count, not the static triangle set — this is the fast path.
        XCTAssertEqual(secondResult.buildStats.bottomLevelBuilt, 0)
        XCTAssertEqual(secondResult.buildStats.bottomLevelReused, totalMeshes)
        XCTAssertTrue(secondResult.buildStats.topLevelRebuilt)
        XCTAssertFalse(secondResult.didReuseCachedFrame)
    }

    func testDeformingOneMeshRebuildsOnlyThatBottomLevel() throws {
        let device = try makeRaytracingDevice()
        let builder = MetalRTAccelerationStructureBuilder(device: device)

        let scene = Scene(environment: SceneEnvironment(background: .color(Vector3(0, 0, 0), colorEncoding: .linear)))
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 12), lookAt: Vector3(0, 0, 0), fov: 45, far: 40)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        for index in 0..<5 {
            scene.addMesh(
                name: "Static\(index)",
                mesh: Primitives.cube(size: 1),
                material: BasicMaterial(color: Vector3(0.8, 0.8, 0.8), colorEncoding: .linear),
                position: Vector3(Float(index) - 2, 0, 0)
            )
        }
        let deformingNode = scene.addMesh(
            name: "Deforming",
            mesh: Primitives.cube(size: 1),
            material: BasicMaterial(color: Vector3(0.2, 0.4, 0.6), colorEncoding: .linear),
            position: Vector3(0, 3, 0)
        )
        let deformingComponent = try XCTUnwrap(deformingNode.getComponent(MeshComponent.self))
        let totalMeshes = 6

        let firstCommandBuffer = try makeCommandBuffer(device: device)
        let firstResult = builder.makeFrameResult(
            snapshot: SceneRenderSnapshot.make(scene: scene, camera: camera),
            commandBuffer: firstCommandBuffer
        )
        firstCommandBuffer.commit()
        firstCommandBuffer.waitUntilCompleted()
        XCTAssertEqual(firstResult.buildStats.bottomLevelBuilt, totalMeshes)

        // Deform one mesh in place: its contentVersion bumps, so only its BLAS re-encodes.
        deformingComponent.mesh.mutateVertices { vertices in
            for index in vertices.indices {
                vertices[index].position.y *= 1.2
            }
        }
        let secondCommandBuffer = try makeCommandBuffer(device: device)
        let secondResult = builder.makeFrameResult(
            snapshot: SceneRenderSnapshot.make(scene: scene, camera: camera),
            commandBuffer: secondCommandBuffer
        )
        secondCommandBuffer.commit()
        secondCommandBuffer.waitUntilCompleted()

        // Exactly one BLAS rebuilt (the deformed mesh); the rest reused; the TLAS rebuilt.
        XCTAssertEqual(secondResult.buildStats.bottomLevelBuilt, 1)
        XCTAssertEqual(secondResult.buildStats.bottomLevelReused, totalMeshes - 1)
        XCTAssertTrue(secondResult.buildStats.topLevelRebuilt)
        XCTAssertFalse(secondResult.didReuseCachedFrame)
    }

    /// Perf probe (no wall-clock asserts): prints before/after acceleration ms on a synthetic
    /// large-static + N-movers fixture, and asserts the partition invariant (moved-set-proportional
    /// bottom-level cost). The build-time print documents the win without a flaky timing gate.
    func testMoversFixturePerfProbe() throws {
        let device = try makeRaytracingDevice()
        let builder = MetalRTAccelerationStructureBuilder(device: device)

        let scene = Scene(environment: SceneEnvironment(background: .color(Vector3(0, 0, 0), colorEncoding: .linear)))
        let cameraNode = scene.addCamera(position: Vector3(0, 20, 120), lookAt: Vector3(0, 0, 0), fov: 45, far: 500)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))

        // Large static set (heavier meshes) + a small set of movers.
        let staticCount = 40
        for index in 0..<staticCount {
            scene.addMesh(
                name: "Static\(index)",
                mesh: Primitives.sphere(radius: 1, latitudeSegments: 16, longitudeSegments: 24),
                material: BasicMaterial(color: Vector3(0.8, 0.8, 0.8), colorEncoding: .linear),
                position: Vector3(Float(index % 10) * 3 - 15, 0, Float(index / 10) * 3)
            )
        }
        let moverCount = 4
        var movers: [Node] = []
        for index in 0..<moverCount {
            let node = scene.addMesh(
                name: "Mover\(index)",
                mesh: Primitives.cube(size: 1),
                material: BasicMaterial(color: Vector3(0.2, 0.4, 0.6), colorEncoding: .linear),
                position: Vector3(Float(index) * 2 - 3, 6, 0)
            )
            movers.append(node)
        }

        let coldCommandBuffer = try makeCommandBuffer(device: device)
        let coldResult = builder.makeFrameResult(
            snapshot: SceneRenderSnapshot.make(scene: scene, camera: camera),
            commandBuffer: coldCommandBuffer
        )
        coldCommandBuffer.commit()
        coldCommandBuffer.waitUntilCompleted()

        // Move only the movers.
        for (index, node) in movers.enumerated() {
            node.position = Vector3(Float(index) * 2 - 3, 6, 3)
        }
        let warmCommandBuffer = try makeCommandBuffer(device: device)
        let warmResult = builder.makeFrameResult(
            snapshot: SceneRenderSnapshot.make(scene: scene, camera: camera),
            commandBuffer: warmCommandBuffer
        )
        warmCommandBuffer.commit()
        warmCommandBuffer.waitUntilCompleted()

        let coldMs = coldResult.buildTimeSeconds * 1000
        let warmMs = warmResult.buildTimeSeconds * 1000
        print("[pt-dynamic-geometry] accel build ms — cold(all \(staticCount + moverCount) BLAS + TLAS)=\(String(format: "%.3f", coldMs)) warm(movers only, \(moverCount) moved → 0 BLAS + TLAS)=\(String(format: "%.3f", warmMs))")

        // Partition invariant: moving the movers rebuilds no bottom-level geometry.
        XCTAssertEqual(coldResult.buildStats.bottomLevelBuilt, staticCount + moverCount)
        XCTAssertEqual(warmResult.buildStats.bottomLevelBuilt, 0)
        XCTAssertEqual(warmResult.buildStats.bottomLevelReused, staticCount + moverCount)
        XCTAssertTrue(warmResult.buildStats.topLevelRebuilt)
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

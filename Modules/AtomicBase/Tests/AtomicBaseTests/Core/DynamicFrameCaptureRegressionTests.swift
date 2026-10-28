import XCTest
@testable import AtomicBase

/// Regressions in how a dynamic frame captures its scene.
@MainActor
final class DynamicFrameCaptureRegressionTests: XCTestCase {
    private func makeScene() throws -> (Scene, CameraComponent) {
        let scene = Scene()
        let node = scene.addCamera(position: Vector3(0, 0, 10), lookAt: .zero, fov: 60, far: 100)
        return (scene, try XCTUnwrap(node.getComponent(CameraComponent.self)))
    }

    func testLightDimmerChangesWithStationaryCamera() throws {
        for indexed in [false, true] {
            let (scene, camera) = try makeScene()
            let node = scene.addLight(type: .point, intensity: 4)
            let light = try XCTUnwrap(node.getComponent(LightComponent.self))
            let collector = SceneRenderCollector()
            collector.useSpatialIndex = indexed
            XCTAssertEqual(try XCTUnwrap(collector.collect(scene: scene, camera: camera).lights.first).intensity, 4)

            light.intensityMultiplier = 0.25

            XCTAssertEqual(try XCTUnwrap(collector.collect(scene: scene, camera: camera).lights.first).intensity, 1)

        }
    }

    func testBillboardAnimationChangesWithStationaryCamera() throws {
        for indexed in [false, true] {
            let (scene, camera) = try makeScene()
            let node = scene.addNode(name: "Billboard")
            let billboard = BillboardComponent(spriteSheet: ParticleSpriteSheet(columns: 4, rows: 1), framesPerSecond: 10)
            node.addComponent(billboard)
            let collector = SceneRenderCollector()
            collector.useSpatialIndex = indexed
            let initial = try XCTUnwrap(collector.collect(scene: scene, camera: camera).particleBatches.first?.instances.first)
            XCTAssertEqual(initial.spriteFrame, 0)

            scene.update(0.1)
            XCTAssertEqual(billboard.spriteFrame, 1)

            let rendered = try XCTUnwrap(collector.collect(scene: scene, camera: camera).particleBatches.first?.instances.first)
            XCTAssertEqual(rendered.spriteFrame, 1)

        }
    }

    func testBillboardMovementChangesWithStationaryCamera() throws {
        for indexed in [false, true] {
            let (scene, camera) = try makeScene()
            let node = scene.addNode(name: "Billboard")
            node.addComponent(BillboardComponent())
            let collector = SceneRenderCollector()
            collector.useSpatialIndex = indexed
            _ = collector.collect(scene: scene, camera: camera)

            node.position = Vector3(2, 0, 0)

            let rendered = try XCTUnwrap(collector.collect(scene: scene, camera: camera).particleBatches.first?.instances.first)
            XCTAssertEqual(rendered.worldPosition, Vector3(2, 0, 0))

        }
    }

    func testEmitterBurstAppearsWithStationaryCamera() throws {
        for indexed in [false, true] {
            let (scene, camera) = try makeScene()
            let node = scene.addNode(name: "Emitter")
            let emitter = ParticleEmitterComponent(isEmitting: false)
            node.addComponent(emitter)
            let collector = SceneRenderCollector()
            collector.useSpatialIndex = indexed
            XCTAssertTrue(collector.collect(scene: scene, camera: camera).particleBatches.isEmpty)

            emitter.emitBurst(1)
            XCTAssertEqual(emitter.liveParticleCount, 1)

            XCTAssertEqual(collector.collect(scene: scene, camera: camera).particleBatches.first?.instances.count, 1)

        }
    }

    func testStaticCameraSnapshotReuseMustRefreshDynamicTextureRevision() throws {
        for indexed in [false, true] {
            let (scene, camera) = try makeScene()
            let collector = SceneRenderCollector()
            collector.useSpatialIndex = indexed
            let asset = DynamicTextureAsset(
                width: 1, height: 1, mipmapped: false, initialBytes: [255, 0, 0, 255]
            )
            scene.addMesh(
                name: "Dynamic texture",
                mesh: Primitives.cube(size: 1),
                material: TextureMaterial(diffuse: .dynamic(asset, colorEncoding: .linear), lightingEnabled: false)
            )
            let firstSubmission = collector.collect(scene: scene, camera: camera)
            let first = RenderFrameSnapshot(submission: firstSubmission, camera: camera)
            XCTAssertTrue(asset.replaceSlice([0, 255, 0, 255]))
            let nextSubmission = collector.collect(scene: scene, camera: camera)
            XCTAssertTrue(collector.lastCollectWasCacheHit, "This is the reuse branch MetalRenderer takes for a static camera.")
            let reused = RenderFrameSnapshot(
                reusingItemStoresFrom: first,
                submission: nextSubmission, camera: camera,
                settings: first.settings,
                target: first.target,
                time: 1
            )
            let fresh = RenderFrameSnapshot(submission: nextSubmission, camera: camera)
            let freshRevision = try XCTUnwrap(fresh.activeTextureReferences.first?.dynamicFrameSnapshot?.revision)
            let reusedRevision = try XCTUnwrap(reused.activeTextureReferences.first?.dynamicFrameSnapshot?.revision)
            XCTAssertEqual(freshRevision, 1)
            XCTAssertEqual(reusedRevision, freshRevision, "An updated dynamic asset must reach the next frame without camera or scene changes.")

        }
    }

    func testStaticCameraSnapshotReuseMustRefreshDocumentedManualMaterialPhase() throws {
        for indexed in [false, true] {
            let (scene, camera) = try makeScene()
            let collector = SceneRenderCollector()
            collector.useSpatialIndex = indexed
            let material = PortalBackdropMaterial(timeSource: .manual, animationPhase: 1)
            scene.addMesh(name: "Manual backdrop", mesh: Primitives.cube(size: 1), material: material)
            let first = RenderFrameSnapshot(submission: collector.collect(scene: scene, camera: camera), camera: camera)
            // PortalBackdropMaterial.animationPhase explicitly promises this cheap in-place update.
            material.animationPhase = 2
            let nextSubmission = collector.collect(scene: scene, camera: camera)
            XCTAssertTrue(collector.lastCollectWasCacheHit)
            let reused = RenderFrameSnapshot(
                reusingItemStoresFrom: first,
                submission: nextSubmission, camera: camera,
                settings: first.settings,
                target: first.target,
                time: 1
            )
            let fresh = RenderFrameSnapshot(submission: nextSubmission, camera: camera)
            guard case .portalBackdrop(let freshMaterial) = try XCTUnwrap(fresh.visibleItems.first).material,
                  case .portalBackdrop(let reusedMaterial) = try XCTUnwrap(reused.visibleItems.first).material else {
                return XCTFail("The scene must retain its portal material.")
            }
            XCTAssertEqual(freshMaterial.animationPhase, 2)
            XCTAssertEqual(reusedMaterial.animationPhase, 2, "Manual phase must refresh even when collect reuses the unchanged item membership.")

        }
    }
}

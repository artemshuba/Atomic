import Metal
import XCTest
@testable import AtomicBase

/// Scalable emitter sampling.
///
/// Two limits made a scene lit by its own geometry unrepresentable: the path tracer evaluated only 8
/// analytic lights while raster collected 64 — so a host with more had to invent a ranking and discard
/// the rest — and any drop was silent. Emissive geometry, by contrast, has never had a cap; what it
/// needed was proof that its per-frame list is not rebuilt on every frame.
final class PathTracerEmitterScalingTests: XCTestCase {

    // MARK: - Analytic light budget

    func testPathTracerPacksTheFullAnalyticLightBudget() {
        let lights = (0..<MetalRenderer.maxPathTracerAnalyticLights).map { index in
            RenderLight(
                type: .point,
                position: Vector3(Float(index), 0, 0),
                direction: Vector3(0, -1, 0),
                color: Vector3(1, 1, 1),
                intensity: 1,
                range: 10
            )
        }

        let packed = MetalPathTracerPass.packLights(lights)

        XCTAssertEqual(packed.count, MetalRenderer.maxPathTracerAnalyticLights)
        XCTAssertEqual(packed.count, 64, "the path tracer no longer stops at 8 analytic lights")
        // The last light must carry real data — under the old cap everything past index 7 was empty.
        XCTAssertEqual(packed[63].positionAndType.x, 63)
        XCTAssertEqual(packed[63].colorAndIntensity.w, 1)
    }

    @MainActor
    func testCollectorReportsDroppedLightsRatherThanDroppingThemSilently() throws {
        let budget = RendererShadowSettings.maxAnalyticLights
        let surplus = 6
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 40), lookAt: .zero, fov: 60, far: 200)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        for index in 0..<(budget + surplus) {
            scene.addLight(
                type: .point,
                color: Vector3(1, 1, 1),
                intensity: Float(index + 1),
                range: 10,
                position: Vector3(Float(index % 8) - 4, Float(index / 8) - 4, 0)
            )
        }

        let submission = SceneRenderCollector(maxLights: budget).collect(scene: scene, camera: camera)

        XCTAssertEqual(submission.lights.count, budget)
        XCTAssertEqual(
            submission.droppedLightCount, surplus,
            "the renderer owns the selection, but the host must be able to see that it dropped lights"
        )
    }

    @MainActor
    func testNoLightsAreDroppedWithinBudget() throws {
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 20), lookAt: .zero, fov: 60, far: 100)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        for index in 0..<12 {
            scene.addLight(type: .point, color: Vector3(1, 1, 1), intensity: 1, range: 10,
                           position: Vector3(Float(index) - 6, 0, 0))
        }

        // The renderer builds its collector at the engine budget; `SceneRenderCollector()`'s own default
        // is deliberately smaller and unchanged here.
        let submission = SceneRenderCollector(maxLights: RendererShadowSettings.maxAnalyticLights)
            .collect(scene: scene, camera: camera)

        XCTAssertEqual(submission.lights.count, 12)
        XCTAssertEqual(submission.droppedLightCount, 0)
    }

    // MARK: - Emissive geometry

    @MainActor
    func testManyEmissiveSurfacesAllEnterTheLightListWithoutHostRanking() throws {
        let fixtureCount = 120
        let scene = Scene(environment: SceneEnvironment(
            background: .color(Vector3(0, 0, 0), colorEncoding: .linear),
            ambientLight: .none
        ))
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 40), lookAt: .zero, fov: 60, far: 200)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        for index in 0..<fixtureCount {
            let material = BasicMaterial(color: Vector3(0.2, 0.2, 0.2), colorEncoding: .linear)
            material.emissionColor = Vector3(1, 0.9, 0.7)
            material.emissionStrength = 2
            scene.addMesh(
                name: "Fixture\(index)",
                mesh: Primitives.quad(size: 0.5),
                material: material,
                position: Vector3(Float(index % 12) - 6, Float(index / 12) - 5, 0)
            )
        }

        let snapshot = SceneRenderSnapshot.make(scene: scene, camera: camera)
        let emissiveLights = MetalPathTracerPass.packEmissiveLights(from: snapshot)

        XCTAssertEqual(
            emissiveLights.count, fixtureCount * 2,
            "every emissive triangle of every fixture is a sampling candidate — no cap, no host budgeting"
        )
        XCTAssertEqual(snapshot.lights.count, 0, "the scene carries no analytic lights at all")
    }

    /// The emissive list plus its alias table is O(emissive triangles) to build and upload. A settled
    /// scene must not pay it every frame; an emission edit must take effect immediately.
    @MainActor
    func testEmissiveListIsCachedAcrossUnchangedFramesAndInvalidatedByAnEmissionEdit() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal device unavailable") }
        let library = try makeAtomicBaseLibrary(device: device)
        let queue = try XCTUnwrap(device.makeCommandQueue())
        let cache = MetalResourceCache(device: device)
        let pass = MetalPathTracerPass(device: device, maximumDimension: 32, frameSlotCount: 1)
        try pass.configure(library: library)

        let scene = Scene(environment: SceneEnvironment(
            background: .color(Vector3(0, 0, 0), colorEncoding: .linear),
            ambientLight: .color(Vector3(0.05, 0.05, 0.05))
        ))
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 12), lookAt: .zero, fov: 60, far: 100)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        let emissiveMaterial = BasicMaterial(color: Vector3(0.1, 0.1, 0.1), colorEncoding: .linear)
        emissiveMaterial.emissionColor = Vector3(1, 1, 1)
        emissiveMaterial.emissionStrength = 3
        for index in 0..<16 {
            scene.addMesh(
                name: "Panel\(index)",
                mesh: Primitives.quad(size: 0.4),
                material: emissiveMaterial,
                position: Vector3(Float(index % 4) - 1.5, Float(index / 4) - 1.5, 0)
            )
        }

        let first = try renderFrame(pass: pass, scene: scene, camera: camera, queue: queue, cache: cache)
        XCTAssertEqual(first.pathTracerEmissiveRebuildCount, 1, "the first frame has nothing cached")
        XCTAssertEqual(first.pathTracerEmissiveTriangleCount, 32)

        for step in 1...3 {
            let settled = try renderFrame(pass: pass, scene: scene, camera: camera, queue: queue, cache: cache)
            XCTAssertEqual(
                settled.pathTracerEmissiveRebuildCount, 0,
                "step \(step): an unchanged scene must not rebuild or re-upload the emitter list"
            )
            XCTAssertEqual(settled.pathTracerEmissiveTriangleCount, 32)
        }

        emissiveMaterial.emissionStrength = 6
        let edited = try renderFrame(pass: pass, scene: scene, camera: camera, queue: queue, cache: cache)
        XCTAssertEqual(
            edited.pathTracerEmissiveRebuildCount, 1,
            "an emission edit must take effect immediately — the cache is keyed on emissive content"
        )
    }

    // MARK: - Helpers

    @MainActor
    private func renderFrame(
        pass: MetalPathTracerPass,
        scene: Scene,
        camera: CameraComponent,
        queue: MTLCommandQueue,
        cache: MetalResourceCache
    ) throws -> RendererStats {
        let snapshot = SceneRenderSnapshot.make(scene: scene, camera: camera)
        let commandBuffer = try XCTUnwrap(queue.makeCommandBuffer())
        var stats = RendererStats()
        _ = try XCTUnwrap(pass.render(
            snapshot: snapshot,
            requestedWidth: 32,
            requestedHeight: 32,
            exposure: 0,
            toneMappingMode: .none,
            frameSlot: 0,
            commandBuffer: commandBuffer,
            resourceCache: cache,
            stats: &stats
        ))
        commandBuffer.commit()
        commandBuffer.waitUntilCompleted()
        XCTAssertNil(commandBuffer.error)
        return stats
    }

    private func makeAtomicBaseLibrary(device: MTLDevice) throws -> MTLLibrary {
        let testBundle = Bundle(for: PathTracerEmitterScalingTests.self)
        for bundle in [testBundle, Bundle.main] {
            if let resourceURL = bundle.url(forResource: "Atomic_AtomicBase", withExtension: "bundle"),
               let resourceBundle = Bundle(url: resourceURL),
               let library = try? device.makeDefaultLibrary(bundle: resourceBundle) {
                return library
            }
            if let library = try? device.makeDefaultLibrary(bundle: bundle) {
                return library
            }
        }
        throw XCTSkip("AtomicBase Metal library unavailable")
    }
}

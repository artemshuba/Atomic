import Metal
import XCTest
@testable import AtomicBase

/// Behavioral cache-hit + invalidation coverage for the static point-light cube-shadow cache
/// (``MetalPointShadowPass``) and the `RendererStats.pointShadowRerenderCount` counter.
///
/// With `cacheStaticShadows` on, a shadow-casting point light whose position/range/identity and whose
/// caster set are unchanged must reuse its retained cube slice — re-rasterizing 6 faces of the whole
/// caster set every frame is expensive and produces byte-identical output (the retained private texture
/// is sampled either way), so it is invisible to correctness tests. These run two shadow passes with
/// unchanged input and assert the slice re-renders exactly once (`pointShadowRerenderCount == 0` on the
/// second pass), plus invalidation when a caster moves (caster generation bumps) or the light moves.
///
///
/// The spot pass (spot and area lights) has the same cache, keyed on the light's pose,
/// range, cone and the caster generation; the spot tests at the end cover it through the snapshot path.
final class StaticShadowCacheEffectivenessTests: XCTestCase {
    @MainActor
    private func makeCasterSubmission() throws -> (submission: SceneRenderSubmission, camera: CameraComponent) {
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 2, 6), lookAt: Vector3(0, 0, 0), fov: 60, far: 50)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        // A shadow-casting caster (main-layer meshes cast by default) so `submission.shadowItems` is
        // non-empty — the pass rasterizes real geometry on a miss.
        _ = scene.addMesh(name: "Caster", mesh: Primitives.cube(size: 1), position: Vector3(0, 0.5, 0))
        let submission = SceneRenderCollector().collect(scene: scene, camera: camera)
        XCTAssertFalse(submission.shadowItems.isEmpty, "The caster mesh must produce a shadow item.")
        return (submission, camera)
    }

    @MainActor
    private func makeConfiguredPass(device: MTLDevice) throws -> MetalPointShadowPass {
        let library = try makeAtomicBaseLibrary(device: device)
        let pass = MetalPointShadowPass(device: device, cubeSize: 64, maxLights: 4)
        try pass.configure(library: library)
        pass.cacheStaticShadows = true
        return pass
    }

    @MainActor
    private func runPass(
        _ pass: MetalPointShadowPass,
        snapshot: RenderFrameSnapshot,
        light: MetalPointShadowPass.Light,
        casterGeneration: UInt64,
        queue: MTLCommandQueue,
        resourceCache: MetalResourceCache
    ) throws -> Int {
        var stats = RendererStats()
        let commandBuffer = try XCTUnwrap(queue.makeCommandBuffer())
        pass.render(
            snapshot: snapshot,
            lights: [light],
            casterGeneration: casterGeneration,
            commandBuffer: commandBuffer,
            resourceCache: resourceCache,
            stats: &stats
        )
        commandBuffer.commit()
        commandBuffer.waitUntilCompleted()
        return stats.pointShadowRerenderCount
    }

    /// A static point light over a static caster set re-renders its cube slice once, then reuses it.
    /// A silent 100%-miss would show `pointShadowRerenderCount == 1` on the second pass.
    @MainActor
    func testStaticPointShadowRerendersOnce() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal device unavailable") }
        let queue = try XCTUnwrap(device.makeCommandQueue())
        let resourceCache = MetalResourceCache(device: device)
        let pass = try makeConfiguredPass(device: device)
        let (submission, camera) = try makeCasterSubmission()
        let snapshot = RenderFrameSnapshot(submission: submission, camera: camera)
        // Stable identity for the light across passes (the cache keys on the node id).
        let node = Node(name: "Light")
        let light = MetalPointShadowPass.Light(position: Vector3(1, 2, 1), range: 10, slice: 0, id: ObjectIdentifier(node))
        let generation: UInt64 = 0x1234

        let first = try runPass(pass, snapshot: snapshot, light: light, casterGeneration: generation, queue: queue, resourceCache: resourceCache)
        XCTAssertEqual(first, 1, "First pass must render the light's cube slice once.")

        let second = try runPass(pass, snapshot: snapshot, light: light, casterGeneration: generation, queue: queue, resourceCache: resourceCache)
        XCTAssertEqual(
            second,
            0,
            "An unchanged static point light must reuse its cached cube slice instead of re-rendering."
        )
    }

    /// A moved caster bumps the caster generation, invalidating every cached slice, so the light's slice
    /// re-renders once more.
    @MainActor
    func testCasterMovementInvalidatesShadow() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal device unavailable") }
        let queue = try XCTUnwrap(device.makeCommandQueue())
        let resourceCache = MetalResourceCache(device: device)
        let pass = try makeConfiguredPass(device: device)
        let (submission, camera) = try makeCasterSubmission()
        let snapshot = RenderFrameSnapshot(submission: submission, camera: camera)
        let node = Node(name: "Light")
        let light = MetalPointShadowPass.Light(position: Vector3(1, 2, 1), range: 10, slice: 0, id: ObjectIdentifier(node))

        _ = try runPass(pass, snapshot: snapshot, light: light, casterGeneration: 0x1, queue: queue, resourceCache: resourceCache)
        let settled = try runPass(pass, snapshot: snapshot, light: light, casterGeneration: 0x1, queue: queue, resourceCache: resourceCache)
        XCTAssertEqual(settled, 0)

        // A different caster generation models a caster moving/appearing/disappearing.
        let afterCasterMove = try runPass(pass, snapshot: snapshot, light: light, casterGeneration: 0x2, queue: queue, resourceCache: resourceCache)
        XCTAssertEqual(
            afterCasterMove,
            1,
            "A caster-generation change must re-render the point shadow slice exactly once."
        )
    }

    /// Moving the light itself changes its slice content, so its shadow re-renders once more.
    @MainActor
    func testLightMovementInvalidatesShadow() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal device unavailable") }
        let queue = try XCTUnwrap(device.makeCommandQueue())
        let resourceCache = MetalResourceCache(device: device)
        let pass = try makeConfiguredPass(device: device)
        let (submission, camera) = try makeCasterSubmission()
        let snapshot = RenderFrameSnapshot(submission: submission, camera: camera)
        let node = Node(name: "Light")
        let identity = ObjectIdentifier(node)
        let generation: UInt64 = 0x9

        let stationary = MetalPointShadowPass.Light(position: Vector3(1, 2, 1), range: 10, slice: 0, id: identity)
        _ = try runPass(pass, snapshot: snapshot, light: stationary, casterGeneration: generation, queue: queue, resourceCache: resourceCache)
        let settled = try runPass(pass, snapshot: snapshot, light: stationary, casterGeneration: generation, queue: queue, resourceCache: resourceCache)
        XCTAssertEqual(settled, 0)

        let moved = MetalPointShadowPass.Light(position: Vector3(2, 2, 1), range: 10, slice: 0, id: identity)
        let afterMove = try runPass(pass, snapshot: snapshot, light: moved, casterGeneration: generation, queue: queue, resourceCache: resourceCache)
        XCTAssertEqual(
            afterMove,
            1,
            "A moved point light must re-render its shadow slice exactly once."
        )
    }

    private func makeAtomicBaseLibrary(device: MTLDevice) throws -> MTLLibrary {
        let testBundle = Bundle(for: StaticShadowCacheEffectivenessTests.self)
        for bundle in [testBundle, Bundle.main] {
            if let url = bundle.url(forResource: "Atomic_AtomicBase", withExtension: "bundle"),
               let resourceBundle = Bundle(url: url),
               let library = try? device.makeDefaultLibrary(bundle: resourceBundle) {
                return library
            }
            if let library = try? device.makeDefaultLibrary(bundle: bundle) {
                return library
            }
        }
        throw XCTSkip("AtomicBase Metal library unavailable")
    }

    // MARK: - Spot slices

    @MainActor
    private func runSpotPass(
        _ pass: MetalSpotShadowPass,
        snapshot: RenderFrameSnapshot,
        light: MetalSpotShadowPass.Light,
        casterGeneration: UInt64,
        queue: MTLCommandQueue,
        resourceCache: MetalResourceCache
    ) throws -> Int {
        var stats = RendererStats()
        let commandBuffer = try XCTUnwrap(queue.makeCommandBuffer())
        pass.render(snapshot: snapshot, lights: [light], casterGeneration: casterGeneration,
                    commandBuffer: commandBuffer, resourceCache: resourceCache, stats: &stats)
        commandBuffer.commit()
        commandBuffer.waitUntilCompleted()
        return stats.spotShadowRerenderCount
    }

    @MainActor
    private func makeSpotFixture() throws -> (MetalSpotShadowPass, RenderFrameSnapshot, MTLCommandQueue, MetalResourceCache) {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal device unavailable") }
        let queue = try XCTUnwrap(device.makeCommandQueue())
        let resourceCache = MetalResourceCache(device: device)
        let pass = MetalSpotShadowPass(device: device, mapSize: 64, maxLights: 4)
        try pass.configure(library: try makeAtomicBaseLibrary(device: device))
        pass.cacheStaticShadows = true
        let (submission, camera) = try makeCasterSubmission()
        let snapshot = RenderFrameSnapshot(submission: submission, camera: camera)
        var stats = RendererStats()
        for item in submission.shadowItems {
            _ = resourceCache.buffers(for: item.mesh, stats: &stats)
        }
        return (pass, snapshot, queue, resourceCache)
    }

    /// A static spot or area light redraws its slice once, then reuses it; moving it or a caster redraws
    /// it once more.
    @MainActor
    func testStaticSpotShadowRerendersOnceAndFollowsChanges() throws {
        let (pass, snapshot, queue, resourceCache) = try makeSpotFixture()
        let light = MetalSpotShadowPass.Light(position: Vector3(0, 3, 0), direction: Vector3(0, -1, 0),
                                              range: 10, outerConeAngle: 1.2, slice: 0)

        XCTAssertEqual(try runSpotPass(pass, snapshot: snapshot, light: light, casterGeneration: 1,
                                       queue: queue, resourceCache: resourceCache), 1)
        XCTAssertEqual(try runSpotPass(pass, snapshot: snapshot, light: light, casterGeneration: 1,
                                       queue: queue, resourceCache: resourceCache), 0,
                       "an unchanged spot light reuses its slice")
        XCTAssertEqual(try runSpotPass(pass, snapshot: snapshot, light: light, casterGeneration: 2,
                                       queue: queue, resourceCache: resourceCache), 1,
                       "a caster change redraws the slice once")
        var moved = light
        moved.position = Vector3(1, 3, 0)
        XCTAssertEqual(try runSpotPass(pass, snapshot: snapshot, light: moved, casterGeneration: 2,
                                       queue: queue, resourceCache: resourceCache), 1,
                       "a moved light redraws its slice once")
        pass.invalidateCachedContents()
        XCTAssertEqual(try runSpotPass(pass, snapshot: snapshot, light: moved, casterGeneration: 2,
                                       queue: queue, resourceCache: resourceCache), 1,
                       "after a failed frame the slice is redrawn")
    }

    /// With the cache off every active slice redraws every frame, as before the cache existed.
    @MainActor
    func testSpotCacheOffRedrawsEveryFrame() throws {
        let (pass, snapshot, queue, resourceCache) = try makeSpotFixture()
        pass.cacheStaticShadows = false
        let light = MetalSpotShadowPass.Light(position: Vector3(0, 3, 0), direction: Vector3(0, -1, 0),
                                              range: 10, outerConeAngle: 1.2, slice: 0)

        _ = try runSpotPass(pass, snapshot: snapshot, light: light, casterGeneration: 1,
                            queue: queue, resourceCache: resourceCache)
        XCTAssertEqual(try runSpotPass(pass, snapshot: snapshot, light: light, casterGeneration: 1,
                                       queue: queue, resourceCache: resourceCache), 1)
    }
}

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
/// The spot pass is intentionally not covered here: it has no static-shadow cache (it re-renders every
/// active slice every frame), so a cache-hit assertion would be hollow. `spotShadowRerenderCount`
/// surfaces that cost so a future spot cache can be validated the same way.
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
        submission: SceneRenderSubmission,
        light: MetalPointShadowPass.Light,
        casterGeneration: UInt64,
        queue: MTLCommandQueue,
        resourceCache: MetalResourceCache
    ) throws -> Int {
        var stats = RendererStats()
        let commandBuffer = try XCTUnwrap(queue.makeCommandBuffer())
        pass.render(
            submission: submission,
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
        let (submission, _) = try makeCasterSubmission()
        // Stable identity for the light across passes (the cache keys on the node id).
        let node = Node(name: "Light")
        let light = MetalPointShadowPass.Light(position: Vector3(1, 2, 1), range: 10, slice: 0, id: ObjectIdentifier(node))
        let generation: UInt64 = 0x1234

        let first = try runPass(pass, submission: submission, light: light, casterGeneration: generation, queue: queue, resourceCache: resourceCache)
        XCTAssertEqual(first, 1, "First pass must render the light's cube slice once.")

        let second = try runPass(pass, submission: submission, light: light, casterGeneration: generation, queue: queue, resourceCache: resourceCache)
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
        let (submission, _) = try makeCasterSubmission()
        let node = Node(name: "Light")
        let light = MetalPointShadowPass.Light(position: Vector3(1, 2, 1), range: 10, slice: 0, id: ObjectIdentifier(node))

        _ = try runPass(pass, submission: submission, light: light, casterGeneration: 0x1, queue: queue, resourceCache: resourceCache)
        let settled = try runPass(pass, submission: submission, light: light, casterGeneration: 0x1, queue: queue, resourceCache: resourceCache)
        XCTAssertEqual(settled, 0)

        // A different caster generation models a caster moving/appearing/disappearing.
        let afterCasterMove = try runPass(pass, submission: submission, light: light, casterGeneration: 0x2, queue: queue, resourceCache: resourceCache)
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
        let (submission, _) = try makeCasterSubmission()
        let node = Node(name: "Light")
        let identity = ObjectIdentifier(node)
        let generation: UInt64 = 0x9

        let stationary = MetalPointShadowPass.Light(position: Vector3(1, 2, 1), range: 10, slice: 0, id: identity)
        _ = try runPass(pass, submission: submission, light: stationary, casterGeneration: generation, queue: queue, resourceCache: resourceCache)
        let settled = try runPass(pass, submission: submission, light: stationary, casterGeneration: generation, queue: queue, resourceCache: resourceCache)
        XCTAssertEqual(settled, 0)

        let moved = MetalPointShadowPass.Light(position: Vector3(2, 2, 1), range: 10, slice: 0, id: identity)
        let afterMove = try runPass(pass, submission: submission, light: moved, casterGeneration: generation, queue: queue, resourceCache: resourceCache)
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
}

import MetalKit
import XCTest
@testable import AtomicBase

@MainActor
final class ParticleEmitterTests: XCTestCase {
    /// Keeps emitter scenes alive for the duration of a test (the emitter holds its node weakly, and
    /// the node is owned by its scene), so discarding the return value does not deallocate the node.
    private var retainedScenes: [Scene] = []

    private func makeEmitterNode(
        _ emitter: ParticleEmitterComponent,
        position: Vector3 = .zero
    ) -> (Scene, Node) {
        let scene = Scene()
        let node = scene.addNode(name: "Emitter", position: position)
        node.addComponent(emitter)
        retainedScenes.append(scene)
        return (scene, node)
    }

    // MARK: - Emission

    /// Continuous emission spawns at `rate * dt` and never exceeds `maxParticles`.
    func testEmissionRespectsRateAndCap() {
        let emitter = ParticleEmitterComponent(
            emissionRate: 100, maxParticles: 10, lifetime: 10)
        _ = makeEmitterNode(emitter)

        emitter.update(deltaTime: 0.1) // 100 * 0.1 = 10 requested
        XCTAssertEqual(emitter.liveParticleCount, 10)
        emitter.update(deltaTime: 0.1) // already at the cap
        XCTAssertEqual(emitter.liveParticleCount, 10)
    }

    /// Particles are removed once they outlive `lifetime`.
    func testParticlesExpireAfterLifetime() {
        let emitter = ParticleEmitterComponent(
            isEmitting: false, lifetime: 0.5)
        _ = makeEmitterNode(emitter)

        emitter.emitBurst(5)
        XCTAssertEqual(emitter.liveParticleCount, 5)
        emitter.update(deltaTime: 0.6) // past lifetime
        XCTAssertEqual(emitter.liveParticleCount, 0)
    }

    /// A detached emitter spawns nothing (no world position to emit from).
    func testDetachedEmitterDoesNotSpawn() {
        let emitter = ParticleEmitterComponent(emissionRate: 100)
        emitter.update(deltaTime: 1)
        emitter.emitBurst(10)
        XCTAssertEqual(emitter.liveParticleCount, 0)
    }

    /// `emitBurst` spawns immediately for one-shot effects.
    func testBurstSpawnsImmediately() {
        let emitter = ParticleEmitterComponent(isEmitting: false, maxParticles: 100)
        _ = makeEmitterNode(emitter)
        emitter.emitBurst(32)
        XCTAssertEqual(emitter.liveParticleCount, 32)
        XCTAssertEqual(emitter.captureParticleBatch()?.instances.count, 32)
    }

    // MARK: - Simulation

    /// Acceleration integrates into velocity and position (e.g. gravity pulls particles down).
    func testAccelerationMovesParticles() throws {
        let emitter = ParticleEmitterComponent(
            isEmitting: false, lifetime: 10, initialSpeed: 0,
            acceleration: Vector3(0, -10, 0))
        _ = makeEmitterNode(emitter, position: .zero)
        emitter.emitBurst(1)
        emitter.update(deltaTime: 0.1)

        let y = try XCTUnwrap(emitter.captureParticleBatch()?.instances.first?.worldPosition.y)
        XCTAssertLessThan(y, 0, "gravity should pull the particle below its spawn height")
    }

    /// Appearance interpolates from start to end over a particle's normalized age.
    func testAppearanceInterpolatesOverLife() throws {
        let emitter = ParticleEmitterComponent(
            isEmitting: false, lifetime: 1, initialSpeed: 0,
            startSize: 2, endSize: 0, startAlpha: 1, endAlpha: 0)
        _ = makeEmitterNode(emitter)
        emitter.emitBurst(1)

        let born = try XCTUnwrap(emitter.captureParticleBatch()?.instances.first)
        XCTAssertEqual(born.alpha, 1, accuracy: 0.001)
        XCTAssertEqual(born.size, 2, accuracy: 0.001)

        emitter.update(deltaTime: 0.5) // halfway through life
        let midlife = try XCTUnwrap(emitter.captureParticleBatch()?.instances.first)
        XCTAssertEqual(midlife.alpha, 0.5, accuracy: 0.05)
        XCTAssertEqual(midlife.size, 1, accuracy: 0.05)
    }

    /// Same seed + same inputs produce identical simulation output.
    func testSimulationIsDeterministicForSeed() throws {
        func run() throws -> [Vector3] {
            let emitter = ParticleEmitterComponent(
                isEmitting: false, seed: 42, lifetime: 10,
                emissionSpread: .pi, initialSpeed: 2, speedVariation: 0.5)
            _ = makeEmitterNode(emitter)
            emitter.emitBurst(16)
            emitter.update(deltaTime: 0.1)
            return try XCTUnwrap(emitter.captureParticleBatch()).instances.map(\.worldPosition)
        }
        XCTAssertEqual(try run(), try run())
    }

    // MARK: - Collection

    /// The collector gathers an emitter's live particles into the submission.
    func testCollectorGathersEmitterParticles() throws {
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 5), lookAt: .zero, fov: 60)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        let emitter = ParticleEmitterComponent(isEmitting: false, maxParticles: 64)
        scene.addNode(name: "Emitter").addComponent(emitter)
        emitter.emitBurst(20)

        let submission = SceneRenderCollector().collect(scene: scene, camera: camera)
        XCTAssertEqual(submission.particleBatches.count, 1)
        XCTAssertEqual(submission.particleBatches.first?.instances.count, 20)
    }

    // MARK: - Rendering

    /// A burst of large additive particles renders visible pixels through the offscreen renderer.
    func testEmitterBurstRendersVisiblePixels() async throws {
        let renderer = try MetalRenderer()
        let scene = Scene(environment: SceneEnvironment(
            background: .color(Vector3(0, 0, 0), colorEncoding: .linear)))
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 6), lookAt: .zero, fov: 60)
        let emitter = ParticleEmitterComponent(
            isEmitting: false, maxParticles: 64, initialSpeed: 0,
            startSize: 2, startColor: Vector3(0.2, 0.6, 1), startAlpha: 1,
            blendMode: .additive, shape: .softCircle)
        scene.addNode(name: "Emitter").addComponent(emitter)
        emitter.emitBurst(8)

        let __pt51 = await renderer.renderImage(
            scene: scene, camera: cameraNode,
            size: CGSize(width: 64, height: 64), supersampleFactor: 1)
        let image = try XCTUnwrap(__pt51)

        let center = image.rgba8Pixels
        let centerIndex = (32 * 64 + 32) * 4
        let brightness = Int(center[centerIndex]) + Int(center[centerIndex + 1]) + Int(center[centerIndex + 2])
        XCTAssertGreaterThan(brightness, 30, "additive particles should light the image center")
    }
}

import Foundation
import XCTest
import AtomicAssets
@testable import AtomicBase

final class AssetEffectsTests: XCTestCase {
    @MainActor
    func testBackgroundLoaderAndYieldingAssemblyPreserveEffectsAndRejectMalformedInput() async throws {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("effects-background-\(UUID()).ascene")
        defer { try? FileManager.default.removeItem(at: url) }
        let data = try AssetRecipe(AssetGroup {
            ParticleEmitter(rate: 60, seed: 9)
            PointLight(intensity: 3).flicker()
        }).encoded()
        try data.write(to: url)
        let loader = AtomicSceneBuildProductLoader()
        let request = SceneBuildProductLoadRequest(url: url)
        let job = SceneBuildWorker().build { reporter in
            try await loader.loadSceneBuildProduct(request, reporter: reporter)
        }
        let product = try await job.value()
        XCTAssertTrue(product.issues.isEmpty)
        let scene = Scene()
        let nodes = await scene.addSceneAsset(product.sceneAsset, commitOptions: .init(batchSize: 1))
        XCTAssertEqual(nodes[0].getComponent(ParticleEmitterComponent.self)?.seed, 9)
        XCTAssertEqual(nodes[1].getComponent(LightIntensityAnimationComponent.self)?.baseIntensity, 3)
        var object = try XCTUnwrap(JSONSerialization.jsonObject(with: data) as? [String: Any])
        var entries = try XCTUnwrap(object["nodes"] as? [[String: Any]])
        var particles = try XCTUnwrap(entries[0]["particles"] as? [String: Any])
        particles["rate"] = -1
        entries[0]["particles"] = particles; object["nodes"] = entries
        try JSONSerialization.data(withJSONObject: object).write(to: url)
        let invalid = SceneBuildWorker().build { reporter in
            try await loader.loadSceneBuildProduct(request, reporter: reporter)
        }
        do { _ = try await invalid.value(); XCTFail("Malformed native effects must fail before assembly") }
        catch { XCTAssertTrue(error is EffectAssetError) }
    }

    @MainActor
    func testSwiftRecipeLoadsParticlesAndLightAndWarmsAfterPlacement() async throws {
        var emitter = ParticleEmitter(rate: 60, lifetime: 2, seed: 42)
            .motion(speed: 1, spread: 0).prewarmed(seconds: 0.5)
            .spriteSheet(AssetSpriteSheet(width: 2, height: 1, columns: 2,
                                         pixels: Data([255, 128, 0, 255, 255, 0, 0, 64])))
        emitter.settings.speedVariation = 0
        emitter.settings.lifetimeVariation = 0
        let recipe = AssetRecipe(AssetGroup {
            emitter
            PointLight(intensity: 4).flicker(amount: 0.2, speed: 9, seed: 42)
        })
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("effects-\(UUID()).arecipe")
        defer { try? FileManager.default.removeItem(at: url) }
        try recipe.encoded().write(to: url)
        let loaded = try await AtomicAssetRecipeLoader.load(at: url, context: AssetLoadingContext(registry: AssetRegistry()))
        XCTAssertTrue(loaded.issues.isEmpty)
        XCTAssertEqual(loaded.nodes[0].particles?.seed, 42)
        let scene = Scene()
        let parent = Node(name: "Placed")
        parent.position = Vector3(5, 2, -3)
        let nodes = scene.addSceneNodes(loaded.nodes, parent: parent)
        let particles = try XCTUnwrap(nodes[0].getComponent(ParticleEmitterComponent.self))
        XCTAssertEqual(particles.liveParticleCount, 0)
        XCTAssertEqual(particles.texture?.textureAsset?.bytes, [255, 128, 0, 255, 255, 0, 0, 64])
        scene.root.addChild(parent)
        scene.update(1 / 60)
        let batch = try XCTUnwrap(particles.captureParticleBatch())
        XCTAssertEqual(batch.instances.count, 31)
        XCTAssertEqual(batch.instances[0].worldPosition.x, 5, accuracy: 0.0001)
        XCTAssertEqual(batch.instances[0].worldPosition.y, 2.5, accuracy: 0.0001)
        XCTAssertEqual(batch.instances[0].worldPosition.z, -3, accuracy: 0.0001)
        XCTAssertEqual(batch.instances.last?.worldPosition, Vector3(5, 2, -3))
        XCTAssertEqual(batch.spriteSheet?.columns, 2)
        XCTAssertTrue(parent.hasAssetEffects)
        let light = try XCTUnwrap(nodes[1].getComponent(LightComponent.self))
        let phase = 42.0, t = Double(Float(1) / 60) * 9
        let wave = 0.6 * sin(t + phase) + 0.28 * sin(t * 1.73 + phase * 0.7) + 0.12 * sin(t * 3.13 + phase * 1.3)
        XCTAssertEqual(light.intensity, 4 * (1 + 0.2 * Float(wave)), accuracy: 0.0001)
        let intensity = light.intensity
        parent.setAssetEffectsPaused(true)
        scene.update(0.25)
        XCTAssertEqual(particles.captureParticleBatch()?.instances.first?.worldPosition, batch.instances.first?.worldPosition)
        XCTAssertEqual(light.intensity, intensity)
        parent.setAssetEffectsPaused(false)
        scene.update(1 / 60)
        XCTAssertEqual(try XCTUnwrap(particles.captureParticleBatch()).instances[0].worldPosition.y, 2.5 + 1 / 60, accuracy: 0.0001)
    }

    @MainActor
    func testSeededEmittersRepeatAndLightRemainsBoundedWithoutCompounding() throws {
        var settings = SceneParticleEmitterAsset()
        settings.seed = 7
        let a = try settings.makeEmitter(), b = try settings.makeEmitter()
        let scene = Scene()
        scene.addNode(name: "A").addComponent(a)
        scene.addNode(name: "B").addComponent(b)
        let light = LightComponent(type: .point, intensity: 5)
        let modulation = try LightIntensityAnimationComponent(light: light, source: .init(amount: 0.2, speed: 12, phase: 7))
        for _ in 0..<600 {
            scene.update(1 / 60)
            modulation.update(deltaTime: 1 / 60)
            XCTAssertGreaterThanOrEqual(light.intensity, 4)
            XCTAssertLessThanOrEqual(light.intensity, 6)
        }
        let aa = try XCTUnwrap(a.captureParticleBatch()), bb = try XCTUnwrap(b.captureParticleBatch())
        XCTAssertEqual(aa.instances.map(\.worldPosition), bb.instances.map(\.worldPosition))
        XCTAssertEqual(aa.instances.map(\.alpha), bb.instances.map(\.alpha))
        XCTAssertEqual(modulation.baseIntensity, 5)
    }

    func testNativeAndAuthoringValidationRejectInvalidStorageAndUnboundedNumbers() throws {
        var invalid = AssetParticleSettings()
        invalid.rate = .infinity
        XCTAssertThrowsError(try invalid.validate())
        invalid = AssetParticleSettings(); invalid.direction = [0, 0, 0]
        XCTAssertThrowsError(try invalid.validate())
        let atlas = AssetSpriteSheet(width: Int.max, height: 2, pixels: Data())
        XCTAssertThrowsError(try atlas.validate())
        let malformed = ParticleEmitter().spriteSheet(AssetSpriteSheet(width: 2, height: 2, pixels: Data([1])))
        XCTAssertThrowsError(try AssetRecipe(malformed).encoded())
        var native = SceneParticleEmitterAsset()
        native.capacity = Int.max
        XCTAssertThrowsError(try native.validate())
        native = SceneParticleEmitterAsset(); native.color = [1]
        XCTAssertThrowsError(try native.validate())
        XCTAssertThrowsError(try SceneLightAnimationAsset(amount: 2).validate())
    }
}

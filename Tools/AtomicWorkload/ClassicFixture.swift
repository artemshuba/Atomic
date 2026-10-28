import AtomicBase
import CryptoKit
import Foundation

enum ClassicScenario: String, CaseIterable, Sendable {
    case parked
    case movingCamera = "moving-camera"
}

/// Host-owned animation and baked/dynamic composition use ordinary engine APIs and native inputs.
@MainActor
final class ClassicFixture: WorkloadFixture {
    let scenario: ClassicScenario
    let assets: ClassicAssets
    let scene: Scene
    let camera: Node
    let nodes: [Node]
    private(set) var effects: [Node] = []
    private(set) var animations: [AnimatedTextureAsset] = []
    private(set) var lights: [Node] = []
    let emitter: ParticleEmitterComponent
    private var originalMeshes: [Mesh] = []
    private var lastActive = false
    private(set) var lastTick = 0

    init(scenario: ClassicScenario, assets: ClassicAssets) throws {
        self.scenario = scenario
        self.assets = assets
        scene = Scene()
        scene.addSceneAsset(assets.sceneAsset, deduplicateInlineMaterials: true)
        guard let camera = scene.activeCamera else { throw CocoaError(.coderInvalidValue) }
        self.camera = camera
        camera.getComponent(CameraComponent.self)?.aspect = 2560.0 / 1440.0
        nodes = scene.root.children.filter { $0.getComponent(MeshComponent.self) != nil }
        guard nodes.count == 2000 else { throw CocoaError(.coderInvalidValue) }
        for node in nodes {
            guard let component = node.getComponent(MeshComponent.self),
                  let material = component.material as? TextureMaterial else { throw CocoaError(.coderInvalidValue) }
            material.surface.dynamicLightOverlay = DynamicLightOverlay()
            component.castsShadows = false
        }
        for index in [974, 975, 976, 977, 1024, 1025, 1026, 1027] {
            let node = nodes[index]
            guard let component = node.getComponent(MeshComponent.self),
                  let source = component.material as? TextureMaterial else { throw CocoaError(.coderInvalidValue) }
            let material = TextureMaterial(color: source.color, diffuse: source.diffuseTexture,
                lightmapTexture: source.lightmapTexture, lightingEnabled: false, roughness: source.roughness)
            material.surface.dynamicLightOverlay = DynamicLightOverlay()
            component.material = material
            effects.append(node)
        }
        for (index, node) in effects.prefix(4).enumerated() {
            let animation = AnimatedTextureAsset(frames: [assets.base(index), assets.base((index + 8) % 16)])!
            animations.append(animation)
            (node.getComponent(MeshComponent.self)?.material as? TextureMaterial)?.diffuseTexture = .animated(animation)
        }
        for node in effects[4...5] {
            guard let component = node.getComponent(MeshComponent.self),
                  let material = component.material as? TextureMaterial else { throw CocoaError(.coderInvalidValue) }
            originalMeshes.append(component.mesh)
            material.color = Vector3(0.1, 0.4, 0.7)
            material.transmission = 0.35
            material.roughness = 0.1
        }
        for node in effects[6...7] {
            let material = node.getComponent(MeshComponent.self)?.material as? TextureMaterial
            material?.transmission = 0.8
            material?.thickness = 0.02
            material?.ior = 1.45
            node.position.y = 0.4
        }
        let weighted = effects[0].getComponent(MeshComponent.self)?.material as? TextureMaterial
        weighted?.lightmapLayerTextures = [assets.lightmap(1), assets.lightmap(2), assets.lightmap(3)]
        weighted?.lightLayerWeights = [1, 0, 0, 0]
        for index in 0..<32 {
            lights.append(scene.addLight(type: .point, color: Vector3(1, 0.8, 0.5), intensity: 0,
                range: 16, position: Vector3(Float(index % 8) * 10 - 35, 3, Float(index / 8) * 16 - 24)))
        }
        emitter = ParticleEmitterComponent(isEmitting: false, maxParticles: 128, seed: 0xA7023,
            lifetime: 2, emissionSpread: .pi, initialSpeed: 3, startSize: 0.6, endSize: 0.3,
            startColor: Vector3(1, 0.5, 0.1), endColor: Vector3(1, 0.2, 0.05), blendMode: .additive)
        let particleNode = Node(name: "Transient particles")
        particleNode.position = Vector3(2, 2, 0)
        particleNode.addComponent(emitter)
        scene.root.addChild(particleNode)
    }

    static func isActive(at tick: Int) -> Bool { (tick % 60) >= 30 }
    var visualSteps: [WorkloadVisualStep] {
        [.init(name: "baseline", frame: 0), .init(name: "changed", frame: 31), .init(name: "restored", frame: 0)]
    }
    var continuityPair: (String, String) { ("baseline", "restored") }
    var captureSummary: [String: Any] { ["scenario": scenario.rawValue, "lastLogicalTick": lastTick] }

    func advance(tick: Int, measuredFrame: Int, measuredFrames: Int, renderer: MetalRenderer) {
        let active = Self.isActive(at: tick)
        for animation in animations { animation.frameIndex = active ? 1 : 0 }
        for light in lights { light.getComponent(LightComponent.self)?.intensity = active ? 2 : 0 }
        (effects[0].getComponent(MeshComponent.self)?.material as? TextureMaterial)?.lightLayerWeights =
            active ? [1, 0.25, 0.5, 0.125] : [1, 0, 0, 0]
        if active {
            let angle = Float(tick % 60) * 0.1
            for (index, node) in effects[4...5].enumerated() {
                var mesh = originalMeshes[index]
                mesh.mutateVertices { vertices in
                    for i in vertices.indices {
                        let p = vertices[i].position
                        let x = p.x * 3 + angle + Float(index), z = p.z * 2 + angle
                        vertices[i].position.y = 0.08 * (sin(x) + sin(z))
                        vertices[i].normal = Vector3(-0.24 * cos(x), 1, -0.16 * cos(z)).normalized()
                    }
                }
                node.getComponent(MeshComponent.self)?.mesh = mesh
            }
        } else if lastActive {
            for (index, node) in effects[4...5].enumerated() { node.getComponent(MeshComponent.self)?.mesh = originalMeshes[index] }
        }
        // Reconstruct one deterministic short burst from host phase; this is not an engine clock.
        emitter.reset()
        if active { emitter.emitBurst(128); emitter.update(deltaTime: Float(tick % 60) / 60) }
        if scenario == .movingCamera {
            let angle = sin(Float(tick % 120) * (2 * .pi / 120)) * 0.15
            camera.position = Vector3(sin(angle) * 140, 90, cos(angle) * 140)
            camera.lookAt(target: .zero)
        }
        lastActive = active
        lastTick = tick
    }

    func prepareVisual(_ step: WorkloadVisualStep, renderer: MetalRenderer) {
        advance(tick: step.frame, measuredFrame: step.frame, measuredFrames: 10_000, renderer: renderer)
    }
    func editForLifecycle(cycle: Int, renderer: MetalRenderer) {
        advance(tick: 31, measuredFrame: 31, measuredFrames: 10_000, renderer: renderer)
    }

    func contentDescriptor() throws -> [String: Any] {
        let collector = SceneRenderCollector(maxLights: 512)
        guard let camera = camera.getComponent(CameraComponent.self) else { throw CocoaError(.coderInvalidValue) }
        let submission = collector.collect(scene: scene, camera: camera)
        var materials: Set<ObjectIdentifier> = []
        for node in nodes {
            if let material = node.getComponent(MeshComponent.self)?.material as? TextureMaterial { materials.insert(ObjectIdentifier(material)) }
        }
        let data = try JSONSerialization.data(withJSONObject: assets.fileHashes, options: [.sortedKeys])
        return ["scenario": scenario.rawValue, "sceneItems": submission.sceneItems.count,
            "visibleItems": submission.renderItems.count, "sceneTriangles": submission.sceneTriangleCount,
            "baseTextureFiles": 16, "lightmapFiles": 16, "baseTextureSize": assets.baseSize,
            "lightmapSize": assets.lightmapSize, "runtimeMaterialInstances": materials.count,
            "animatedSurfaces": animations.count, "liquidSurfaces": originalMeshes.count, "transparentSurfaces": 2,
            "weightedLayers": 4, "transientLights": submission.lights.count, "burstParticles": 128,
            "fileSHA256": assets.fileHashes,
            "contentSHA256": SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()]
    }
}

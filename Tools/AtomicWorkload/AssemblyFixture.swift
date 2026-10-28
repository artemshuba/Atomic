import AtomicBase
import CryptoKit
import Foundation

enum AssemblyScenario: String, CaseIterable, Sendable {
    case unique = "unique"
    case uniqueShadows = "unique-shadows"
    case instanced = "instanced"
    case instancedShadows = "instanced-shadows"

    var usesPrototypes: Bool { self == .instanced || self == .instancedShadows }
    var shadows: Bool { self == .uniqueShadows || self == .instancedShadows }
}

/// Cube topology is the registered minimum. Each unique chunk has distinct geometry; the shared
/// alternative moves the same dimensions into node scale, keeping world geometry unchanged.
@MainActor
final class AssemblyFixture: WorkloadFixture {
    let scenario: AssemblyScenario
    let scene: Scene
    let camera: Node
    private(set) var nodes: [Node] = []
    private var dimensions: [Vector3] = []
    private var materials: [BasicMaterial] = []
    private(set) var visibleCount = 10_000
    private(set) var changedVisibilityCount = 0
    private(set) var lastTick = 0

    init(scenario: AssemblyScenario) {
        self.scenario = scenario
        scene = Scene(environment: .init(background: .color(Vector3(0.02, 0.03, 0.05)),
                                        ambientLight: .color(Vector3(0.08, 0.08, 0.08))))
        camera = scene.addCamera(position: Vector3(0, 180, 260), lookAt: .zero, fov: 75, far: 1000)
        camera.getComponent(CameraComponent.self)?.aspect = 2560.0 / 1440.0
        scene.addLight(type: .directional, intensity: 1, castsShadows: scenario.shadows,
                       rotation: Vector3(-0.9, 0.6, 0))
        for index in 0..<16 {
            materials.append(BasicMaterial(color: Vector3(0.3 + Float(index % 4) * 0.15,
                0.3 + Float((index / 4) % 4) * 0.15, 0.65), roughness: 0.6))
        }
        let prototype = Primitives.cube(size: 1)
        nodes.reserveCapacity(10_000)
        dimensions.reserveCapacity(10_000)
        for index in 0..<10_000 {
            // Binary fractions make equivalent baked/scaled corner coordinates exactly representable.
            let size = Vector3(0.5 + Float(index % 8) / 16, 0.5 + Float(index) / 16384,
                               0.5 + Float((index / 8) % 8) / 16)
            dimensions.append(size)
            let mesh: Mesh
            if scenario.usesPrototypes {
                mesh = prototype
            } else {
                var vertices = prototype.vertices
                for i in vertices.indices {
                    let p = vertices[i].position
                    vertices[i].position = Vector3(p.x * size.x, p.y * size.y, p.z * size.z)
                }
                mesh = Mesh(vertices: vertices, indices: prototype.indices)
            }
            nodes.append(scene.addMesh(name: "Chunk-\(index)", mesh: mesh,
                material: materials[index % 16],
                position: Vector3((Float(index % 100) - 49.5) * 2, size.y * 0.5,
                                  (Float(index / 100) - 49.5) * 2),
                scale: scenario.usesPrototypes ? size : Vector3(1, 1, 1), castsShadows: true))
        }
    }

    static func visibleCount(at tick: Int) -> Int { abs(100 - tick % 200) * 100 }
    var visualSteps: [WorkloadVisualStep] {
        [.init(name: "baseline", frame: 0), .init(name: "changed", frame: 50), .init(name: "restored", frame: 200)]
    }
    var continuityPair: (String, String) { ("baseline", "restored") }
    var captureSummary: [String: Any] {
        ["scenario": scenario.rawValue, "lastLogicalTick": lastTick, "lastVisibleChunks": visibleCount]
    }

    func advance(tick: Int, measuredFrame: Int, measuredFrames: Int, renderer: MetalRenderer) {
        let next = Self.visibleCount(at: tick)
        changedVisibilityCount = abs(visibleCount - next)
        if next != visibleCount {
            for index in min(next, visibleCount)..<max(next, visibleCount) { nodes[index].isVisible = index < next }
        }
        visibleCount = next
        lastTick = tick
        let phase = tick % 200
        let angle = Float(phase) * (2 * .pi / 200)
        camera.position = Vector3(sin(angle) * 260, 180, cos(angle) * 260)
        camera.lookAt(target: .zero)
    }

    func prepareVisual(_ step: WorkloadVisualStep, renderer: MetalRenderer) {
        advance(tick: step.frame, measuredFrame: step.frame, measuredFrames: 10_000, renderer: renderer)
    }
    func editForLifecycle(cycle: Int, renderer: MetalRenderer) {
        advance(tick: 31, measuredFrame: 31, measuredFrames: 10_000, renderer: renderer)
        nodes[0].position.y += 0.125
    }

    func contentDescriptor() throws -> [String: Any] {
        let collector = SceneRenderCollector()
        guard let camera = camera.getComponent(CameraComponent.self) else { throw CocoaError(.coderInvalidValue) }
        let submission = collector.collect(scene: scene, camera: camera)
        let layout = zip(nodes, dimensions).map { node, size in
            [node.position.x, node.position.y, node.position.z, size.x, size.y, size.z]
        }
        let colors = materials.map { [$0.color.x, $0.color.y, $0.color.z, $0.roughness] }
        let data = try JSONSerialization.data(withJSONObject: ["layout": layout, "colors": colors,
            "materialBindings": nodes.indices.map { $0 % 16 }, "topology": Primitives.cube(size: 1).indices],
            options: [.sortedKeys])
        return ["scenario": scenario.rawValue, "sceneItems": submission.sceneItems.count,
            "visibleItems": submission.renderItems.count, "sceneTriangles": submission.sceneTriangleCount,
            "uniqueMeshIDs": submission.activeMeshIDs.count, "materials": materials.count,
            "submittedLights": submission.lights.count,
            "submittedShadowRequests": submission.lights.filter(\.castsShadows).count,
            "chunksPerTick": 100, "cycleTicks": 200,
            "contentSHA256": SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()]
    }
}

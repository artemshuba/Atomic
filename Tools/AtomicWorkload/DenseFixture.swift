import AtomicBase
import CryptoKit
import Foundation

enum DenseScenario: String, CaseIterable, Sendable {
    case parked
    case cameraPan = "camera-pan"
    case moverOne = "mover-1"
    case moversThousand = "movers-1000"
    case moversAll = "movers-10000"
    case visibility
    case deformOne = "deform-one"
    case deformAll = "deform-all"
    case lights = "lights-512"

    var moverCount: Int {
        switch self {
        case .moverOne: 1
        case .moversThousand: 1000
        case .moversAll: 10_000
        default: 0
        }
    }
    var deformingMeshCount: Int { self == .deformAll ? 100 : self == .deformOne ? 1 : 0 }
}

/// Seed/layout match the registered StressSceneFactory grid10k/lights512 envelopes. This full-size
/// executable fixture never silently reduces content for a capture; CI tests have no timing gate.
@MainActor
final class DenseFixture: WorkloadFixture {
    let scenario: DenseScenario
    let scene: Scene
    let camera: Node
    private(set) var nodes: [Node] = []
    private(set) var basePositions: [Vector3] = []
    private(set) var baseMeshes: [Mesh] = []
    private var placementsByMesh: [[MeshComponent]] = []
    private var materials: [BasicMaterial] = []
    private(set) var lastTick = 0
    private var updates = 0

    init(scenario: DenseScenario, renderer: MetalRenderer) throws {
        self.scenario = scenario
        let lights = scenario == .lights
        if lights && renderer.shadowSettings.maxPointShadowLights != 16 { throw CocoaError(.coderInvalidValue) }
        scene = Scene(environment: SceneEnvironment(
            background: .color(lights ? Vector3(0.01, 0.01, 0.02) : Vector3(0.02, 0.03, 0.05)),
            ambientLight: .color(lights ? Vector3(0.01, 0.01, 0.01) : Vector3(0.05, 0.05, 0.06))))
        camera = scene.addCamera(position: lights ? Vector3(0, 110, 160) : Vector3(0, 160, 240),
            lookAt: .zero, fov: 75, far: lights ? 500 : 4000)
        camera.getComponent(CameraComponent.self)?.aspect = 2560.0 / 1440.0
        if lights { makeLights() } else { makeGrid() }
        advance(tick: 0, measuredFrame: 0, measuredFrames: 10_000, renderer: renderer)
    }

    private func makeGrid() {
        var rng = FixtureRandom(seed: 0xA70_10_10)
        scene.addLight(type: .directional, intensity: 1, rotation: Vector3(-0.9, 0.6, 0))
        for index in 0..<100 {
            let mesh: Mesh
            switch index % 3 {
            case 0: mesh = Primitives.cube(size: 1)
            case 1: mesh = Primitives.sphere(radius: 0.5, latitudeSegments: 6, longitudeSegments: 8)
            default: mesh = Primitives.sphere(radius: 0.5, latitudeSegments: 4, longitudeSegments: 6)
            }
            baseMeshes.append(mesh)
        }
        placementsByMesh = Array(repeating: [], count: 100)
        for index in 0..<16 {
            let material = BasicMaterial(color: Vector3(rng.float(0.2...0.9), rng.float(0.2...0.9), rng.float(0.2...0.9)))
            material.roughness = rng.float(0.1...0.9)
            material.metallic = index % 4 == 0 ? 0.9 : 0
            materials.append(material)
        }
        nodes.reserveCapacity(10_000)
        basePositions.reserveCapacity(10_000)
        for index in 0..<10_000 {
            let position = Vector3((Float(index % 100) - 50) * 2, rng.float(-0.3...0.3), (Float(index / 100) - 50) * 2)
            let node = scene.addMesh(name: "grid\(index)", mesh: baseMeshes[index % 100],
                material: materials[(index / 100) % 16], position: position, castsShadows: false)
            nodes.append(node)
            basePositions.append(position)
            if let component = node.getComponent(MeshComponent.self) { placementsByMesh[index % 100].append(component) }
        }
    }

    private func makeLights() {
        var rng = FixtureRandom(seed: 0x1163_512)
        let floor = BasicMaterial(color: Vector3(0.5, 0.5, 0.55))
        floor.roughness = 0.6
        materials.append(floor)
        let floorMesh = Primitives.cube(size: 1)
        baseMeshes.append(floorMesh)
        nodes.append(scene.addMesh(name: "floor", mesh: floorMesh, material: floor,
            position: Vector3(0, -1, 0), scale: Vector3(120, 0.2, 120), castsShadows: true))
        for index in 0..<200 {
            let material = BasicMaterial(color: Vector3(0.6, 0.6, 0.6))
            material.roughness = 0.5
            materials.append(material)
            let mesh = Primitives.cube(size: 1.5)
            baseMeshes.append(mesh)
            nodes.append(scene.addMesh(name: "receiver\(index)", mesh: mesh, material: material,
                position: Vector3(rng.float(-55...55), rng.float(0...4), rng.float(-55...55)), castsShadows: true))
        }
        for index in 0..<512 {
            scene.addLight(type: index >= 16 && index % 3 == 0 ? .spot : .point,
                color: Vector3(rng.float(0.4...1), rng.float(0.4...1), rng.float(0.4...1)),
                intensity: rng.float(0.5...1.5), range: rng.float(8...18), castsShadows: index < 16,
                position: Vector3(rng.float(-55...55), rng.float(2...10), rng.float(-55...55)),
                rotation: Vector3(-1.2, rng.float(0...6.28), 0))
        }
        basePositions = nodes.map(\.position)
    }

    func advance(tick: Int, measuredFrame: Int, measuredFrames: Int, renderer: MetalRenderer) {
        lastTick = tick
        updates += 1
        let wave = sin(Float(tick) * 0.031)
        let movers = scenario.moverCount
        if movers > 0 {
            for mover in 0..<movers {
                let index = mover * 10_000 / movers
                var position = basePositions[index]
                position.y += 0.25 * wave * cos(Float(index) * 0.37)
                nodes[index].position = position
            }
        }
        if scenario == .cameraPan {
            let x = sin(Float(tick) * 0.02) * 12
            camera.position = Vector3(x, 160, 240)
            camera.lookAt(target: Vector3(x * 0.25, 0, 0))
        }
        if scenario == .visibility {
            for index in 0..<1000 { nodes[(index * 37) % 10_000].isVisible = tick.isMultiple(of: 2) }
        }
        for index in 0..<scenario.deformingMeshCount {
            var mesh = baseMeshes[index]
            mesh.mutateVertices { vertices in
                for vertex in vertices.indices { vertices[vertex].position.y *= 1 + wave * 0.1 }
            }
            for placement in placementsByMesh[index] { placement.mesh = mesh }
        }
    }

    var visualSteps: [WorkloadVisualStep] {
        [WorkloadVisualStep(name: "baseline", frame: 0), WorkloadVisualStep(name: "changed", frame: 31),
         WorkloadVisualStep(name: "restored", frame: 0)]
    }
    var continuityPair: (String, String) { ("baseline", "restored") }
    var captureSummary: [String: Any] { ["scenario": scenario.rawValue, "lastLogicalTick": lastTick, "fixtureUpdates": updates] }
    func prepareVisual(_ step: WorkloadVisualStep, renderer: MetalRenderer) {
        advance(tick: step.frame, measuredFrame: step.frame, measuredFrames: 10_000, renderer: renderer)
    }
    func editForLifecycle(cycle: Int, renderer: MetalRenderer) {
        advance(tick: 31, measuredFrame: 31, measuredFrames: 10_000, renderer: renderer)
        nodes[0].scale = nodes[0].scale * 1.001
    }

    func contentDescriptor() throws -> [String: Any] {
        guard let camera = camera.getComponent(CameraComponent.self) else { throw CocoaError(.coderValueNotFound) }
        let collector = SceneRenderCollector()
        collector.maxLights = 512
        let submission = collector.collect(scene: scene, camera: camera)
        // Encode semantic scalars, never raw struct padding or random process-local UUIDs.
        let geometry: [[String: Any]] = baseMeshes.map { mesh in
            ["indices": mesh.indices, "vertices": mesh.vertices.map { v in
                [v.position.x, v.position.y, v.position.z, v.color.x, v.color.y, v.color.z,
                 v.normal.x, v.normal.y, v.normal.z, v.uv.x, v.uv.y, v.uv1.x, v.uv1.y] }]
        }
        let meshIDs = Dictionary(uniqueKeysWithValues: baseMeshes.enumerated().map { ($0.element.id, $0.offset) })
        let materialIDs = Dictionary(uniqueKeysWithValues: materials.enumerated().map { (ObjectIdentifier($0.element), $0.offset) })
        let bindings: [[Int]] = try nodes.map { node in
            guard let mesh = node.getComponent(MeshComponent.self), let material = mesh.material as? BasicMaterial,
                  let meshIndex = meshIDs[mesh.mesh.id], let materialIndex = materialIDs[ObjectIdentifier(material)] else {
                throw CocoaError(.coderInvalidValue)
            }
            return [meshIndex, materialIndex]
        }
        let lights: [[String: Any]] = submission.lights.map { light in
            let type: String
            switch light.type {
            case .point: type = "point"
            case .spot: type = "spot"
            case .directional: type = "directional"
            case .ambient: type = "ambient"
            case .area: type = "area"
            }
            return ["type": type, "position": [light.position.x, light.position.y, light.position.z],
             "direction": [light.direction.x, light.direction.y, light.direction.z],
             "color": [light.color.x, light.color.y, light.color.z], "intensity": light.intensity,
             "range": light.range, "castsShadows": light.castsShadows,
             "innerCone": light.innerConeAngle, "outerCone": light.outerConeAngle]
        }
        let placements = nodes.map { n in [n.position.x, n.position.y, n.position.z, n.scale.x, n.scale.y, n.scale.z] }
        let colors = materials.map { m in [m.color.x, m.color.y, m.color.z, m.roughness, m.metallic] }
        let data = try JSONSerialization.data(withJSONObject: ["geometry": geometry, "placements": placements,
            "materials": colors, "bindings": bindings, "lights": lights, "scenario": scenario.rawValue], options: [.sortedKeys])
        let hash = SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
        return ["scenario": scenario.rawValue, "sceneItems": submission.sceneItems.count,
            "visibleItems": submission.renderItems.count, "sceneTriangles": submission.sceneTriangleCount,
            "uniqueMeshIDs": submission.activeMeshIDs.count, "materials": materials.count,
            "compatiblePairs": Set(bindings.map { $0[1] * baseMeshes.count + $0[0] }).count,
            "submittedLights": submission.lights.count, "submittedShadowRequests": submission.lights.filter(\.castsShadows).count,
            "contentSHA256": hash, "seed": scenario == .lights ? "0x1163512" : "0xa701010"]
    }
}

private struct FixtureRandom {
    var state: UInt64
    init(seed: UInt64) { state = seed }
    mutating func float(_ range: ClosedRange<Float>) -> Float {
        state &+= 0x9E37_79B9_7F4A_7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
        z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
        let unit = Float((z ^ (z >> 31)) >> 11) * (1 / Float(1 << 53))
        return range.lowerBound + unit * (range.upperBound - range.lowerBound)
    }
}

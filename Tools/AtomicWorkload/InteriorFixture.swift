import AtomicBase
import CryptoKit
import Foundation

/// An open-front, open-ceiling cutaway of the registered room, with real file-backed materials.
/// Room content and animation stay in the workload executable, outside the reusable engine.
@MainActor
final class InteriorFixture: WorkloadFixture {
    let scene: Scene
    let camera: Node
    let assets: InteriorAssets
    let nodes: [Node]
    private let editedNode: Node
    private let originalSource: ProceduralMeshSource?
    private let originalMesh: Mesh
    private let originalPosition: Vector3
    private var lastPhase = -1
    private(set) var regenerationCount = 0

    init(assets: InteriorAssets) throws {
        self.assets = assets
        scene = Scene()
        scene.addSceneAsset(assets.sceneAsset, deduplicateInlineMaterials: true)
        guard let camera = scene.activeCamera,
              let edited = scene.root.children.first(where: { $0.name == "Vase-0" }),
              let mesh = edited.getComponent(MeshComponent.self)?.mesh else { throw CocoaError(.coderInvalidValue) }
        self.camera = camera
        camera.getComponent(CameraComponent.self)?.aspect = 2560.0 / 1440.0
        nodes = scene.root.children.filter { $0.getComponent(MeshComponent.self) != nil }
        editedNode = edited
        originalMesh = mesh
        originalSource = edited.proceduralMeshSource
        originalPosition = edited.position
    }

    var visualSteps: [WorkloadVisualStep] {
        [.init(name: "baseline", frame: 0), .init(name: "edited", frame: 31), .init(name: "restored", frame: 0)]
    }
    var continuityPair: (String, String) { ("baseline", "restored") }
    var captureSummary: [String: Any] { ["regenerationCount": regenerationCount, "lastEditPhase": lastPhase] }

    func advance(tick: Int, measuredFrame: Int, measuredFrames: Int, renderer: MetalRenderer) {
        // One sparse authored geometry edit per 30 logical frames, with a stable unchanged interval.
        let phase = (tick / 30) % 2
        guard phase != lastPhase else { return }
        lastPhase = phase
        if phase == 0 {
            editedNode.getComponent(MeshComponent.self)?.mesh = originalMesh
            editedNode.position = originalPosition
            editedNode.setProceduralMeshSource(originalSource)
        } else {
            var mesh = originalMesh
            mesh.mutateVertices { vertices in
                for index in vertices.indices { vertices[index].position.x *= 1.5 }
            }
            editedNode.setProceduralMeshSource(nil)
            editedNode.getComponent(MeshComponent.self)?.mesh = mesh
            editedNode.position = originalPosition + Vector3(0.3, 0, 0)
            regenerationCount += 1
        }
    }

    func prepareVisual(_ step: WorkloadVisualStep, renderer: MetalRenderer) {
        advance(tick: step.frame, measuredFrame: step.frame, measuredFrames: 10_000, renderer: renderer)
    }

    func editForLifecycle(cycle: Int, renderer: MetalRenderer) {
        advance(tick: 31, measuredFrame: 31, measuredFrames: 10_000, renderer: renderer)
        // Exercise an in-place material edit without replacing the material or texture bank.
        if let material = editedNode.getComponent(MeshComponent.self)?.material as? TextureMaterial {
            material.clearcoat = 0.35
            material.roughness = 0.25
        }
    }

    func contentDescriptor() throws -> [String: Any] {
        guard let camera = camera.getComponent(CameraComponent.self) else { throw CocoaError(.coderInvalidValue) }
        let collector = SceneRenderCollector()
        let submission = collector.collect(scene: scene, camera: camera)
        let materials = nodes.compactMap { $0.getComponent(MeshComponent.self)?.material as? TextureMaterial }
        let uniqueMaterials = Dictionary(materials.map { (ObjectIdentifier($0), $0) }, uniquingKeysWith: { first, _ in first })
        let fileHashData = try JSONSerialization.data(withJSONObject: assets.fileHashes, options: [.sortedKeys])
        let mirrored = materials.filter { $0.uvTransform.scale.x < 0 }.count
        let textureLists = uniqueMaterials.values.map { material in
            [material.diffuseTexture, material.specularTexture, material.normalTexture,
             material.roughnessTexture, material.metallicTexture, material.ambientOcclusionTexture,
             material.occlusionRoughnessMetallicTexture, material.emissionTexture,
             material.lightmapTexture, material.displacementTexture].compactMap { $0?.fileURL }
        }
        return ["profile": "textured-room", "roomMeters": [10, 10, 3], "wallThicknessMeters": 0.02,
            "cutaway": "front and ceiling open", "sceneItems": submission.sceneItems.count,
            "visibleItems": submission.renderItems.count, "sceneTriangles": submission.sceneTriangleCount,
            "visibleTriangles": submission.renderItems.reduce(0) { $0 + $1.mesh.indices.count / 3 },
            "materials": Set(nodes.compactMap(\.materialAssetReference)).count,
            "runtimeMaterialInstances": uniqueMaterials.count,
            "textureFiles": Set(textureLists.flatMap { $0 }).count, "textureWidth": assets.textureSize,
            "textureHeight": assets.textureSize, "nativeTextureSlotsPerMaterial": textureLists.map(\.count).min() ?? 0,
            "mirroredUVPlacements": mirrored, "glassPlacements": materials.filter { $0.transmission > 0 }.count,
            "submittedLights": submission.lights.count, "contentSHA256": SHA256.hash(data: fileHashData)
                .map { String(format: "%02x", $0) }.joined(), "fileSHA256": assets.fileHashes]
    }
}

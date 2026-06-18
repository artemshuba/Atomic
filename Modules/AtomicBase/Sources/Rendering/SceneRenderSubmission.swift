import Foundation
import simd

public enum RenderItemSortMode: Sendable, Equatable {
    case sceneTraversal
    case byRenderState
}

public struct RenderItem {
    public var node: Node
    public var mesh: Mesh
    public var material: (any Material)?
    public var worldMatrix: Matrix4x4
    public var normalMatrix: simd_float3x3
    public var worldBounds: AxisAlignedBoundingBox?
    public var traversalIndex: Int
    public var renderLayer: MeshRenderLayer

    public init(
        node: Node,
        mesh: Mesh,
        material: (any Material)?,
        worldMatrix: Matrix4x4,
        normalMatrix: simd_float3x3,
        worldBounds: AxisAlignedBoundingBox?,
        traversalIndex: Int = 0,
        renderLayer: MeshRenderLayer = .main
    ) {
        self.node = node
        self.mesh = mesh
        self.material = material
        self.worldMatrix = worldMatrix
        self.normalMatrix = normalMatrix
        self.worldBounds = worldBounds
        self.traversalIndex = traversalIndex
        self.renderLayer = renderLayer
    }
}

public struct RenderLight: Sendable, Equatable {
    public var type: LightType
    public var position: Vector3
    public var direction: Vector3
    public var color: Vector3
    public var intensity: Float
    public var range: Float
    public var sourceRadius: Float
    public var castsShadows: Bool
    /// Spot cone half-angles in radians (only meaningful for `.spot`).
    public var innerConeAngle: Float
    public var outerConeAngle: Float

    public init(
        type: LightType,
        position: Vector3,
        direction: Vector3,
        color: Vector3,
        intensity: Float,
        range: Float,
        sourceRadius: Float = LightComponent.defaultSourceRadius,
        castsShadows: Bool = false,
        innerConeAngle: Float = LightComponent.defaultInnerConeAngle,
        outerConeAngle: Float = LightComponent.defaultOuterConeAngle
    ) {
        self.type = type
        self.position = position
        self.direction = direction
        self.color = color
        self.intensity = intensity
        self.range = range
        self.sourceRadius = max(0, sourceRadius)
        self.castsShadows = castsShadows
        self.innerConeAngle = innerConeAngle
        self.outerConeAngle = outerConeAngle
    }
}

public struct SceneRenderSubmission {
    /// All renderable mesh items before camera-frustum culling. Realtime raster paths normally use
    /// `renderItems`; ray/path tracing snapshots need this full set because secondary rays can hit
    /// geometry outside the current camera frustum.
    public var sceneItems: [RenderItem]
    public var renderItems: [RenderItem]
    public var shadowItems: [RenderItem]
    public var lights: [RenderLight]
    public var environment: SceneEnvironment
    public var ambientLight: Vector3
    public var activeMeshIDs: Set<UUID>
    public var activeTextureReferences: Set<TextureReference>
    public var visitedNodeCount: Int
    public var culledMeshCount: Int
    public var sceneVertexCount: Int
    public var sceneTriangleCount: Int

    public init(
        sceneItems: [RenderItem] = [],
        renderItems: [RenderItem] = [],
        shadowItems: [RenderItem] = [],
        lights: [RenderLight] = [],
        environment: SceneEnvironment = SceneEnvironment(),
        ambientLight: Vector3 = Vector3(0.08, 0.08, 0.08),
        activeMeshIDs: Set<UUID> = [],
        activeTextureReferences: Set<TextureReference> = [],
        visitedNodeCount: Int = 0,
        culledMeshCount: Int = 0,
        sceneVertexCount: Int = 0,
        sceneTriangleCount: Int = 0
    ) {
        self.sceneItems = sceneItems
        self.renderItems = renderItems
        self.shadowItems = shadowItems
        self.lights = lights
        self.environment = environment
        self.ambientLight = ambientLight
        self.activeMeshIDs = activeMeshIDs
        self.activeTextureReferences = activeTextureReferences
        self.visitedNodeCount = visitedNodeCount
        self.culledMeshCount = culledMeshCount
        self.sceneVertexCount = sceneVertexCount
        self.sceneTriangleCount = sceneTriangleCount
    }
}

@MainActor
public final class SceneRenderCollector {
    public var maxLights: Int
    public var defaultAmbientLight: Vector3
    public var renderItemSortMode: RenderItemSortMode

    public init(
        maxLights: Int = 8,
        defaultAmbientLight: Vector3 = Vector3(0.08, 0.08, 0.08),
        renderItemSortMode: RenderItemSortMode = .byRenderState
    ) {
        self.maxLights = max(0, maxLights)
        self.defaultAmbientLight = defaultAmbientLight
        self.renderItemSortMode = renderItemSortMode
    }

    public func collect(scene: Scene, camera: CameraComponent) -> SceneRenderSubmission {
        let frustum = Frustum(viewProjectionMatrix: camera.projectionMatrix * camera.viewMatrix)
        var submission = SceneRenderSubmission(
            environment: scene.environment,
            ambientLight: scene.environment.ambientLight ?? defaultAmbientLight
        )
        var stack: [Node] = [scene.root]

        while let node = stack.popLast() {
            submission.visitedNodeCount += 1

            if let meshComponent = node.getComponent(MeshComponent.self) {
                collectMesh(from: meshComponent, node: node, frustum: frustum, submission: &submission)
            }

            if let lightComponent = node.getComponent(LightComponent.self) {
                collectLight(from: lightComponent, node: node, submission: &submission)
            }

            stack.append(contentsOf: node.children)
        }

        sortRenderItems(&submission.renderItems)
        submission.ambientLight = Vector3(
            min(submission.ambientLight.x, 1.0),
            min(submission.ambientLight.y, 1.0),
            min(submission.ambientLight.z, 1.0)
        )
        return submission
    }

    private func collectMesh(
        from meshComponent: MeshComponent,
        node: Node,
        frustum: Frustum,
        submission: inout SceneRenderSubmission
    ) {
        let mesh = meshComponent.mesh
        submission.activeMeshIDs.insert(mesh.id)
        collectTextureReferences(from: meshComponent.material, into: &submission.activeTextureReferences)
        submission.sceneVertexCount += mesh.vertices.count
        submission.sceneTriangleCount += triangleCount(for: mesh)

        let worldBounds = meshComponent.worldBounds
        let renderItem = RenderItem(
            node: node,
            mesh: mesh,
            material: meshComponent.material,
            worldMatrix: node.worldMatrix,
            normalMatrix: node.worldNormalMatrix,
            worldBounds: worldBounds,
            traversalIndex: submission.sceneItems.count,
            renderLayer: meshComponent.renderLayer
        )
        submission.sceneItems.append(renderItem)
        // Only shadow casters go in shadowItems — receivers (ground planes, floor slabs) are
        // excluded so they don't stretch the directional shadow fit / depth range. They still
        // receive shadows via the forward pass.
        if meshComponent.castsShadows {
            submission.shadowItems.append(renderItem)
        }

        if let worldBounds, !frustum.intersects(worldBounds) {
            submission.culledMeshCount += 1
            return
        }

        var visibleRenderItem = renderItem
        visibleRenderItem.traversalIndex = submission.renderItems.count
        submission.renderItems.append(visibleRenderItem)
    }

    private func collectTextureReferences(from material: (any Material)?, into references: inout Set<TextureReference>) {
        guard let material = material as? TextureMaterial else { return }
        if let diffuseTexture = material.diffuseTexture {
            references.insert(diffuseTexture)
        }
        if let specularTexture = material.specularTexture {
            references.insert(specularTexture)
        }
        if let normalTexture = material.normalTexture {
            references.insert(normalTexture)
        }
        if let roughnessTexture = material.roughnessTexture {
            references.insert(roughnessTexture)
        }
        if let metallicTexture = material.metallicTexture {
            references.insert(metallicTexture)
        }
        if let ambientOcclusionTexture = material.ambientOcclusionTexture {
            references.insert(ambientOcclusionTexture)
        }
        if let occlusionRoughnessMetallicTexture = material.occlusionRoughnessMetallicTexture {
            references.insert(occlusionRoughnessMetallicTexture)
        }
        if let displacementTexture = material.displacementTexture {
            references.insert(displacementTexture)
        }
    }

    private func collectLight(from lightComponent: LightComponent, node: Node, submission: inout SceneRenderSubmission) {
        switch lightComponent.type {
        case .ambient:
            submission.ambientLight = submission.ambientLight + lightComponent.color * lightComponent.intensity
        case .point, .directional, .spot:
            guard submission.lights.count < maxLights else { return }
            submission.lights.append(RenderLight(
                type: lightComponent.type,
                position: node.worldPosition,
                direction: node.forward,
                color: lightComponent.color,
                intensity: lightComponent.intensity,
                range: lightComponent.range,
                sourceRadius: lightComponent.sourceRadius,
                castsShadows: lightComponent.castsShadows,
                innerConeAngle: lightComponent.innerConeAngle,
                outerConeAngle: lightComponent.outerConeAngle
            ))
        }
    }

    private func triangleCount(for mesh: Mesh) -> Int {
        if mesh.indices.isEmpty {
            return mesh.vertices.count / 3
        }
        return mesh.indices.count / 3
    }

    private func sortRenderItems(_ renderItems: inout [RenderItem]) {
        switch renderItemSortMode {
        case .sceneTraversal:
            return
        case .byRenderState:
            renderItems.sort(by: renderStateSortPrecedes)
        }
    }

    private func renderStateSortPrecedes(_ lhs: RenderItem, _ rhs: RenderItem) -> Bool {
        if lhs.renderLayer != rhs.renderLayer {
            return lhs.renderLayer.rawValue < rhs.renderLayer.rawValue
        }

        let lhsCullRank = cullRank(for: lhs.material?.cullMode ?? .back)
        let rhsCullRank = cullRank(for: rhs.material?.cullMode ?? .back)
        if lhsCullRank != rhsCullRank {
            return lhsCullRank < rhsCullRank
        }

        let lhsMaterialKey = materialSortKey(for: lhs.material)
        let rhsMaterialKey = materialSortKey(for: rhs.material)
        if lhsMaterialKey.kindRank != rhsMaterialKey.kindRank {
            return lhsMaterialKey.kindRank < rhsMaterialKey.kindRank
        }
        if lhsMaterialKey.identity != rhsMaterialKey.identity {
            return lhsMaterialKey.identity < rhsMaterialKey.identity
        }

        let lhsMeshID = lhs.mesh.id.uuidString
        let rhsMeshID = rhs.mesh.id.uuidString
        if lhsMeshID != rhsMeshID {
            return lhsMeshID < rhsMeshID
        }

        return lhs.traversalIndex < rhs.traversalIndex
    }

    private func cullRank(for mode: MaterialCullMode) -> Int {
        switch mode {
        case .back:
            return 0
        case .front:
            return 1
        case .none:
            return 2
        }
    }

    private func materialSortKey(for material: (any Material)?) -> (kindRank: Int, identity: String) {
        switch material {
        case nil:
            return (0, "")
        case let material as BasicMaterial:
            return (1, String(describing: ObjectIdentifier(material)))
        case let material as TextureMaterial:
            return (2, String(describing: ObjectIdentifier(material)))
        case let material as GridMaterial:
            return (3, String(describing: ObjectIdentifier(material)))
        case .some(let material):
            return (4, String(describing: type(of: material)))
        }
    }
}

import Foundation

/// Helpers that materialize loaded ``SceneAsset`` data (value-type DTOs) into live ``Node``s.
public extension Scene {
    /// Adds a mesh node from a ``MeshAsset`` (+ optional ``MaterialAsset``), converting them to
    /// runtime types.
    @discardableResult
    func addMesh(
        name: String,
        meshAsset: MeshAsset,
        material: MaterialAsset? = nil,
        position: Vector3 = .zero,
        rotation: Vector3 = .zero,
        scale: Vector3 = Vector3(1, 1, 1),
        parent: Node? = nil
    ) -> Node {
        addMesh(
            name: name,
            mesh: meshAsset.makeMesh(),
            material: material?.makeMaterial(),
            position: position,
            rotation: rotation,
            scale: scale,
            parent: parent
        )
    }

    /// Populates the scene from a loaded ``SceneAsset``: sets the environment, adds the cameras
    /// (selecting the active one), lights, top-level meshes, and the node hierarchy under `parent`
    /// (or ``Scene/root``). Returns the created top-level nodes.
    ///
    /// - Parameter componentBuilders: Host builders for the opaque per-node `components` bag. For
    ///   every node payload whose namespace has a registered builder, the builder runs to attach a
    ///   live component; unregistered namespaces are left untouched. The complete bag (registered or
    ///   not) is retained on each node via ``SceneNodeComponentsComponent`` so a serializer can
    ///   round-trip every entry. The default empty registry reproduces legacy behavior exactly.
    /// - Parameter deduplicateInlineMaterials: When `true`, nodes/meshes whose inline material
    ///   descriptors are content-equal share a single live ``Material`` instance (asset-referenced
    ///   materials are left per-node — they dedupe through the ``AssetRegistry`` cache / host store).
    ///   Defaults to `false` so all callers stay behavior-identical. It must stay off for hosts that
    ///   mutate a node's inline material *in place* (e.g. the editor's surface editing), because a
    ///   shared instance would bleed one node's edits onto every content-equal sibling.
    /// Materializes a node value tree under `parent` (or ``Scene/root``) and returns the created
    /// top-level nodes.
    ///
    /// The node half of ``addSceneAsset(_:parent:componentBuilders:deduplicateInlineMaterials:)``,
    /// without its document-level effects: this touches neither ``environment`` nor
    /// ``renderSettings``, so it is the right entry point for adding *content* to a scene that
    /// already has its own look — placing a procedural asset
    /// (``AtomicAssetRecipeLoader``), or committing any partial hierarchy a host has loaded.
    @discardableResult
    func addSceneNodes(
        _ nodes: [SceneNodeAsset],
        parent: Node? = nil,
        componentBuilders: SceneComponentBuilderRegistry = SceneComponentBuilderRegistry()
    ) -> [Node] {
        nodes.map { node in
            addSceneNode(node, parent: parent, componentBuilders: componentBuilders, materialCache: nil)
        }
    }

    @discardableResult
    func addSceneAsset(
        _ asset: SceneAsset,
        parent: Node? = nil,
        componentBuilders: SceneComponentBuilderRegistry = SceneComponentBuilderRegistry(),
        deduplicateInlineMaterials: Bool = false
    ) -> [Node] {
        environment = asset.environment
        renderSettings = asset.renderSettings
        let materialCache = deduplicateInlineMaterials ? InlineMaterialInstanceCache() : nil

        let cameraNodes = asset.cameras.map { camera in
            addCamera(
                name: camera.name,
                position: camera.position,
                lookAt: camera.lookAt,
                rotation: camera.rotation,
                fov: camera.fov,
                fovAxis: camera.fovAxis,
                near: camera.near,
                far: camera.far,
                aperture: camera.aperture,
                focusDistance: camera.focusDistance
            )
        }

        if let activeIndex = asset.cameras.firstIndex(where: { $0.isActive }) {
            activeCamera = cameraNodes[activeIndex]
        } else if activeCamera == nil {
            activeCamera = cameraNodes.first
        }

        for light in asset.lights {
            addLight(
                name: light.name,
                type: light.type,
                color: light.color,
                intensity: light.intensity,
                intensityUnit: light.intensityUnit,
                intensityMultiplier: light.intensityMultiplier,
                range: light.range,
                distanceFalloff: light.distanceFalloff,
                luxAtDistance: light.luxAtDistance,
                sourceRadius: light.sourceRadius,
                castsShadows: light.castsShadows,
                shadowTechnique: light.shadowTechnique,
                angularRadius: light.angularRadius,
                volumetricMultiplier: light.volumetricMultiplier,
                innerConeAngle: light.innerConeAngle,
                outerConeAngle: light.outerConeAngle,
                areaWidth: light.areaWidth,
                areaHeight: light.areaHeight,
                isTwoSided: light.isTwoSided,
                position: light.position,
                rotation: light.rotation,
                parent: parent
            )
        }

        var nodes = asset.meshes.map { entry -> Node in
            let node = addMesh(
                name: entry.name,
                mesh: entry.mesh.makeMesh(),
                material: materializeMeshMaterial(
                    entry.material,
                    reference: entry.materialAssetReference,
                    cache: materialCache
                ),
                position: entry.position,
                rotation: entry.rotation,
                scale: entry.scale,
                parent: parent
            )
            node.setMaterialAssetReference(entry.materialAssetReference)
            node.setProceduralMeshSource(entry.proceduralSource)
            return node
        }

        nodes.append(contentsOf: asset.nodes.map { entry in
            addSceneNode(entry, parent: parent, componentBuilders: componentBuilders, materialCache: materialCache)
        })

        return nodes
    }

    /// Async variant of ``addSceneAsset(_:parent:)`` that materializes live scene objects in
    /// batches. It preserves the same final scene state as the synchronous overload, but yields to
    /// the main runloop after each batch so large commits do not freeze host UI. A batch also yields
    /// after approximately 4 ms of work, checked between objects; one expensive object can exceed it.
    /// The `.immediate` policy disables this time-based yielding.
    ///
    /// - Parameter onSubtreeRootAdded: Called exactly once for every independently attached subtree
    ///   root created by this assembly pass, including top-level cameras and lights that are omitted
    ///   from the legacy return value. Hosts can use these identities to build a complete rollback.
    @discardableResult
    func addSceneAsset(
        _ asset: SceneAsset,
        parent: Node? = nil,
        commitOptions: SceneBuildCommitOptions,
        componentBuilders: SceneComponentBuilderRegistry = SceneComponentBuilderRegistry(),
        deduplicateInlineMaterials: Bool = false,
        onSubtreeRootAdded: ((Node) -> Void)? = nil,
        progress: SceneBuildProgressHandler? = nil
    ) async -> [Node] {
        await addSceneAsset(
            asset, parent: parent, commitOptions: commitOptions, componentBuilders: componentBuilders,
            deduplicateInlineMaterials: deduplicateInlineMaterials,
            onSubtreeRootAdded: onSubtreeRootAdded, progress: progress, continuingWhile: { true }
        )
    }

    /// Used only for unpublished runtime scenes; stopping may leave this private scene partial.
    /// The public in-place assembly API retains its complete-assembly behavior.
    @discardableResult
    internal func addSceneAsset(
        _ asset: SceneAsset,
        parent: Node? = nil,
        commitOptions: SceneBuildCommitOptions,
        componentBuilders: SceneComponentBuilderRegistry = SceneComponentBuilderRegistry(),
        deduplicateInlineMaterials: Bool = false,
        onSubtreeRootAdded: ((Node) -> Void)? = nil,
        progress: SceneBuildProgressHandler? = nil,
        continuingWhile isCurrent: @escaping @MainActor () -> Bool
    ) async -> [Node] {
        environment = asset.environment
        renderSettings = asset.renderSettings
        let materialCache = deduplicateInlineMaterials ? InlineMaterialInstanceCache() : nil
        let commitState = SceneAssetCommitState(
            options: commitOptions,
            totalUnitCount: asset.buildUnitCount,
            progress: progress,
            continuingWhile: isCurrent
        )

        var cameraNodes: [Node] = []
        cameraNodes.reserveCapacity(asset.cameras.count)
        for camera in asset.cameras {
            guard commitState.isActive else { break }
            let node = addCamera(
                name: camera.name,
                position: camera.position,
                lookAt: camera.lookAt,
                rotation: camera.rotation,
                fov: camera.fov,
                fovAxis: camera.fovAxis,
                near: camera.near,
                far: camera.far,
                aperture: camera.aperture,
                focusDistance: camera.focusDistance
            )
            cameraNodes.append(node)
            onSubtreeRootAdded?(node)
            await commitState.didMaterializeUnit(message: "Committing cameras")
        }

        if let activeIndex = asset.cameras.firstIndex(where: { $0.isActive }), activeIndex < cameraNodes.count {
            activeCamera = cameraNodes[activeIndex]
        } else if activeCamera == nil {
            activeCamera = cameraNodes.first
        }

        for light in asset.lights {
            guard commitState.isActive else { break }
            let node = addLight(
                name: light.name,
                type: light.type,
                color: light.color,
                intensity: light.intensity,
                intensityUnit: light.intensityUnit,
                intensityMultiplier: light.intensityMultiplier,
                range: light.range,
                distanceFalloff: light.distanceFalloff,
                luxAtDistance: light.luxAtDistance,
                sourceRadius: light.sourceRadius,
                castsShadows: light.castsShadows,
                shadowTechnique: light.shadowTechnique,
                angularRadius: light.angularRadius,
                volumetricMultiplier: light.volumetricMultiplier,
                innerConeAngle: light.innerConeAngle,
                outerConeAngle: light.outerConeAngle,
                areaWidth: light.areaWidth,
                areaHeight: light.areaHeight,
                isTwoSided: light.isTwoSided,
                position: light.position,
                rotation: light.rotation,
                parent: parent
            )
            onSubtreeRootAdded?(node)
            await commitState.didMaterializeUnit(message: "Committing lights")
        }

        var nodes: [Node] = []
        nodes.reserveCapacity(asset.meshes.count + asset.nodes.count)
        for entry in asset.meshes {
            guard commitState.isActive else { break }
            let node = addMesh(
                name: entry.name,
                mesh: entry.mesh.makeMesh(),
                material: materializeMeshMaterial(
                    entry.material,
                    reference: entry.materialAssetReference,
                    cache: materialCache
                ),
                position: entry.position,
                rotation: entry.rotation,
                scale: entry.scale,
                parent: parent
            )
            node.setMaterialAssetReference(entry.materialAssetReference)
            node.setProceduralMeshSource(entry.proceduralSource)
            nodes.append(node)
            onSubtreeRootAdded?(node)
            await commitState.didMaterializeUnit(message: "Committing meshes")
        }

        for entry in asset.nodes {
            guard commitState.isActive else { break }
            let node = await addSceneNode(
                entry,
                parent: parent,
                componentBuilders: componentBuilders,
                materialCache: materialCache,
                commitState: commitState
            )
            nodes.append(node)
            onSubtreeRootAdded?(node)
        }

        await commitState.finishIfNeeded()
        return nodes
    }

    /// Compatibility wrapper for callers that only need cooperative main-actor yielding. See
    /// ``addSceneAsset(_:parent:commitOptions:componentBuilders:deduplicateInlineMaterials:onSubtreeRootAdded:progress:)``
    /// for the subtree callback's semantics.
    @discardableResult
    func addSceneAssetYielding(
        _ asset: SceneAsset,
        parent: Node? = nil,
        yieldEvery: Int = 64,
        componentBuilders: SceneComponentBuilderRegistry = SceneComponentBuilderRegistry(),
        deduplicateInlineMaterials: Bool = false,
        onSubtreeRootAdded: ((Node) -> Void)? = nil
    ) async -> [Node] {
        await addSceneAsset(
            asset,
            parent: parent,
            commitOptions: SceneBuildCommitOptions(batchSize: yieldEvery),
            componentBuilders: componentBuilders,
            deduplicateInlineMaterials: deduplicateInlineMaterials,
            onSubtreeRootAdded: onSubtreeRootAdded
        )
    }

    @discardableResult
    private func addSceneNode(
        _ asset: SceneNodeAsset,
        parent: Node?,
        componentBuilders: SceneComponentBuilderRegistry,
        materialCache: InlineMaterialInstanceCache?
    ) -> Node {
        let node = addNode(
            name: asset.name,
            position: asset.position,
            rotation: asset.rotation,
            scale: asset.scale,
            parent: parent
        )
        node.isVisible = asset.isVisible
        node.isSelectable = asset.isSelectable

        if let mesh = asset.mesh {
            node.addComponent(MeshComponent(
                mesh: mesh.makeMesh(),
                material: materializeMeshMaterial(
                    asset.material,
                    reference: asset.materialAssetReference,
                    cache: materialCache
                )
            ))
        }
        node.setMaterialAssetReference(asset.materialAssetReference)
        node.setProceduralMeshSource(asset.proceduralSource)
        node.setRepeatSource(asset.repeatSource)
        node.setChoiceSource(asset.choiceSource)
        node.setScatterSource(asset.scatterSource)
        node.setRecipeAssetReference(
            asset.recipeAssetReference,
            parameterOverrides: asset.recipeParameterOverrides,
            seed: asset.recipeSeed
        )
        node.setGeneratedFromRecipe(asset.isGeneratedContent)

        if let camera = asset.camera {
            node.addComponent(CameraComponent(
                fieldOfViewDegrees: camera.fov,
                axis: camera.fovAxis,
                near: camera.near,
                far: camera.far,
                aperture: camera.aperture,
                focusDistance: camera.focusDistance
            ))
            if camera.isActive || activeCamera == nil {
                activeCamera = node
            }
        }

        if let light = asset.light {
            node.addComponent(LightComponent(
                type: light.type,
                color: light.color,
                intensity: light.intensity,
                intensityUnit: light.intensityUnit,
                intensityMultiplier: light.intensityMultiplier,
                range: light.range,
                distanceFalloff: light.distanceFalloff,
                luxAtDistance: light.luxAtDistance,
                sourceRadius: light.sourceRadius,
                castsShadows: light.castsShadows,
                shadowTechnique: light.shadowTechnique,
                angularRadius: light.angularRadius,
                volumetricMultiplier: light.volumetricMultiplier,
                innerConeAngle: light.innerConeAngle,
                outerConeAngle: light.outerConeAngle,
                areaWidth: light.areaWidth,
                areaHeight: light.areaHeight,
                isTwoSided: light.isTwoSided
            ))
        }

        applyAssetEffects(asset, to: node)
        applySceneComponentBag(asset.components, to: node, componentBuilders: componentBuilders)

        for child in asset.children {
            addSceneNode(child, parent: node, componentBuilders: componentBuilders, materialCache: materialCache)
        }

        return node
    }

    @discardableResult
    private func addSceneNode(
        _ asset: SceneNodeAsset,
        parent: Node?,
        componentBuilders: SceneComponentBuilderRegistry,
        materialCache: InlineMaterialInstanceCache?,
        commitState: SceneAssetCommitState
    ) async -> Node {
        let node = addNode(
            name: asset.name,
            position: asset.position,
            rotation: asset.rotation,
            scale: asset.scale,
            parent: parent
        )
        node.isVisible = asset.isVisible
        node.isSelectable = asset.isSelectable

        if let mesh = asset.mesh {
            node.addComponent(MeshComponent(
                mesh: mesh.makeMesh(),
                material: materializeMeshMaterial(
                    asset.material,
                    reference: asset.materialAssetReference,
                    cache: materialCache
                )
            ))
        }
        node.setMaterialAssetReference(asset.materialAssetReference)
        node.setProceduralMeshSource(asset.proceduralSource)
        node.setRepeatSource(asset.repeatSource)
        node.setChoiceSource(asset.choiceSource)
        node.setScatterSource(asset.scatterSource)
        node.setRecipeAssetReference(
            asset.recipeAssetReference,
            parameterOverrides: asset.recipeParameterOverrides,
            seed: asset.recipeSeed
        )
        node.setGeneratedFromRecipe(asset.isGeneratedContent)

        if let camera = asset.camera {
            node.addComponent(CameraComponent(
                fieldOfViewDegrees: camera.fov,
                axis: camera.fovAxis,
                near: camera.near,
                far: camera.far,
                aperture: camera.aperture,
                focusDistance: camera.focusDistance
            ))
            if camera.isActive || activeCamera == nil {
                activeCamera = node
            }
        }

        if let light = asset.light {
            node.addComponent(LightComponent(
                type: light.type,
                color: light.color,
                intensity: light.intensity,
                intensityUnit: light.intensityUnit,
                intensityMultiplier: light.intensityMultiplier,
                range: light.range,
                distanceFalloff: light.distanceFalloff,
                luxAtDistance: light.luxAtDistance,
                sourceRadius: light.sourceRadius,
                castsShadows: light.castsShadows,
                shadowTechnique: light.shadowTechnique,
                angularRadius: light.angularRadius,
                volumetricMultiplier: light.volumetricMultiplier,
                innerConeAngle: light.innerConeAngle,
                outerConeAngle: light.outerConeAngle,
                areaWidth: light.areaWidth,
                areaHeight: light.areaHeight,
                isTwoSided: light.isTwoSided
            ))
        }

        applyAssetEffects(asset, to: node)
        applySceneComponentBag(asset.components, to: node, componentBuilders: componentBuilders)

        await commitState.didMaterializeUnit(message: "Committing hierarchy")

        for child in asset.children {
            guard commitState.isActive else { break }
            await addSceneNode(
                child,
                parent: node,
                componentBuilders: componentBuilders,
                materialCache: materialCache,
                commitState: commitState
            )
        }

        return node
    }

    private func applyAssetEffects(_ asset: SceneNodeAsset, to node: Node) {
        do {
            if let particles = asset.particles { node.addComponent(try particles.makeEmitter()) }
            if let animation = asset.lightAnimation, let light = node.getComponent(LightComponent.self) {
                node.addComponent(try LightIntensityAnimationComponent(light: light, source: animation))
            }
        } catch {
            AtomicLog.logger("SceneAsset").warning("Invalid effect on node \(node.name): \(String(describing: error))")
        }
    }

    /// Resolves the live material for a mesh, sharing a single instance across content-equal inline
    /// materials when a `cache` is supplied. Asset-referenced materials (`reference != nil`) and the
    /// no-cache path always build a fresh instance, preserving legacy per-node behavior.
    private func materializeMeshMaterial(
        _ material: MaterialAsset?,
        reference: String?,
        cache: InlineMaterialInstanceCache?
    ) -> (any Material)? {
        guard let material else { return nil }
        guard let cache, reference == nil else { return material.makeMaterial() }
        return cache.instance(for: material)
    }

    /// Retains the node's opaque component bag for round-trip and runs any registered builders.
    ///
    /// The full bag (every namespace, registered or not) is attached first so an unclaimed entry
    /// still survives a save. Registered builders then run per matching namespace; a builder that
    /// throws is logged and skipped, leaving the payload preserved but its live component absent.
    private func applySceneComponentBag(
        _ bag: SceneNodeComponentBag,
        to node: Node,
        componentBuilders: SceneComponentBuilderRegistry
    ) {
        guard !bag.isEmpty else { return }
        node.setSceneComponentBag(bag)

        guard !componentBuilders.isEmpty else { return }
        for namespace in bag.namespaces {
            guard
                let builder = componentBuilders.builder(for: namespace),
                let payload = bag.payload(for: namespace)
            else {
                continue
            }
            do {
                try builder(payload, node)
            } catch {
                AtomicLog.logger("SceneAsset").warning(
                    """
                    Component builder for namespace \(namespace) failed on node \
                    \(node.name); payload preserved, component skipped: \
                    \(String(describing: error))
                    """
                )
            }
        }
    }
}

/// Per-`addSceneAsset`-call cache mapping content-equal inline ``MaterialAsset`` descriptors to a single
/// shared live ``Material`` instance, so a scene with many identical inline materials assembles to one
/// instance rather than one per node. Scoped to a single assembly pass; not shared across loads.
@MainActor
final class InlineMaterialInstanceCache {
    private var instances: [MaterialAsset: any Material] = [:]

    /// The shared instance for `descriptor`, materializing and caching it on first use.
    func instance(for descriptor: MaterialAsset) -> any Material {
        if let existing = instances[descriptor] {
            return existing
        }
        let material = descriptor.makeMaterial()
        instances[descriptor] = material
        return material
    }
}

@MainActor
private final class SceneAssetCommitState {
    private let options: SceneBuildCommitOptions
    private let totalUnitCount: Int
    private let progress: SceneBuildProgressHandler?
    private var completedUnitCount = 0
    private var unitsSinceYield = 0
    private var lastReportedUnitCount = 0
    private let isCurrent: @MainActor () -> Bool
    private var batchStarted = ContinuousClock.now
    var isActive: Bool { isCurrent() }

    init(
        options: SceneBuildCommitOptions,
        totalUnitCount: Int,
        progress: SceneBuildProgressHandler?,
        continuingWhile isCurrent: @escaping @MainActor () -> Bool
    ) {
        self.isCurrent = isCurrent
        self.options = options
        self.totalUnitCount = totalUnitCount
        self.progress = progress
    }

    func didMaterializeUnit(message: String) async {
        completedUnitCount += 1
        unitsSinceYield += 1
        let shouldYield = unitsSinceYield >= options.batchSize
            || (options.batchSize != Int.max && batchStarted.duration(to: .now) >= .milliseconds(4))
        if shouldYield || completedUnitCount == totalUnitCount {
            report(message: message)
            unitsSinceYield = 0
            if shouldYield {
                await Task.yield()
                batchStarted = .now
            }
        }
    }

    func finishIfNeeded() async {
        guard isActive else { return }
        guard completedUnitCount == 0 || lastReportedUnitCount < completedUnitCount else { return }
        report(message: "Committing scene")
        await Task.yield()
    }

    private func report(message: String) {
        lastReportedUnitCount = completedUnitCount
        progress?(SceneBuildProgress(
            phase: .committing,
            completedUnitCount: completedUnitCount,
            totalUnitCount: totalUnitCount,
            message: message
        ))
    }
}

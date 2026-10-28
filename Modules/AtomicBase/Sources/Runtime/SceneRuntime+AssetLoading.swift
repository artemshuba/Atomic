import Foundation

/// Callback used to customize a live scene immediately after loading a ``SceneAsset``.
public typealias LoadedSceneConfigurator = @MainActor (_ scene: Scene, _ asset: SceneAsset) throws -> Void
public extension SceneRuntime {
    func loadAsset(_ request: AssetLoadRequest) async throws -> LoadedAsset {
        let loadingContext = AssetLoadingContext(registry: resources)
        return try await resources.load(request, context: loadingContext)
    }

    func loadAsset(
        at url: URL,
        requestedKind: LoadedAsset.Kind? = nil,
        cachePolicy: AssetCachePolicy = .useCached,
        referenceContainmentRootURL: URL? = nil
    ) async throws -> LoadedAsset {
        try await loadAsset(
            AssetLoadRequest(
                url: url,
                requestedKind: requestedKind,
                cachePolicy: cachePolicy,
                referenceContainmentRootURL: referenceContainmentRootURL
            )
        )
    }

    func loadMeshAsset(
        at url: URL,
        cachePolicy: AssetCachePolicy = .useCached
    ) async throws -> MeshAsset {
        let asset = try await loadAsset(at: url, requestedKind: .mesh, cachePolicy: cachePolicy)
        guard case .mesh(let mesh) = asset else {
            throw AssetRegistryError.loadedUnexpectedKind(expected: .mesh, actual: asset.kind)
        }
        return mesh
    }

    func loadSceneAsset(
        at url: URL,
        cachePolicy: AssetCachePolicy = .useCached,
        referenceContainmentRootURL: URL? = nil
    ) async throws -> SceneAsset {
        let asset = try await loadAsset(
            at: url,
            requestedKind: .scene,
            cachePolicy: cachePolicy,
            referenceContainmentRootURL: referenceContainmentRootURL
        )
        guard case .scene(let scene) = asset else {
            throw AssetRegistryError.loadedUnexpectedKind(expected: .scene, actual: asset.kind)
        }
        return scene
    }

    /// Loads a scene as an immutable build product, without creating live ``Scene``/``Node`` state.
    ///
    /// This uses a background-safe ``SceneBuildProductLoader`` when one is registered for `url`.
    /// If that value-first path reports external asset references that still need the legacy
    /// registry, the method falls back to ``AssetRegistry`` loading before returning. Callers should
    /// commit the returned product on the main actor with ``Scene/commitSceneBuildProduct(_:parent:)``
    /// or ``makeScene(from:configure:)``. Caller cancellation reaches the background job and throws
    /// `CancellationError`. Opaque synchronous decoders finish their current call before returning.
    func loadSceneBuildProduct(
        at url: URL,
        cachePolicy: AssetCachePolicy = .useCached,
        referenceContainmentRootURL: URL? = nil,
        progress: SceneBuildProgressHandler? = nil
    ) async throws -> SceneBuildProduct {
        try Task.checkCancellation()
        progress?(SceneBuildProgress(phase: .queued, message: "Queued scene load"))

        let request = SceneBuildProductLoadRequest(
            url: url,
            cachePolicy: cachePolicy,
            referenceContainmentRootURL: referenceContainmentRootURL
        )
        if await sceneBuildProducts.loader(for: request) != nil {
            let job = buildSceneProduct(
                at: url,
                cachePolicy: cachePolicy,
                referenceContainmentRootURL: referenceContainmentRootURL
            )
            let progressTask = Task { @MainActor in
                for await update in job.progress {
                    progress?(update)
                }
            }

            do {
                let product = try await withTaskCancellationHandler {
                    try await job.value()
                } onCancel: {
                    progressTask.cancel()
                }
                await progressTask.value
                if !product.requiresAssetRegistryFallback {
                    return product
                }
                progress?(SceneBuildProgress(
                    phase: .importingAssets,
                    message: "Resolving external scene asset references"
                ))
            } catch {
                job.cancel()
                progressTask.cancel()
                await progressTask.value
                throw error
            }
        }

        return try await loadSceneBuildProductThroughAssetRegistry(
            at: url,
            cachePolicy: cachePolicy,
            referenceContainmentRootURL: referenceContainmentRootURL,
            progress: progress
        )
    }

    private func loadSceneBuildProductThroughAssetRegistry(
        at url: URL,
        cachePolicy: AssetCachePolicy,
        referenceContainmentRootURL: URL?,
        progress: SceneBuildProgressHandler?
    ) async throws -> SceneBuildProduct {
        progress?(SceneBuildProgress(phase: .reading, message: url.lastPathComponent))
        let sceneAsset = try await loadSceneAsset(
            at: url,
            cachePolicy: cachePolicy,
            referenceContainmentRootURL: referenceContainmentRootURL
        )
        let totalUnits = sceneAsset.nodeCountIncludingDescendants
            + sceneAsset.meshes.count
            + sceneAsset.materialReferenceCount
            + sceneAsset.lights.count
            + sceneAsset.cameras.count
        progress?(SceneBuildProgress(
            phase: .readyToCommit,
            completedUnitCount: totalUnits,
            totalUnitCount: totalUnits,
            message: "Scene build product ready"
        ))
        return SceneBuildProduct(sceneAsset: sceneAsset, sourceURL: url)
    }

    /// Creates a live scene from a previously loaded build product.
    ///
    /// The product can be produced by a background loader/generator, but the live scene graph is
    /// materialized here on the main actor.
    func makeScene(
        from product: SceneBuildProduct,
        componentBuilders: SceneComponentBuilderRegistry = SceneComponentBuilderRegistry(),
        configure: LoadedSceneConfigurator? = nil
    ) throws -> Scene {
        let scene = Scene()
        scene.commitSceneBuildProduct(product, componentBuilders: componentBuilders)
        try configure?(scene, product.sceneAsset)
        return scene
    }

    /// Creates a live scene from a previously loaded build product using a responsive main-actor
    /// commit. Prefer this async overload for editor/runtime scene loads where host UI should keep
    /// updating while large products are materialized into live nodes/components. Cancellation is
    /// checked between batches; the private partial scene is discarded without calling `configure`.
    func makeScene(
        from product: SceneBuildProduct,
        commitOptions: SceneBuildCommitOptions,
        componentBuilders: SceneComponentBuilderRegistry = SceneComponentBuilderRegistry(),
        configure: LoadedSceneConfigurator? = nil,
        progress: SceneBuildProgressHandler? = nil
    ) async throws -> Scene {
        try await materializeScene(from: product, commitOptions: commitOptions, componentBuilders: componentBuilders,
                                   configure: configure, progress: progress, continuingWhile: { true })
    }

    private func materializeScene(
        from product: SceneBuildProduct,
        commitOptions: SceneBuildCommitOptions,
        componentBuilders: SceneComponentBuilderRegistry = SceneComponentBuilderRegistry(),
        configure: LoadedSceneConfigurator?,
        progress: SceneBuildProgressHandler?,
        continuingWhile isCurrent: @escaping @MainActor () -> Bool
    ) async throws -> Scene {
        try Task.checkCancellation()
        guard isCurrent() else { throw CancellationError() }
        let scene = Scene()
        await scene.addSceneAsset(
            product.sceneAsset, commitOptions: commitOptions, componentBuilders: componentBuilders,
            progress: progress, continuingWhile: { !Task.isCancelled && isCurrent() }
        )
        try Task.checkCancellation()
        guard isCurrent() else { throw CancellationError() }
        try configure?(scene, product.sceneAsset)
        try Task.checkCancellation()
        guard isCurrent() else { throw CancellationError() }
        return scene
    }

    func loadScene(
        at url: URL,
        cachePolicy: AssetCachePolicy = .useCached,
        referenceContainmentRootURL: URL? = nil,
        commitOptions: SceneBuildCommitOptions = .responsive,
        componentBuilders: SceneComponentBuilderRegistry = SceneComponentBuilderRegistry(),
        configure: LoadedSceneConfigurator? = nil,
        progress: SceneBuildProgressHandler? = nil
    ) async throws -> Scene {
        let product = try await loadSceneBuildProduct(
            at: url,
            cachePolicy: cachePolicy,
            referenceContainmentRootURL: referenceContainmentRootURL,
            progress: progress
        )
        return try await makeScene(
            from: product,
            commitOptions: commitOptions,
            componentBuilders: componentBuilders,
            configure: configure,
            progress: progress
        )
    }

    /// Starts a background scene-build job that produces a value ``SceneBuildProduct``.
    ///
    /// This is intended for procedural generators and import adapters that can do expensive work
    /// without touching live ``Scene``/``Node`` state. Existing registry-backed loading remains on
    /// the runtime actor until individual loaders are ported to value-first background pipelines.
    func buildSceneProduct(
        priority: TaskPriority? = .userInitiated,
        operation: @escaping SceneBuildOperation
    ) -> SceneBuildJob {
        SceneBuildWorker().build(priority: priority, operation: operation)
    }

    /// Starts a background URL-backed scene-build product load.
    ///
    /// This uses ``sceneBuildProducts`` rather than the main-actor ``resources`` registry. Register
    /// loaders that conform to ``SceneBuildProductLoader`` for formats that are safe to decode/import
    /// away from the main actor.
    func buildSceneProduct(
        at url: URL,
        cachePolicy: AssetCachePolicy = .useCached,
        referenceContainmentRootURL: URL? = nil,
        priority: TaskPriority? = .userInitiated
    ) -> SceneBuildJob {
        let registry = sceneBuildProducts
        let request = SceneBuildProductLoadRequest(
            url: url,
            cachePolicy: cachePolicy,
            referenceContainmentRootURL: referenceContainmentRootURL
        )
        return buildSceneProduct(priority: priority) { reporter in
            try await registry.load(request, reporter: reporter)
        }
    }

    /// Runs a background scene-build operation, commits the product, and installs the resulting scene.
    ///
    /// Retained background progress (the newest 64 pending updates) is delivered on the main actor before the final
    /// `.committing` and `.completed` updates. The heavy operation must produce value data only; live
    /// scene graph creation still happens during the main-actor commit. Only the newest installation
    /// request may publish: a newer `buildAndSetScene`/`loadAndSetScene` or explicit `setScene` causes
    /// an older request to throw `CancellationError` at its next checkpoint. Its private partial
    /// scene is discarded. A running synchronous operation is not preempted.
    @discardableResult
    func buildAndSetScene(
        priority: TaskPriority? = .userInitiated,
        commitOptions: SceneBuildCommitOptions = .responsive,
        configure: LoadedSceneConfigurator? = nil,
        progress: SceneBuildProgressHandler? = nil,
        operation: @escaping SceneBuildOperation
    ) async throws -> Scene {
        try Task.checkCancellation()
        let installation = UUID()
        sceneInstallationID = installation
        let currentProgress: SceneBuildProgressHandler = { [weak self] update in
            guard self?.sceneInstallationID == installation else { return }
            progress?(update)
        }
        let job = buildSceneProduct(priority: priority, operation: operation)
        let progressTask = Task { @MainActor in
            for await update in job.progress {
                currentProgress(update)
            }
        }

        do {
            let product = try await withTaskCancellationHandler {
                try await job.value()
            } onCancel: {
                progressTask.cancel()
            }
            await progressTask.value
            let scene = try await materializeScene(
                from: product,
                commitOptions: commitOptions,
                configure: configure,
                progress: currentProgress,
                continuingWhile: { self.sceneInstallationID == installation }
            )
            setScene(scene)
            progress?(SceneBuildProgress(phase: .completed, message: "Scene loaded"))
            return scene
        } catch {
            job.cancel()
            progressTask.cancel()
            await progressTask.value
            throw error
        }
    }

    /// Loads a URL-backed scene-build product in the background, commits it, and installs the scene.
    ///
    /// This is the off-main-safe counterpart to ``loadAndSetScene(at:cachePolicy:configure:progress:)``
    /// for formats that have been ported to ``SceneBuildProductLoader``.
    @discardableResult
    func buildAndSetScene(
        at url: URL,
        cachePolicy: AssetCachePolicy = .useCached,
        referenceContainmentRootURL: URL? = nil,
        priority: TaskPriority? = .userInitiated,
        commitOptions: SceneBuildCommitOptions = .responsive,
        configure: LoadedSceneConfigurator? = nil,
        progress: SceneBuildProgressHandler? = nil
    ) async throws -> Scene {
        let registry = sceneBuildProducts
        let request = SceneBuildProductLoadRequest(
            url: url,
            cachePolicy: cachePolicy,
            referenceContainmentRootURL: referenceContainmentRootURL
        )
        return try await buildAndSetScene(
            priority: priority,
            commitOptions: commitOptions,
            configure: configure,
            progress: progress
        ) { reporter in
            try await registry.load(request, reporter: reporter)
        }
    }

    /// Loads and privately commits a scene, then installs it only if this is still the newest
    /// installation request. Cancellation or supersession throws `CancellationError` without
    /// replacing the current scene or reporting `.completed`. Custom legacy loaders stay on their
    /// documented actor; synchronous decoding is only cooperatively cancellable at its boundaries.
    @discardableResult
    func loadAndSetScene(
        at url: URL,
        cachePolicy: AssetCachePolicy = .useCached,
        referenceContainmentRootURL: URL? = nil,
        commitOptions: SceneBuildCommitOptions = .responsive,
        configure: LoadedSceneConfigurator? = nil,
        progress: SceneBuildProgressHandler? = nil
    ) async throws -> Scene {
        try Task.checkCancellation()
        let installation = UUID()
        sceneInstallationID = installation
        let currentProgress: SceneBuildProgressHandler = { [weak self] update in
            guard self?.sceneInstallationID == installation else { return }
            progress?(update)
        }
        let product = try await loadSceneBuildProduct(
            at: url,
            cachePolicy: cachePolicy,
            referenceContainmentRootURL: referenceContainmentRootURL,
            progress: currentProgress
        )
        let scene = try await materializeScene(
            from: product,
            commitOptions: commitOptions,
            configure: configure,
            progress: currentProgress,
            continuingWhile: { self.sceneInstallationID == installation }
        )
        setScene(scene)
        progress?(SceneBuildProgress(phase: .completed, message: "Scene loaded"))
        return scene
    }

    func loadMaterialAsset(
        at url: URL,
        cachePolicy: AssetCachePolicy = .useCached
    ) async throws -> MaterialAsset {
        let asset = try await loadAsset(at: url, requestedKind: .material, cachePolicy: cachePolicy)
        guard case .material(let material) = asset else {
            throw AssetRegistryError.loadedUnexpectedKind(expected: .material, actual: asset.kind)
        }
        return material
    }

    func loadTextureReference(
        at url: URL,
        cachePolicy: AssetCachePolicy = .useCached
    ) async throws -> TextureReference {
        let asset = try await loadAsset(at: url, requestedKind: .texture, cachePolicy: cachePolicy)
        guard case .texture(let reference) = asset else {
            throw AssetRegistryError.loadedUnexpectedKind(expected: .texture, actual: asset.kind)
        }
        return reference
    }
}

private extension SceneAsset {
    var materialReferenceCount: Int {
        meshes.reduce(0) { $0 + ($1.material == nil ? 0 : 1) }
            + nodes.reduce(0) { $0 + $1.materialReferenceCountIncludingDescendants }
    }
}

private extension SceneBuildProduct {
    var requiresAssetRegistryFallback: Bool {
        sceneAsset.issues.contains { issue in
            switch issue.kind {
            case .missingMaterialAsset, .missingMeshFile, .missingRecipeFile:
                return true
            }
        }
    }
}

private extension SceneNodeAsset {
    var materialReferenceCountIncludingDescendants: Int {
        (material == nil ? 0 : 1)
            + children.reduce(0) { $0 + $1.materialReferenceCountIncludingDescendants }
    }
}

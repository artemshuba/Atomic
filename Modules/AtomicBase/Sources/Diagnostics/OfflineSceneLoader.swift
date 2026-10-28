//
//  OfflineSceneLoader.swift
//  AtomicBase
//
//  Created by Artem Shuba on 17/07/2025.
//

import Foundation

/// Loads an `.atomicproject` or `.ascene` from disk into an assembled `Scene` through the engine's own
/// asset loaders — the shared offline entry point for diagnostics CLIs (and a candidate for
/// `atomic-validate` to adopt). No renderer or window is involved.
public enum OfflineSceneLoader {
    /// A load failure with a human message (usage/IO/format).
    public struct LoadError: Error, CustomStringConvertible {
        public let message: String
        public var description: String { message }
    }

    /// The result of loading: the assembled scene, the resolved scene file, and any loader issues.
    public struct Loaded {
        public let scene: Scene
        public let sceneURL: URL
        public let issues: [String]
    }

    /// Resolves and loads the scene at `path` (an `.atomicproject` package or a bare `.ascene`).
    /// - Throws: ``LoadError`` if the project/scene is missing or the asset is not a scene.
    @MainActor
    public static func load(path: String) async throws -> Loaded {
        let inputURL = URL(fileURLWithPath: path)
        let sceneURL: URL
        if inputURL.pathExtension == "atomicproject" {
            let projectFile = inputURL.appendingPathComponent("Project.json")
            let data = try Data(contentsOf: projectFile)
            guard let object = try JSONSerialization.jsonObject(with: data) as? [String: Any],
                  let mainScenePath = object["mainScenePath"] as? String else {
                throw LoadError(message: "Project.json is missing a string mainScenePath")
            }
            sceneURL = inputURL.appendingPathComponent(mainScenePath)
        } else {
            sceneURL = inputURL
        }

        guard FileManager.default.fileExists(atPath: sceneURL.path) else {
            throw LoadError(message: "scene file not found: \(sceneURL.path)")
        }

        let registry = AssetRegistry(loaders: [
            AtomicMeshAssetLoader(),
            AtomicMaterialAssetLoader(),
            AtomicSceneAssetLoader(),
        ])
        let context = AssetLoadingContext(registry: registry)
        let loaded = try await registry.load(AssetLoadRequest(url: sceneURL, requestedKind: .scene), context: context)
        guard case .scene(let asset) = loaded else {
            throw LoadError(message: "asset at \(sceneURL.lastPathComponent) is not a scene")
        }

        let scene = Scene()
        scene.addSceneAsset(asset)
        return Loaded(scene: scene, sceneURL: sceneURL, issues: asset.issues.map { String(describing: $0) })
    }
}

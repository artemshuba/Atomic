import AtomicAssets
import AtomicBase
import Foundation
import Observation

/// A session belongs to one mounted preview. Loading returns detached assets; publication checks
/// both request identity and cancellation before touching the live scene.
@MainActor
@Observable
final class AssetPreviewSession {
    private(set) var runtime: SceneRuntime?
    private(set) var hasEffects = false
    var isAnimationPlaying = true {
        didSet { content?.setAssetEffectsPaused(!isAnimationPlaying); runtime?.requestRender() }
    }
    private(set) var content: Node?
    private(set) var error: String?
    private(set) var isLoading = false
    let input = Input()
    private var scene: Scene?
    private var orbit: OrbitCameraControllerComponent?
    private var revision = 0
    private let load: @MainActor (Data) async throws -> [SceneNodeAsset]

    init(load: @escaping @MainActor (Data) async throws -> [SceneNodeAsset] = AssetPreviewSession.loadRecipe) {
        self.load = load
    }

    func update(_ input: AssetPreviewInput) async {
        revision += 1
        let request = revision
        isLoading = true
        defer { if revision == request { isLoading = false } }
        do {
            guard case .recipe(let data) = input else {
                if case .failure(let message) = input { error = message }
                return
            }
            try Task.checkCancellation()
            if runtime == nil { try start() }
            let nodes = try await load(data)
            guard request == revision, !Task.isCancelled, let scene else { return }
            let first = content == nil
            let replacement = Node(name: "Preview Asset")
            _ = scene.addSceneNodes(nodes, parent: replacement)
            content?.removeFromParent()
            scene.root.addChild(replacement)
            content = replacement
            hasEffects = replacement.hasAssetEffects
            replacement.setAssetEffectsPaused(!isAnimationPlaying)
            error = nil
            if first { frame() }
            runtime?.requestRender()
        } catch {
            guard request == revision, !Task.isCancelled else { return }
            self.error = error.localizedDescription
        }
    }

    func close() {
        revision += 1
        hasEffects = false
        runtime?.teardown()
        runtime = nil; scene = nil; content = nil; orbit = nil
        isLoading = false
    }

    func frame() {
        guard let content, let bounds = Self.bounds(of: content) else { return }
        let aspect = orbit?.node?.getComponent(CameraComponent.self)?.aspect ?? 1
        orbit?.frame(center: bounds.center, radius: max(0.1, (bounds.max - bounds.min).length() * 0.5),
                     margin: 1.4 / min(1, max(0.1, aspect)))
        runtime?.requestRender()
    }

    func drag(_ delta: Vector2, pan: Bool) {
        if pan { orbit?.pan(byScreenDelta: delta, mode: .screenPlane) }
        else { orbit?.orbit(byScreenDelta: delta) }
        runtime?.requestRender()
    }

    func zoom(_ magnification: Float) {
        orbit?.zoom(byMagnification: magnification)
        runtime?.requestContinuousRendering()
    }

    private func start() throws {
        let runtime = try SceneRuntime(renderer: MetalRenderer())
        let scene = Scene()
        _ = scene.addLight(name: "Key", type: .directional, color: Vector3(1, 0.94, 0.85), intensity: 2.4,
                           position: Vector3(3, 5, 3), rotation: Vector3(-0.85, -0.6, 0))
        let fill = scene.addLight(name: "Fill", type: .directional, color: Vector3(0.72, 0.80, 1), intensity: 0.6,
                                  position: Vector3(-4, 3, -2), rotation: Vector3(-0.5, 2.2, 0))
        fill.getComponent(LightComponent.self)?.castsShadows = false
        _ = scene.addLight(name: "Ambient", type: .ambient, color: Vector3(0.30, 0.33, 0.38), intensity: 0.45)
        let position = Vector3(2.5, 1.8, 3)
        let target = Vector3(0, 0.3, 0)
        let camera = scene.addCamera(position: position, lookAt: target)
        let orbit = OrbitCameraControllerComponent(cameraPosition: position, target: target, input: input)
        camera.addComponent(orbit)
        runtime.renderer.viewportGrid = RendererViewportGridSettings(isEnabled: true, spacing: 0.25)
        runtime.setScene(scene)
        self.runtime = runtime; self.scene = scene; self.orbit = orbit
    }

    static func bounds(of node: Node) -> AxisAlignedBoundingBox? {
        var bounds = node.getComponent(MeshComponent.self)?.worldBounds
        for child in node.children {
            if let childBounds = Self.bounds(of: child) { bounds = bounds.map { $0.union(childBounds) } ?? childBounds }
        }
        return bounds
    }

    private static func loadRecipe(_ data: Data) async throws -> [SceneNodeAsset] {
        // Use the same native validation/materialization path as an editor. Every request has its own
        // location and registry, so a previous preview cannot cache or overwrite another result.
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent("atomic-canvas-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: folder) }
        let url = folder.appendingPathComponent("preview.arecipe")
        try data.write(to: url, options: .atomic)
        let asset = try await AtomicAssetRecipeLoader.load(at: url,
            context: AssetLoadingContext(registry: AssetRegistry()), referenceContainmentRootURL: folder)
        guard asset.issues.isEmpty else {
            throw PreviewLoadError(issues: String(describing: asset.issues))
        }
        return asset.nodes
    }
}

private struct PreviewLoadError: LocalizedError {
    let issues: String
    var errorDescription: String? { "Unable to load generated asset: \(issues)" }
}

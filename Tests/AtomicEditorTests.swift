import Foundation
import Testing
import AtomicBase
@testable import AtomicEditor

@Suite("AtomicEditor Smoke Tests")
struct AtomicEditorTests {
    @Test("Editor app test target builds")
    func editorAppTestTargetBuilds() {
        #expect(true)
    }

    @MainActor
    @Test("Scene document controller canonicalizes duplicate load URLs")
    func sceneDocumentControllerCanonicalizesDuplicateLoadURLs() async throws {
        let fixture = try TemporaryEditorSceneDocumentDirectory()
        let controller = EditorSceneDocumentController()
        let renderer = try #require(CapturingEditorRenderer())
        let runtime = try SceneRuntime(
            renderer: renderer,
            resources: AssetRegistry(loaders: [AtomicSceneAssetLoader()])
        )

        let loaded = try await withCheckedThrowingContinuation { continuation in
            let started = controller.loadProjectScene(
                projectSession: fixture.linkSession,
                runtime: runtime,
                configure: { _, _ in },
                onWillLoad: {},
                onDidLoad: { continuation.resume(returning: $0) },
                onFailure: { continuation.resume(throwing: $0) }
            )
            #expect(started)

            let duplicateStarted = controller.loadProjectScene(
                projectSession: fixture.realSession,
                runtime: runtime,
                configure: { _, _ in },
                onWillLoad: {},
                onDidLoad: { _ in },
                onFailure: { _ in }
            )
            #expect(!duplicateStarted)
        }

        #expect(loaded.sceneURL == EditorSceneDocumentController.canonicalSceneURL(fixture.realSceneURL))
    }

    @MainActor
    @Test("Scene document controller owns load edit save reload flow")
    func sceneDocumentControllerOwnsLoadEditSaveReloadFlow() async throws {
        let fixture = try TemporaryEditorSceneDocumentDirectory()
        let controller = EditorSceneDocumentController()
        let renderer = try #require(CapturingEditorRenderer())
        let runtime = try SceneRuntime(
            renderer: renderer,
            resources: AssetRegistry(loaders: [
                AtomicSceneAssetLoader()
            ])
        )

        let loaded = try await withCheckedThrowingContinuation { continuation in
            let started = controller.loadProjectScene(
                projectSession: fixture.realSession,
                runtime: runtime,
                configure: { _, _ in },
                onWillLoad: {},
                onDidLoad: { continuation.resume(returning: $0) },
                onFailure: { continuation.resume(throwing: $0) }
            )
            #expect(started)
        }
        loaded.scene.addLight(name: "Controller Saved Light", type: .point, intensity: 3)

        var didPrepareForSave = false
        controller.registerSavePreparation {
            didPrepareForSave = true
        }
        let maybeSceneData = try controller.makeMainSceneData()
        let sceneData = try #require(maybeSceneData)
        #expect(didPrepareForSave)

        try fixture.store.save(
            fixture.project,
            at: fixture.realPackageURL,
            mainSceneData: sceneData
        )

        let reloaded = try await runtime.loadScene(
            at: fixture.realSession.mainSceneURL,
            cachePolicy: .reloadIgnoringCache
        )
        #expect(reloaded.root.children.contains { $0.name == "Controller Saved Light" })
    }
}

private struct TemporaryEditorSceneDocumentDirectory {
    let rootURL: URL
    let store: AtomicEditorProjectStore
    let project: AtomicEditorProject
    let realPackageURL: URL
    let realSceneURL: URL
    let realSession: EditorProjectSession
    let linkSession: EditorProjectSession

    init() throws {
        store = AtomicEditorProjectStore()
        rootURL = FileManager.default.temporaryDirectory
            .appendingPathComponent("AtomicEditorTests")
            .appendingPathComponent(UUID().uuidString)
        realPackageURL = try store.packageURL(forProjectNamed: "Project", in: rootURL)
        project = try store.createProject(name: "Project", at: realPackageURL)
        realSceneURL = project.layout.mainSceneURL(in: realPackageURL, metadata: project.metadata)
        realSession = EditorProjectSession(project: project, packageURL: realPackageURL)

        let linkPackageURL = rootURL.appendingPathComponent("Linked.atomicproject")
        try FileManager.default.createSymbolicLink(at: linkPackageURL, withDestinationURL: realPackageURL)
        linkSession = EditorProjectSession(project: project, packageURL: linkPackageURL)
    }
}

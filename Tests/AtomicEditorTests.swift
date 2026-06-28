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
        let activeScene = try #require(try controller.makeActiveSceneData())
        #expect(didPrepareForSave)

        try fixture.store.save(
            fixture.project,
            at: fixture.realPackageURL,
            sceneData: activeScene.data,
            sceneRelativePath: activeScene.relativePath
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

@Suite("Package Import Tree")
struct PackageImportNodeTests {
    private func entries(_ paths: String...) -> [AtomicPackageEntry] {
        paths.map { AtomicPackageEntry(path: $0, byteSize: 1) }
    }

    @Test("Nested paths fold into folder nodes with file leaves")
    func buildsNestedTree() throws {
        let tree = PackageImportNode.build(from: entries(
            "progs/player.mdl",
            "maps/e1m1.bsp",
            "maps/e1m2.bsp"
        ))

        // Folders sort before files; folders alpha-sorted.
        #expect(tree.map(\.name) == ["maps", "progs"])
        let allDirectories = tree.allSatisfy(\.isDirectory)
        #expect(allDirectories)

        let maps = try #require(tree.first(where: { $0.name == "maps" }))
        #expect(maps.entry == nil)
        #expect(maps.children?.map(\.name) == ["e1m1.bsp", "e1m2.bsp"])
        let map = try #require(maps.children?.first)
        #expect(!map.isDirectory)
        #expect(map.entry?.path == "maps/e1m1.bsp")
        #expect(map.children == nil)
    }

    @Test("Deeply nested paths build intermediate folders")
    func buildsDeepTree() throws {
        let tree = PackageImportNode.build(from: entries("gfx/env/sky/top.tga"))
        #expect(tree.map(\.name) == ["gfx"])
        let leaf = try #require(tree.first?.children?.first?.children?.first?.children?.first)
        #expect(leaf.name == "top.tga")
        #expect(leaf.entry?.path == "gfx/env/sky/top.tga")
    }

    @Test("Root-level files become leaves without folders")
    func buildsFlatTree() {
        let tree = PackageImportNode.build(from: entries("readme.txt", "palette.lmp"))
        let noDirectories = tree.allSatisfy { !$0.isDirectory }
        #expect(noDirectories)
        #expect(tree.map(\.name) == ["palette.lmp", "readme.txt"])
    }

    @Test("Node ids are unique across the tree")
    func nodeIDsAreUnique() {
        let tree = PackageImportNode.build(from: entries(
            "maps/e1m1.bsp", "maps/e1m2.bsp", "progs/player.mdl"
        ))
        var seen: Set<String> = []
        var duplicates: [String] = []
        func collect(_ nodes: [PackageImportNode]) {
            for node in nodes {
                if !seen.insert(node.id).inserted { duplicates.append(node.id) }
                collect(node.children ?? [])
            }
        }
        collect(tree)
        #expect(duplicates.isEmpty)
    }
}

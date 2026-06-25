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
    @Test("Runtime store canonicalizes scene load URLs")
    func runtimeStoreCanonicalizesSceneLoadURLs() throws {
        let fixture = try TemporaryEditorRuntimeStoreDirectory()
        let store = EditorRuntimeStore()
        let first = try #require(store.beginSceneLoad(for: fixture.linkSceneURL))

        #expect(first.canonicalURL == EditorRuntimeStore.canonicalSceneURL(fixture.realSceneURL))
        #expect(store.beginSceneLoad(for: fixture.realSceneURL) == nil)
    }

    @MainActor
    @Test("New scene load makes older generation stale")
    func newSceneLoadMakesOlderGenerationStale() throws {
        let fixture = try TemporaryEditorRuntimeStoreDirectory()
        let store = EditorRuntimeStore()
        let renderer = try #require(CapturingEditorRenderer())
        let runtime = try SceneRuntime(renderer: renderer)
        store.runtime = runtime

        let first = try #require(store.beginSceneLoad(for: fixture.realSceneURL))
        let second = try #require(store.beginSceneLoad(for: fixture.secondSceneURL))

        #expect(
            !store.isCurrentSceneLoad(
                canonicalURL: first.canonicalURL,
                generation: first.generation,
                runtime: runtime
            )
        )
        #expect(
            store.isCurrentSceneLoad(
                canonicalURL: second.canonicalURL,
                generation: second.generation,
                runtime: runtime
            )
        )

        store.finishSceneLoad(
            canonicalURL: second.canonicalURL,
            generation: second.generation,
            runtime: runtime,
            succeeded: false
        )
        #expect(store.loadedSceneURL == nil)
    }
}

private struct TemporaryEditorRuntimeStoreDirectory {
    let rootURL: URL
    let realSceneURL: URL
    let linkSceneURL: URL
    let secondSceneURL: URL

    init() throws {
        rootURL = FileManager.default.temporaryDirectory
            .appendingPathComponent("AtomicEditorTests")
            .appendingPathComponent(UUID().uuidString)
        let packageURL = rootURL.appendingPathComponent("Project.atomicproject")
        let scenesURL = packageURL.appendingPathComponent("Scenes")
        try FileManager.default.createDirectory(at: scenesURL, withIntermediateDirectories: true)

        realSceneURL = scenesURL.appendingPathComponent("Main.ascene")
        secondSceneURL = scenesURL.appendingPathComponent("Second.ascene")
        FileManager.default.createFile(atPath: realSceneURL.path, contents: Data("{}".utf8))
        FileManager.default.createFile(atPath: secondSceneURL.path, contents: Data("{}".utf8))

        let linkPackageURL = rootURL.appendingPathComponent("Linked.atomicproject")
        try FileManager.default.createSymbolicLink(at: linkPackageURL, withDestinationURL: packageURL)
        linkSceneURL = linkPackageURL
            .appendingPathComponent("Scenes")
            .appendingPathComponent("..")
            .appendingPathComponent("Scenes")
            .appendingPathComponent("Main.ascene")
    }
}

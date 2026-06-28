import Foundation
import Testing
@testable import AtomicEditor

@Suite("Atomic Project Document")
struct AtomicProjectDocumentTests {
    @Test("URL writer saves snapshots through the project package store")
    @MainActor
    func urlWriterSavesSnapshotsThroughProjectPackageStore() async throws {
        let tempDirectory = try TemporaryAtomicProjectDocumentDirectory()
        let store = AtomicEditorProjectStore()
        let sourceURL = try store.packageURL(forProjectNamed: "Source", in: tempDirectory.url)
        let destinationURL = try store.packageURL(forProjectNamed: "Destination", in: tempDirectory.url)
        let project = try store.createProject(name: "Source", at: sourceURL)
        let sceneData = Data("""
        {
          "version": 1,
          "nodes": [
            { "name": "Saved By Document Writer" }
          ]
        }
        """.utf8)
        let snapshot = AtomicProjectDocumentSnapshot(
            project: project,
            packageURL: sourceURL,
            sceneData: sceneData,
            sceneRelativePath: nil
        )
        let progress = Progress(totalUnitCount: 1)

        try await AtomicProjectDocumentWriter(recentProjectRecorder: nil).write(
            content: snapshot,
            to: destinationURL,
            previous: nil,
            progress: progress.subprogress(assigningCount: 1)
        )

        let loaded = try store.loadProject(at: destinationURL)
        let savedSceneData = try Data(contentsOf: loaded.layout.mainSceneURL(in: destinationURL, metadata: loaded.metadata))
        let savedSceneText = String(decoding: savedSceneData, as: UTF8.self)

        #expect(loaded.metadata.name == "Destination")
        #expect(savedSceneText.contains("Saved By Document Writer"))
    }

    @Test("URL writer preserves the main scene when snapshot has no scene data")
    @MainActor
    func urlWriterPreservesMainSceneWhenSnapshotHasNoSceneData() async throws {
        let tempDirectory = try TemporaryAtomicProjectDocumentDirectory()
        let store = AtomicEditorProjectStore()
        let packageURL = try store.packageURL(forProjectNamed: "Preserve", in: tempDirectory.url)
        let existingSceneData = Data("""
        {
          "version": 1,
          "nodes": [
            { "name": "Existing Cube" }
          ]
        }
        """.utf8)
        let project = try store.createProject(
            name: "Preserve",
            at: packageURL,
            initialSceneData: existingSceneData
        )
        let snapshot = AtomicProjectDocumentSnapshot(
            project: project,
            packageURL: packageURL,
            sceneData: nil,
            sceneRelativePath: nil
        )
        let progress = Progress(totalUnitCount: 1)

        try await AtomicProjectDocumentWriter(recentProjectRecorder: nil).write(
            content: snapshot,
            to: packageURL,
            previous: nil,
            progress: progress.subprogress(assigningCount: 1)
        )

        let savedSceneData = try Data(contentsOf: packageURL.appendingPathComponent("Scenes/Main.ascene"))
        #expect(savedSceneData == existingSceneData)
    }
}

private struct TemporaryAtomicProjectDocumentDirectory {
    let url: URL

    init() throws {
        url = FileManager.default.temporaryDirectory
            .appendingPathComponent("AtomicProjectDocumentTests")
            .appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
    }
}

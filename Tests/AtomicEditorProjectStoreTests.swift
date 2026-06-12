import Foundation
import Testing
@testable import AtomicEditor

@Suite("AtomicEditor Project Store")
struct AtomicEditorProjectStoreTests {
    @Test("Creates atomic project package with default layout")
    func createsProjectPackageWithDefaultLayout() throws {
        let tempDirectory = try TemporaryEditorDirectory()
        let fixedDate = Date(timeIntervalSince1970: 1_800_000_000)
        let store = AtomicEditorProjectStore(now: { fixedDate })
        let packageURL = try store.packageURL(forProjectNamed: "Sample Project", in: tempDirectory.url)

        let project = try store.createProject(name: "Sample Project", at: packageURL)

        #expect(packageURL.lastPathComponent == "Sample Project.atomicproject")
        #expect(project.metadata.schemaVersion == 1)
        #expect(project.metadata.name == "Sample Project")
        #expect(project.metadata.mainScenePath == "Scenes/Main.hscene")
        #expect(project.metadata.createdAt == fixedDate)
        #expect(project.metadata.updatedAt == fixedDate)

        #expect(FileManager.default.fileExists(atPath: packageURL.path))
        #expect(FileManager.default.fileExists(atPath: packageURL.appendingPathComponent("Project.json").path))
        #expect(FileManager.default.fileExists(atPath: packageURL.appendingPathComponent("Scenes").path))
        #expect(FileManager.default.fileExists(atPath: packageURL.appendingPathComponent("Assets").path))
        #expect(FileManager.default.fileExists(atPath: packageURL.appendingPathComponent("Generated").path))
        #expect(FileManager.default.fileExists(atPath: packageURL.appendingPathComponent("Cache").path))
        #expect(FileManager.default.fileExists(atPath: packageURL.appendingPathComponent("Scenes/Main.hscene").path))

        let mainSceneData = try Data(contentsOf: packageURL.appendingPathComponent("Scenes/Main.hscene"))
        let mainSceneText = String(decoding: mainSceneData, as: UTF8.self)
        #expect(mainSceneText.contains("\"nodes\": []"))
    }

    @Test("Loads saved project metadata")
    func loadsSavedProjectMetadata() throws {
        let tempDirectory = try TemporaryEditorDirectory()
        let store = AtomicEditorProjectStore(now: { Date(timeIntervalSince1970: 1_800_000_000) })
        let packageURL = try store.packageURL(forProjectNamed: "Load Test", in: tempDirectory.url)
        let createdProject = try store.createProject(name: "Load Test", at: packageURL)

        let loadedProject = try store.loadProject(at: packageURL)

        #expect(loadedProject == createdProject)
        #expect(store.mainSceneURL(for: loadedProject, at: packageURL).lastPathComponent == "Main.hscene")
    }

    @Test("Scans project asset directory")
    func scansProjectAssetDirectory() throws {
        let tempDirectory = try TemporaryEditorDirectory()
        let store = AtomicEditorProjectStore()
        let packageURL = try store.packageURL(forProjectNamed: "Asset Test", in: tempDirectory.url)
        let project = try store.createProject(name: "Asset Test", at: packageURL)
        let assetsURL = project.layout.assetsURL(in: packageURL)

        try FileManager.default.createDirectory(
            at: assetsURL.appendingPathComponent("Materials"),
            withIntermediateDirectories: true
        )
        try FileManager.default.createDirectory(
            at: assetsURL.appendingPathComponent("Textures"),
            withIntermediateDirectories: true
        )
        try Data("mesh".utf8).write(to: assetsURL.appendingPathComponent("Cube.hmesh"))
        try Data("material".utf8).write(to: assetsURL.appendingPathComponent("Materials/Oak.mtlx"))
        try Data("texture".utf8).write(to: assetsURL.appendingPathComponent("Textures/Oak_BaseColor.png"))

        let index = try EditorProjectAssetScanner().scan(project: project, at: packageURL)

        #expect(index.assets.map(\.relativePath) == [
            "Cube.hmesh",
            "Materials/Oak.mtlx",
            "Textures/Oak_BaseColor.png"
        ])
        #expect(index.assets.map(\.kind) == [.mesh, .material, .texture])
        #expect(index.assets.first?.byteSize == 4)
    }

    @Test("Save returns project with updated metadata")
    func saveReturnsProjectWithUpdatedMetadata() throws {
        let tempDirectory = try TemporaryEditorDirectory()
        let createdAt = Date(timeIntervalSince1970: 1_800_000_000)
        let updatedAt = Date(timeIntervalSince1970: 1_800_000_100)
        let createStore = AtomicEditorProjectStore(now: { createdAt })
        let saveStore = AtomicEditorProjectStore(now: { updatedAt })
        let packageURL = try createStore.packageURL(forProjectNamed: "Save Test", in: tempDirectory.url)
        let createdProject = try createStore.createProject(name: "Save Test", at: packageURL)

        let savedProject = try saveStore.save(createdProject, at: packageURL)
        let loadedProject = try saveStore.loadProject(at: packageURL)

        #expect(savedProject.metadata.createdAt == createdProject.metadata.createdAt)
        #expect(savedProject.metadata.updatedAt == updatedAt)
        #expect(loadedProject == savedProject)
    }

    @Test("Save can replace main scene payload")
    func saveCanReplaceMainScenePayload() throws {
        let tempDirectory = try TemporaryEditorDirectory()
        let store = AtomicEditorProjectStore()
        let packageURL = try store.packageURL(forProjectNamed: "Scene Save Test", in: tempDirectory.url)
        let createdProject = try store.createProject(name: "Scene Save Test", at: packageURL)
        let sceneData = Data("""
        {
          "version": 1,
          "nodes": [
            { "name": "Saved Empty Group" }
          ]
        }
        """.utf8)

        try store.save(createdProject, at: packageURL, mainSceneData: sceneData)

        let savedSceneData = try Data(contentsOf: packageURL.appendingPathComponent("Scenes/Main.hscene"))
        #expect(savedSceneData == sceneData)
    }

    @Test("Save reports missing main scene when no replacement payload is provided")
    func saveReportsMissingMainSceneWhenNoReplacementPayloadIsProvided() throws {
        let tempDirectory = try TemporaryEditorDirectory()
        let store = AtomicEditorProjectStore()
        let packageURL = try store.packageURL(forProjectNamed: "Broken Save", in: tempDirectory.url)
        let project = try store.createProject(name: "Broken Save", at: packageURL)
        let mainSceneURL = packageURL.appendingPathComponent("Scenes/Main.hscene")
        try FileManager.default.removeItem(at: mainSceneURL)

        #expect(throws: AtomicEditorProjectStoreError.missingMainScene(mainSceneURL)) {
            try store.save(project, at: packageURL)
        }
    }

    @Test("Rejects non atomic project package URLs")
    func rejectsNonAtomicProjectPackageURLs() throws {
        let tempDirectory = try TemporaryEditorDirectory()
        let store = AtomicEditorProjectStore()
        let invalidURL = tempDirectory.url.appendingPathComponent("PlainFolder")

        #expect(throws: AtomicEditorProjectStoreError.invalidProjectExtension(invalidURL)) {
            try store.createProject(name: "Invalid", at: invalidURL)
        }
    }

    @Test("Reports missing main scene on load")
    func reportsMissingMainSceneOnLoad() throws {
        let tempDirectory = try TemporaryEditorDirectory()
        let store = AtomicEditorProjectStore()
        let packageURL = try store.packageURL(forProjectNamed: "Broken", in: tempDirectory.url)
        try store.createProject(name: "Broken", at: packageURL)

        let mainSceneURL = packageURL.appendingPathComponent("Scenes/Main.hscene")
        try FileManager.default.removeItem(at: mainSceneURL)

        #expect(throws: AtomicEditorProjectStoreError.missingMainScene(mainSceneURL)) {
            try store.loadProject(at: packageURL)
        }
    }
}

private struct TemporaryEditorDirectory {
    let url: URL

    init() throws {
        url = FileManager.default.temporaryDirectory
            .appendingPathComponent("AtomicEditorProjectStoreTests")
            .appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
    }
}

import Foundation
import Testing
import AtomicFoundation
@testable import AtomicEditor

@Suite("AtomicEditor Smoke Tests")
struct AtomicEditorTests {
    @Test("Editor app test target builds")
    func editorAppTestTargetBuilds() {
        #expect(true)
    }

    @MainActor
    @Test("Editor viewport creates a project-independent camera outside scene graph")
    func editorViewportCreatesCameraOutsideSceneGraph() {
        let scene = Scene()
        let controls = EditorViewportSceneSupport.addViewportControls(to: scene)

        #expect(controls != nil)
        #expect(scene.activeCamera == nil)
        #expect(controls?.cameraNode.name == EditorViewportSceneSupport.cameraNodeName)
        #expect(controls?.cameraNode.parent == nil)
        #expect(controls?.cameraNode.getComponent(CameraComponent.self) != nil)
        #expect(scene.root.children.filter { $0.getComponent(MeshComponent.self) != nil }.isEmpty)
    }

    @MainActor
    @Test("Editor viewport camera does not replace scene cameras")
    func editorViewportCameraDoesNotReplaceSceneCameras() {
        let scene = Scene()
        let sceneCamera = scene.addCamera(name: "Scene Camera", position: Vector3(0, 1, 5))

        let controls = EditorViewportSceneSupport.addViewportControls(to: scene)

        #expect(scene.activeCamera === sceneCamera)
        #expect(sceneCamera.parent === scene.root)
        #expect(controls?.cameraNode !== sceneCamera)
        #expect(controls?.cameraNode.parent == nil)
    }

    @MainActor
    @Test("Editor app state tracks dirty state around active project saves")
    func editorAppStateTracksDirtyStateAroundActiveProjectSaves() throws {
        let tempDirectory = try TemporaryEditorDirectory()
        let savedAt = Date(timeIntervalSince1970: 1_800_000_200)
        let appState = AtomicEditorAppState()
        appState.projectStore.now = { savedAt }
        let packageURL = try appState.projectStore.packageURL(forProjectNamed: "Dirty State", in: tempDirectory.url)
        let project = try appState.projectStore.createProject(name: "Dirty State", at: packageURL)

        appState.setActiveProject(project, packageURL: packageURL)
        #expect(appState.isProjectDirty == false)
        #expect(appState.workspaceWindowTitle == "Dirty State")

        appState.markProjectDirty()
        #expect(appState.isProjectDirty == true)
        #expect(appState.workspaceWindowTitle == "Dirty State *")

        let sceneData = Data("""
        {
          "version": 1,
          "nodes": []
        }
        """.utf8)
        try appState.saveActiveProject(mainSceneData: sceneData)

        #expect(appState.isProjectDirty == false)
        #expect(appState.workspaceWindowTitle == "Dirty State")
        #expect(appState.projectSession?.project.metadata.updatedAt == savedAt)
        #expect(try Data(contentsOf: packageURL.appendingPathComponent("Scenes/Main.hscene")) == sceneData)
    }

    @MainActor
    @Test("Editor app state saves dirty project before closing it")
    func editorAppStateSavesDirtyProjectBeforeClosingIt() throws {
        let tempDirectory = try TemporaryEditorDirectory()
        let savedAt = Date(timeIntervalSince1970: 1_800_000_300)
        let appState = AtomicEditorAppState()
        appState.projectStore.now = { savedAt }
        let packageURL = try appState.projectStore.packageURL(forProjectNamed: "Close Dirty", in: tempDirectory.url)
        let project = try appState.projectStore.createProject(name: "Close Dirty", at: packageURL)

        appState.setActiveProject(project, packageURL: packageURL)
        appState.markProjectDirty()

        try appState.closeActiveProjectSavingIfNeeded()

        #expect(appState.projectSession == nil)
        #expect(appState.isProjectDirty == false)
        #expect(appState.workspaceWindowTitle == "AtomicEditor")

        let loadedProject = try appState.projectStore.loadProject(at: packageURL)
        #expect(loadedProject.metadata.updatedAt == savedAt)
    }
}

private struct TemporaryEditorDirectory {
    let url: URL

    init() throws {
        url = FileManager.default.temporaryDirectory
            .appendingPathComponent("AtomicEditorTests")
            .appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
    }
}

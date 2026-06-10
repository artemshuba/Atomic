import Foundation
import MetalKit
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
    @Test("Editor viewport submits renderer overlay icons for non-mesh scene nodes")
    func editorViewportSubmitsRendererOverlayIconsForNonMeshSceneNodes() throws {
        let scene = Scene()
        let lightNode = scene.addLight(name: "Ambient Light", type: .ambient, position: Vector3(0, 0, 0))
        let renderer = try #require(CapturingEditorRenderer())
        let controls = try #require(EditorViewportSceneSupport.addViewportControls(to: scene, renderer: renderer))

        controls.gizmos.syncGizmos()

        let icon = try #require(renderer.viewportOverlays?.icons.first)
        let lines = renderer.viewportOverlays?.lines3D ?? []

        #expect(icon.glyph == .lightbulb)
        #expect(icon.worldPosition == lightNode.worldPosition)
        #expect(icon.isHighlighted == false)
        #expect(lines.isEmpty)
        #expect(!scene.root.children.contains { $0.name == "Editor View Helpers" })
    }

    @MainActor
    @Test("Editor viewport overlay icons can pick light nodes without mesh components")
    func editorViewportOverlayIconsCanPickLightNodesWithoutMeshComponents() throws {
        let scene = Scene()
        let lightNode = scene.addLight(name: "Ambient Light", type: .ambient, position: Vector3(0, 0, 0))
        let renderer = try #require(CapturingEditorRenderer())
        let controls = try #require(EditorViewportSceneSupport.addViewportControls(to: scene, renderer: renderer))
        let camera = try #require(controls.cameraNode.getComponent(CameraComponent.self))
        let viewportSize = Vector2(800, 800)
        let projected = try #require(EditorViewportGizmoComponent.project(
            worldPosition: lightNode.worldPosition,
            viewProjectionMatrix: camera.projectionMatrix * camera.viewMatrix,
            viewportSize: viewportSize
        ))

        let pickedNode = controls.gizmos.pickNode(
            at: PointerClick(position: projected, viewportSize: viewportSize),
            cameraNode: controls.cameraNode
        )

        #expect(pickedNode === lightNode)
    }

    @MainActor
    @Test("Editor viewport submits line overlays for camera and light visual aids")
    func editorViewportSubmitsLineOverlaysForCameraAndLightVisualAids() throws {
        let scene = Scene()
        _ = scene.addCamera(name: "Scene Camera", position: Vector3(0, 1, 3))
        _ = scene.addLight(name: "Directional Light", type: .directional, position: Vector3(0, 2, 0))
        _ = scene.addLight(name: "Point Light", type: .point, range: 2, position: Vector3(1, 1, 0))
        let renderer = try #require(CapturingEditorRenderer())
        let controls = try #require(EditorViewportSceneSupport.addViewportControls(to: scene, renderer: renderer))

        controls.gizmos.syncGizmos()

        let overlays = try #require(renderer.viewportOverlays)
        #expect(overlays.icons.count == 3)
        #expect(overlays.lines3D.count > 0)
        #expect(!scene.root.children.contains { $0.name == "Editor View Helpers" })
    }

    @MainActor
    @Test("Editor app state tracks dirty state around active project saves")
    func editorAppStateTracksDirtyStateAroundActiveProjectSaves() throws {
        let tempDirectory = try TemporaryEditorDirectory()
        let savedAt = Date(timeIntervalSince1970: 1_800_000_200)
        let appState = try makeIsolatedAppState()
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
        let appState = try makeIsolatedAppState()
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

    @MainActor
    @Test("Editor app state records project restore marker while a project is active")
    func editorAppStateRecordsProjectRestoreMarkerWhileProjectIsActive() throws {
        let tempDirectory = try TemporaryEditorDirectory()
        let appState = try makeIsolatedAppState()
        let packageURL = try appState.projectStore.packageURL(forProjectNamed: "Restore Active", in: tempDirectory.url)
        let project = try appState.projectStore.createProject(name: "Restore Active", at: packageURL)
        let bookmarkData = Data([9, 8, 7])

        appState.setActiveProject(project, packageURL: packageURL, bookmarkData: bookmarkData)

        let restoreEntry = appState.projectRestoreStore.load()
        #expect(restoreEntry?.name == "Restore Active")
        #expect(restoreEntry?.url == packageURL)
        #expect(restoreEntry?.bookmarkData == bookmarkData)
    }

    @MainActor
    @Test("Editor app state clears project restore marker on explicit close")
    func editorAppStateClearsProjectRestoreMarkerOnExplicitClose() throws {
        let tempDirectory = try TemporaryEditorDirectory()
        let appState = try makeIsolatedAppState()
        let packageURL = try appState.projectStore.packageURL(forProjectNamed: "No Restore After Close", in: tempDirectory.url)
        let project = try appState.projectStore.createProject(name: "No Restore After Close", at: packageURL)

        appState.setActiveProject(project, packageURL: packageURL, bookmarkData: Data([1]))
        appState.closeActiveProject()

        #expect(appState.projectRestoreStore.load() == nil)
    }
}

@MainActor
private final class CapturingEditorRenderer: Renderer {
    let device: MTLDevice
    var isWireframeModeEnabled = false
    var viewportOverlays: RendererViewportOverlaySettings?

    init?() {
        guard let device = MTLCreateSystemDefaultDevice() else { return nil }
        self.device = device
    }

    func attachTo(view: MTKView) throws {}
    func updateDrawableSize(to size: CGSize) {}
    func render(scene: Scene) {}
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

@MainActor
private func makeIsolatedAppState() throws -> AtomicEditorAppState {
    let defaults = try makeIsolatedDefaults()
    return AtomicEditorAppState(
        recentProjectStore: RecentProjectStore(userDefaults: defaults),
        projectRestoreStore: ProjectRestoreStore(userDefaults: defaults)
    )
}

private func makeIsolatedDefaults() throws -> UserDefaults {
    let suiteName = "AtomicEditorTests.\(UUID().uuidString)"
    let defaults = try #require(UserDefaults(suiteName: suiteName))
    defaults.removePersistentDomain(forName: suiteName)
    return defaults
}

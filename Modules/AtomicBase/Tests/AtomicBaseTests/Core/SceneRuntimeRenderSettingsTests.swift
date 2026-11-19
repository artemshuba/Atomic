import XCTest
@testable import AtomicBase

/// `SceneRuntime.appliesSceneRenderSettings`: a plain host can let the scene's authored look drive
/// the renderer without calling `applySceneRenderSettings` itself.
@MainActor
final class SceneRuntimeRenderSettingsTests: XCTestCase {
    private let authoredFog = RendererFogSettings(isEnabled: true, color: Vector3(0.2, 0.3, 0.4), density: 0.01)
    private let hostFog = RendererFogSettings(isEnabled: true, color: Vector3(0.9, 0.1, 0.1), density: 0.2)

    private func makeRuntime() throws -> (SceneRuntime, MetalRenderer, Scene) {
        let renderer = try MetalRenderer()
        let runtime = try SceneRuntime(renderer: renderer)
        let scene = Scene()
        scene.renderSettings.fog = authoredFog
        scene.renderSettings.exposure = 1.5
        runtime.setScene(scene)
        return (runtime, renderer, scene)
    }

    func testOffByDefaultLeavesRendererStateAlone() throws {
        let (runtime, renderer, _) = try makeRuntime()
        renderer.fog = hostFog
        runtime.renderLoop.tick(RenderLoop.defaultFixedDelta)

        XCTAssertFalse(runtime.appliesSceneRenderSettings)
        XCTAssertEqual(renderer.fog, hostFog)
    }

    func testAppliesOnNextTickAndAgainOnlyAfterAnEdit() throws {
        let (runtime, renderer, scene) = try makeRuntime()
        runtime.appliesSceneRenderSettings = true
        runtime.renderLoop.tick(RenderLoop.defaultFixedDelta)
        XCTAssertEqual(renderer.fog, authoredFog)
        XCTAssertEqual(renderer.exposure, 1.5)

        // A direct renderer edit lasts while the scene's settings stay unchanged.
        renderer.fog = hostFog
        runtime.renderLoop.tick(RenderLoop.defaultFixedDelta)
        XCTAssertEqual(renderer.fog, hostFog)

        // Editing the scene's settings re-applies them.
        var edited = authoredFog
        edited.density = 0.03
        scene.renderSettings.fog = edited
        runtime.renderLoop.tick(RenderLoop.defaultFixedDelta)
        XCTAssertEqual(renderer.fog, edited)
    }

    func testSceneSwapAppliesTheNewScene() throws {
        let (runtime, renderer, _) = try makeRuntime()
        runtime.appliesSceneRenderSettings = true
        runtime.renderLoop.tick(RenderLoop.defaultFixedDelta)

        let other = Scene()
        runtime.setScene(other)
        runtime.renderLoop.tick(RenderLoop.defaultFixedDelta)
        XCTAssertEqual(renderer.fog, other.renderSettings.fog)
        XCTAssertFalse(renderer.fog.isEnabled)
    }

    func testRenderSettingsRevisionBumpsOnlyForRenderSettings() {
        let scene = Scene()
        let start = scene.revisions.renderSettingsRevision
        scene.root.addChild(Node(name: "Child"))
        XCTAssertEqual(scene.revisions.renderSettingsRevision, start)
        scene.renderSettings.exposure = 0.5
        XCTAssertEqual(scene.revisions.renderSettingsRevision, start &+ 1)
    }
}

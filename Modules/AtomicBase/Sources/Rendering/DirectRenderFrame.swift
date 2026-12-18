// atomic-feature: renderer.direct_frames

import Foundation

/// A frame given entirely as values: a camera, the objects to draw, the lights and the environment.
///
/// The direct input beside the scene-driven ``Renderer``: a host that keeps its own world renders it
/// without building a ``Scene`` of ``Node``s or live ``Material``s, and nothing is collected on the main
/// actor. The frame names its meshes by resident GPU resources (``DirectRenderMesh``); prepare them with
/// ``Renderer/prepareResources(for:priority:)`` first and keep the ticket while frames draw them.
/// Rendering a frame neither uploads its meshes nor releases resources a scene uses.
///
/// With no lights and the default environment, a frame shades with the renderer's ambient fill and
/// background, as an empty scene does.
public struct DirectRenderFrame: Sendable {
    /// The camera.
    public var camera: DirectRenderCamera
    /// The objects to draw, in drawing order for ties.
    public var items: [DirectRenderItem]
    /// The lights.
    public var lights: [RenderLight]
    /// The background and indirect light.
    public var environment: SceneEnvironment
    /// Shader time in seconds.
    public var time: Float

    /// The mesh resources the frame needs resident.
    public var meshKeys: Set<RenderMeshResourceKey> {
        Set(items.map(\.mesh.key))
    }

    /// Creates a frame.
    public init(
        camera: DirectRenderCamera,
        items: [DirectRenderItem],
        lights: [RenderLight] = [],
        environment: SceneEnvironment = SceneEnvironment(),
        time: Float = 0
    ) {
        self.camera = camera
        self.items = items
        self.lights = lights
        self.environment = environment
        self.time = time
    }
}

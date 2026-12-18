import Foundation

extension MetalRenderer {
    /// What a raster still draws: a scene seen through a camera node, or a direct frame of values.
    enum RasterStillInput {
        case scene(Scene, camera: Node)
        case direct(DirectRenderFrame)

        /// The background and indirect light the still is drawn in.
        @MainActor
        var environment: SceneEnvironment {
            switch self {
            case .scene(let scene, _):
                scene.environment
            case .direct(let frame):
                frame.environment
            }
        }

        /// A direct frame's projection, for the post pass's aspect-independent terms; nil for a scene.
        var directCameraProjectionMatrix: Matrix4x4? {
            guard case .direct(let frame) = self else { return nil }

            return frame.camera.projection.matrix
        }
    }
}

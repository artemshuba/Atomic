import Foundation

/// The camera of a ``DirectRenderFrame``, given as values: where it is and how it projects. No live
/// ``CameraComponent`` or ``Node`` is involved.
public struct DirectRenderCamera: Sendable {
    /// The camera's object-to-world transform; it looks along its local `-Z`, up along `+Y`.
    public var worldMatrix: Matrix4x4
    /// The projection. Its aspect ratio is replaced by the output's when a frame renders.
    public var projection: CameraProjection
    /// Lens aperture radius in world units for path-traced depth of field; `0` is a pinhole.
    public var aperture: Float
    /// Focus-plane distance in world units, ignored while ``aperture`` is `0`.
    public var focusDistance: Float

    /// Creates a camera at `worldMatrix` with `projection`.
    public init(
        worldMatrix: Matrix4x4,
        projection: CameraProjection = CameraProjection(),
        aperture: Float = 0,
        focusDistance: Float = CameraComponent.defaultFocusDistance
    ) {
        self.worldMatrix = worldMatrix
        self.projection = projection
        self.aperture = aperture
        self.focusDistance = focusDistance
    }

    /// The camera as a frame snapshot sees it, its aspect ratio matched to an output `width` × `height`.
    func snapshot(width: Int, height: Int) -> RenderCameraSnapshot {
        var projection = projection
        projection.setAspect(width: Float(width), height: Float(height))
        return RenderCameraSnapshot(worldMatrix: worldMatrix, projection: projection, aperture: aperture,
                                    focusDistance: focusDistance)
    }
}

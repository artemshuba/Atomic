//
//  DirectionalShadowFitting.swift
//  AtomicBase
//

import Foundation

/// Backend-neutral math for fitting a directional light's orthographic shadow frustum to a
/// region of the world. Extracted from `MetalShadowPass` so it can be unit-tested directly and
/// reused per-cascade once cascaded shadow maps land: each cascade fits the same way, to a slice
/// of the camera frustum instead of to the whole scene.
enum DirectionalShadowFitting {

    /// Returns the light-space view-projection that tightly encloses `worldPoints` when viewed
    /// along `lightDirection`, or `nil` if there are no points. The projection is orthographic
    /// (a directional light casts parallel rays) and maps depth into Metal's `[0, 1]` clip range.
    static func fit(worldPoints: [Vector3], lightDirection: Vector3) -> Matrix4x4? {
        guard let bounds = AxisAlignedBoundingBox.enclosing(points: worldPoints) else { return nil }

        let center = bounds.center
        let radius = max((bounds.max - bounds.min).length() * 0.5, 1.0)
        let direction = sanitizedDirection(lightDirection)

        // Look along the light from far enough back that the whole region is in front of the eye;
        // the exact distance cancels out once the ortho near/far are fit to the light-space bounds.
        let eye = center - direction * max(radius * 2.5, 6.0)
        let up = abs(Vector3.dot(direction, Vector3(0, 1, 0))) > 0.92
            ? Vector3(0, 0, 1)
            : Vector3(0, 1, 0)
        let view = Matrix4x4.lookAt(eye: eye, target: center, up: up)

        let lightSpace = bounds.transformed(by: view)
        let padding = max(radius * 0.08, 0.25)
        let near = max(0.01, -lightSpace.max.z - padding)
        let far = max(near + 1.0, -lightSpace.min.z + padding)
        let projection = orthographic(
            left: lightSpace.min.x - padding,
            right: lightSpace.max.x + padding,
            bottom: lightSpace.min.y - padding,
            top: lightSpace.max.y + padding,
            near: near,
            far: far
        )
        return projection * view
    }

    /// Normalizes a light direction, falling back to straight down for a degenerate vector.
    static func sanitizedDirection(_ direction: Vector3) -> Vector3 {
        let normalized = direction.normalized()
        return normalized.length() > 0.0001 ? normalized : Vector3(0, -1, 0)
    }

    /// Row-major orthographic projection mapping `[near, far]` into Metal's `z ∈ [0, 1]` clip range.
    static func orthographic(
        left: Float, right: Float,
        bottom: Float, top: Float,
        near: Float, far: Float
    ) -> Matrix4x4 {
        let width = max(right - left, 0.001)
        let height = max(top - bottom, 0.001)
        let depth = max(far - near, 0.001)
        return Matrix4x4([
            2 / width, 0, 0, -(right + left) / width,
            0, 2 / height, 0, -(top + bottom) / height,
            0, 0, -1 / depth, -near / depth,
            0, 0, 0, 1
        ])
    }
}

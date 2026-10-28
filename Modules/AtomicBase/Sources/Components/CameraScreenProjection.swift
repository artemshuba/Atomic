//
//  CameraScreenProjection.swift
//  AtomicBase
//
//  Created by Artem Shuba on 17/07/2025.
//

import Foundation

public extension CameraComponent {
    /// Projects a world-space point to a viewport pixel coordinate (origin top-left), the inverse of
    /// ``ScenePicking/makeRay(cameraNode:camera:screenPoint:viewportSize:)``.
    ///
    /// Returns `nil` when the point is on or behind the camera plane, or the viewport is degenerate.
    /// This is the generic camera math a host uses to turn "where is the target on screen" into an aim
    /// correction; mapping a screen offset to a mouse delta (sensitivity, invert-Y) stays host policy.
    ///
    /// - Parameters:
    ///   - worldPoint: The point in world space.
    ///   - viewportSize: The viewport size in the same pixel space picking uses.
    func projectToScreen(_ worldPoint: Vector3, viewportSize: Vector2) -> Vector2? {
        guard viewportSize.x > 0, viewportSize.y > 0 else { return nil }
        let clip = projectionMatrix * viewMatrix * Vector4(worldPoint.x, worldPoint.y, worldPoint.z, 1)
        guard clip.w > 0 else { return nil } // on/behind the camera
        let ndcX = clip.x / clip.w
        let ndcY = clip.y / clip.w
        return Vector2(
            (ndcX + 1) * 0.5 * viewportSize.x,
            (1 - ndcY) * 0.5 * viewportSize.y // top-left origin, matching makeRay
        )
    }
}

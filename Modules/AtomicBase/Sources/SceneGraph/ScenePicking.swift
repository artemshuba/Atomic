import Foundation

/// The hit produced by ``ScenePicker``: the picked node, the ray distance to its bounds, and those
/// bounds (handy for framing the selection).
public struct ScenePickResult {
    /// Picked node.
    public var node: Node
    /// Distance from the ray origin to the picked bounds.
    public var distance: Float
    /// World-space bounds hit by the pick ray.
    public var worldBounds: AxisAlignedBoundingBox

    /// Creates a scene pick result.
    public init(node: Node, distance: Float, worldBounds: AxisAlignedBoundingBox) {
        self.node = node
        self.distance = distance
        self.worldBounds = worldBounds
    }

    /// A reasonable focus target for the hit (the bounds center).
    public var focusPoint: Vector3 {
        worldBounds.center
    }
}

/// Ray-casts screen points against selectable mesh bounds for viewport picking. Tests AABBs (not
/// triangles), so it's a coarse-but-fast pick suited to selection.
@MainActor
public enum ScenePicker {
    /// Picks the nearest selectable mesh under `screenPoint`, using the scene's active camera.
    public static func pick(
        in scene: Scene,
        screenPoint: Vector2,
        viewportSize: Vector2
    ) -> ScenePickResult? {
        guard let cameraNode = scene.activeCamera else { return nil }
        return pick(
            inRoot: scene.root,
            cameraNode: cameraNode,
            screenPoint: screenPoint,
            viewportSize: viewportSize
        )
    }

    /// Picks the nearest selectable mesh under `screenPoint` within `root`, using the given camera.
    public static func pick(
        inRoot root: Node,
        cameraNode: Node,
        screenPoint: Vector2,
        viewportSize: Vector2
    ) -> ScenePickResult? {
        guard let camera = cameraNode.getComponent(CameraComponent.self),
              let ray = makeRay(
                cameraNode: cameraNode,
                camera: camera,
                screenPoint: screenPoint,
                viewportSize: viewportSize
              )
        else {
            return nil
        }

        return pick(inRoot: root, ray: ray)
    }

    /// Returns the nearest selectable mesh in `root` whose world bounds `ray` intersects.
    public static func pick(inRoot root: Node, ray: Ray) -> ScenePickResult? {
        var closest: ScenePickResult?
        var stack: [Node] = [root]

        while !stack.isEmpty {
            let node = stack.removeLast()
            guard node.isVisible else {
                continue
            }

            if let meshComponent = node.getComponent(MeshComponent.self),
               node.isSelectable,
               meshComponent.isSelectable,
               let worldBounds = meshComponent.worldBounds {
                if let distance = worldBounds.intersectionDistance(with: ray),
                   distance >= 0,
                   closest == nil || distance < (closest?.distance ?? .greatestFiniteMagnitude) {
                    closest = ScenePickResult(node: node, distance: distance, worldBounds: worldBounds)
                }
            }

            stack.append(contentsOf: node.children)
        }

        return closest
    }

    /// Builds a world-space ray from the camera through `screenPoint` (origin at the camera, in
    /// pixel coordinates with the origin at the top-left). Returns `nil` for a degenerate viewport.
    public static func makeRay(
        cameraNode: Node,
        camera: CameraComponent,
        screenPoint: Vector2,
        viewportSize: Vector2
    ) -> Ray? {
        guard viewportSize.x > 0 && viewportSize.y > 0 else { return nil }

        let ndcX = (screenPoint.x / viewportSize.x) * 2 - 1
        let ndcY = 1 - (screenPoint.y / viewportSize.y) * 2
        let inverseViewProjection = (camera.projectionMatrix * camera.viewMatrix).inverse

        let near = unproject(Vector4(ndcX, ndcY, 0, 1), using: inverseViewProjection)
        let far = unproject(Vector4(ndcX, ndcY, 1, 1), using: inverseViewProjection)

        guard let near, let far else { return nil }
        let direction = (far - near).normalized()
        guard direction.length() > 0 else { return nil }

        return Ray(origin: cameraNode.worldPosition, direction: direction)
    }

    private static func unproject(_ point: Vector4, using inverseViewProjection: Matrix4x4) -> Vector3? {
        let world = inverseViewProjection * point
        guard abs(world.w) > 0.000001 else { return nil }
        return Vector3(world.x / world.w, world.y / world.w, world.z / world.w)
    }
}

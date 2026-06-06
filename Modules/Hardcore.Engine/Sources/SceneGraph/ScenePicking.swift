import Foundation

public struct ScenePickResult {
    public var node: Node
    public var distance: Float
    public var worldBounds: AxisAlignedBoundingBox

    public init(node: Node, distance: Float, worldBounds: AxisAlignedBoundingBox) {
        self.node = node
        self.distance = distance
        self.worldBounds = worldBounds
    }

    public var focusPoint: Vector3 {
        worldBounds.center
    }
}

@MainActor
public enum ScenePicker {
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

    public static func pick(inRoot root: Node, ray: Ray) -> ScenePickResult? {
        var closest: ScenePickResult?
        var stack: [Node] = [root]

        while !stack.isEmpty {
            let node = stack.removeLast()
            if let meshComponent = node.getComponent(MeshComponent.self),
               meshComponent.isSelectable,
               let localBounds = meshComponent.mesh.bounds {
                let worldBounds = localBounds.transformed(by: node.worldMatrix)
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

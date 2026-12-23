// atomic-feature: editor.picking

import Foundation
import simd

/// How ``ScenePicker`` tests a selectable mesh against the pick ray.
public enum ScenePickPrecision: Sendable, Equatable {
    /// AABB-only: intersect the ray with each mesh's world-space bounding box. Fast and coarse; the
    /// historical default. A hit means the ray entered the box, not that it touched a triangle.
    case bounds
    /// Triangle-accurate: keep the AABB as a broad-phase reject, then verify accepted meshes against
    /// their actual triangles. The returned ``ScenePickResult/distance`` is the nearest triangle hit,
    /// and the precise-hit fields (world/local point, triangle index, barycentric, normal) are
    /// populated. More precise and more expensive; use it for selection where AABB false positives
    /// (e.g. a click near a long diagonal mesh) are unacceptable.
    case triangles
}

/// The hit produced by ``ScenePicker``: the picked node, the ray distance, and its world bounds
/// (handy for framing the selection).
///
/// The precise-hit fields (``worldHitPoint``, ``localHitPoint``, ``triangleIndex``,
/// ``barycentric``, ``hitNormal``) are populated only by ``ScenePickPrecision/triangles`` picking;
/// in ``ScenePickPrecision/bounds`` mode they are `nil`. ``distance`` is the AABB entry distance in
/// bounds mode and the nearest-triangle distance (in world units) in triangles mode.
public struct ScenePickResult {
    /// Picked node.
    public var node: Node
    /// Distance from the ray origin to the hit, in world units. AABB entry distance in bounds mode;
    /// nearest triangle distance in triangles mode.
    public var distance: Float
    /// World-space bounds of the picked mesh (handy for framing the selection).
    public var worldBounds: AxisAlignedBoundingBox

    /// World-space hit point on the picked triangle. `nil` in bounds mode.
    public var worldHitPoint: Vector3?
    /// Object/local-space hit point on the picked triangle. `nil` in bounds mode.
    public var localHitPoint: Vector3?
    /// Index of the hit triangle (0-based; multiply by 3 for the first index/vertex). `nil` in bounds
    /// mode.
    public var triangleIndex: Int?
    /// Barycentric coordinates of the hit within the picked triangle. `nil` in bounds mode.
    public var barycentric: Vector3?
    /// World-space geometric normal of the hit triangle, normalized and oriented toward the ray. `nil`
    /// in bounds mode.
    public var hitNormal: Vector3?

    /// Creates a bounds-mode scene pick result (no precise-hit metadata). Source-compatible with
    /// existing call sites.
    public init(node: Node, distance: Float, worldBounds: AxisAlignedBoundingBox) {
        self.node = node
        self.distance = distance
        self.worldBounds = worldBounds
        self.worldHitPoint = nil
        self.localHitPoint = nil
        self.triangleIndex = nil
        self.barycentric = nil
        self.hitNormal = nil
    }

    /// Creates a scene pick result carrying optional precise-hit metadata.
    public init(
        node: Node,
        distance: Float,
        worldBounds: AxisAlignedBoundingBox,
        worldHitPoint: Vector3?,
        localHitPoint: Vector3?,
        triangleIndex: Int?,
        barycentric: Vector3?,
        hitNormal: Vector3?
    ) {
        self.node = node
        self.distance = distance
        self.worldBounds = worldBounds
        self.worldHitPoint = worldHitPoint
        self.localHitPoint = localHitPoint
        self.triangleIndex = triangleIndex
        self.barycentric = barycentric
        self.hitNormal = hitNormal
    }

    /// A reasonable focus target for the hit: the precise world hit point when available (triangles
    /// mode), otherwise the bounds center.
    public var focusPoint: Vector3 {
        worldHitPoint ?? worldBounds.center
    }
}

/// Ray-casts screen points against selectable mesh geometry for viewport picking.
///
/// Default picking (``ScenePickPrecision/bounds``) tests AABBs — a coarse-but-fast pick. Opt into
/// ``ScenePickPrecision/triangles`` for triangle-accurate picking that keeps the AABB as a broad
/// phase and returns the nearest actual triangle hit. Both modes respect ``Node/isVisible``,
/// ``Node/isSelectable``, and ``MeshComponent/isSelectable``.
@MainActor
public enum ScenePicker {
    /// Picks the nearest selectable mesh under `screenPoint`, using the scene's active camera.
    ///
    /// - Parameter precision: AABB (``ScenePickPrecision/bounds``, default) or triangle-accurate
    ///   (``ScenePickPrecision/triangles``). The default is byte-identical to the historical behavior.
    public static func pick(
        in scene: Scene,
        screenPoint: Vector2,
        viewportSize: Vector2,
        precision: ScenePickPrecision = .bounds
    ) -> ScenePickResult? {
        guard let cameraNode = scene.activeCamera else { return nil }
        return pick(
            inRoot: scene.root,
            cameraNode: cameraNode,
            screenPoint: screenPoint,
            viewportSize: viewportSize,
            precision: precision
        )
    }

    /// Picks the nearest selectable mesh under `screenPoint` within `root`, using the given camera.
    ///
    /// - Parameter precision: AABB (``ScenePickPrecision/bounds``, default) or triangle-accurate
    ///   (``ScenePickPrecision/triangles``).
    public static func pick(
        inRoot root: Node,
        cameraNode: Node,
        screenPoint: Vector2,
        viewportSize: Vector2,
        precision: ScenePickPrecision = .bounds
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

        return pick(inRoot: root, ray: ray, precision: precision)
    }

    /// Returns the nearest selectable mesh in `root` that `ray` hits.
    ///
    /// In ``ScenePickPrecision/bounds`` mode this is the nearest mesh whose world bounds the ray
    /// intersects. In ``ScenePickPrecision/triangles`` mode the world bounds are a broad-phase reject
    /// and the result is the nearest mesh with an actual ray/triangle hit (a mesh whose AABB is hit
    /// but all triangles missed contributes no hit). The two modes can pick different nodes when a
    /// nearer mesh's AABB is hit but its triangles are not.
    ///
    /// - Performance: triangles mode is a linear scan over the accepted meshes' triangles on the CPU.
    ///   It suits interactive click picking; it is not intended for per-frame ray casts over dense
    ///   scenes. Release stress tests cover up to eight overlapping 524,288-triangle meshes on the
    ///   reference Mac; this is a measured click envelope, not a per-frame or universal device bound.
    public static func pick(
        inRoot root: Node,
        ray: Ray,
        precision: ScenePickPrecision = .bounds
    ) -> ScenePickResult? {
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
               let worldBounds = meshComponent.worldBounds,
               let boundsDistance = worldBounds.intersectionDistance(with: ray),
               boundsDistance >= 0 {
                switch precision {
                case .bounds:
                    if closest == nil || boundsDistance < (closest?.distance ?? .greatestFiniteMagnitude) {
                        closest = ScenePickResult(node: node, distance: boundsDistance, worldBounds: worldBounds)
                    }
                case .triangles:
                    // Skip meshes whose whole AABB is already farther than the best triangle hit.
                    if closest == nil || boundsDistance < (closest?.distance ?? .greatestFiniteMagnitude),
                       let hit = intersectTriangles(node: node, mesh: meshComponent.mesh, worldBounds: worldBounds, ray: ray),
                       closest == nil || hit.distance < (closest?.distance ?? .greatestFiniteMagnitude) {
                        closest = hit
                    }
                }
            }

            stack.append(contentsOf: node.children)
        }

        return closest
    }

    /// Returns the nearest triangle hit on `mesh` for `node`, or `nil` if the ray misses every
    /// triangle. The ray is inverse-transformed into the node's local space so node/parent transforms
    /// and (possibly non-uniform) scale are honored on the cheaper local triangles; the hit is then
    /// mapped back to world space for `distance`, `worldHitPoint`, and `hitNormal`.
    private static func intersectTriangles(
        node: Node,
        mesh: Mesh,
        worldBounds: AxisAlignedBoundingBox,
        ray: Ray
    ) -> ScenePickResult? {
        let vertices = mesh.deformedVertices
        guard vertices.count >= 3 else { return nil }

        let worldMatrix = node.worldMatrix
        let inverseWorld = worldMatrix.inverse

        // Transform the ray into local space. Under scale the transformed direction is not unit
        // length; normalize it and record the scale so the local hit distance maps back to world.
        let localOrigin = transformPoint(inverseWorld, ray.origin)
        let localDirectionRaw = transformDirection(inverseWorld, ray.direction)
        let localDirectionLength = localDirectionRaw.length()
        guard localDirectionLength > 1e-8 else { return nil }
        let localRay = Ray(origin: localOrigin, direction: localDirectionRaw)
        // world distance = local distance * (world length of one local unit along the ray)
        let worldPerLocalUnit = 1 / localDirectionLength

        var bestLocalDistance = Float.greatestFiniteMagnitude
        var bestHit: RayTriangleHit?
        var bestTriangleIndex = 0
        var bestV0 = Vector3.zero
        var bestV1 = Vector3.zero
        var bestV2 = Vector3.zero

        forEachTriangle(mesh: mesh) { triangleIndex, i0, i1, i2 in
            let v0 = vertices[i0].position
            let v1 = vertices[i1].position
            let v2 = vertices[i2].position
            guard let hit = RayTriangle.intersect(ray: localRay, v0: v0, v1: v1, v2: v2) else { return }
            if hit.distance < bestLocalDistance {
                bestLocalDistance = hit.distance
                bestHit = hit
                bestTriangleIndex = triangleIndex
                bestV0 = v0
                bestV1 = v1
                bestV2 = v2
            }
        }

        guard let hit = bestHit else { return nil }

        let localHitPoint = localRay.origin + localRay.direction * hit.distance
        let worldHitPoint = transformPoint(worldMatrix, localHitPoint)
        let worldDistance = bestLocalDistance * worldPerLocalUnit

        // Geometric normal from the local triangle, transformed by the world normal matrix and
        // oriented toward the ray (so front/back faces both yield a camera-facing normal).
        let localNormal = Vector3.cross(bestV1 - bestV0, bestV2 - bestV0)
        var worldNormal = transformNormal(node.worldNormalMatrix, localNormal).normalized()
        if Vector3.dot(worldNormal, ray.direction) > 0 {
            worldNormal = -worldNormal
        }

        return ScenePickResult(
            node: node,
            distance: worldDistance,
            worldBounds: worldBounds,
            worldHitPoint: worldHitPoint,
            localHitPoint: localHitPoint,
            triangleIndex: bestTriangleIndex,
            barycentric: Vector3(hit.w, hit.u, hit.v),
            hitNormal: worldNormal
        )
    }

    /// Iterates the mesh's triangles as vertex-index triples, supporting both indexed meshes and
    /// non-indexed meshes (sequential vertex triples). `triangleIndex` is the 0-based triangle number.
    private static func forEachTriangle(mesh: Mesh, _ body: (_ triangleIndex: Int, _ i0: Int, _ i1: Int, _ i2: Int) -> Void) {
        if mesh.indices.isEmpty {
            let triangleCount = mesh.vertices.count / 3
            for triangle in 0..<triangleCount {
                let base = triangle * 3
                body(triangle, base, base + 1, base + 2)
            }
        } else {
            let triangleCount = mesh.indices.count / 3
            for triangle in 0..<triangleCount {
                let base = triangle * 3
                body(
                    triangle,
                    Int(mesh.indices[base]),
                    Int(mesh.indices[base + 1]),
                    Int(mesh.indices[base + 2])
                )
            }
        }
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

    /// Transforms a point (w = 1) by `matrix`, performing the perspective divide.
    private static func transformPoint(_ matrix: Matrix4x4, _ point: Vector3) -> Vector3 {
        let result = matrix * Vector4(point.x, point.y, point.z, 1)
        if abs(result.w) > 1e-8 && result.w != 1 {
            return Vector3(result.x / result.w, result.y / result.w, result.z / result.w)
        }
        return Vector3(result.x, result.y, result.z)
    }

    /// Transforms a direction (w = 0) by `matrix`, without normalizing.
    private static func transformDirection(_ matrix: Matrix4x4, _ direction: Vector3) -> Vector3 {
        let result = matrix * Vector4(direction.x, direction.y, direction.z, 0)
        return Vector3(result.x, result.y, result.z)
    }

    /// Transforms a normal by the 3×3 world normal matrix (inverse-transpose of the world upper 3×3).
    private static func transformNormal(_ matrix: simd_float3x3, _ normal: Vector3) -> Vector3 {
        let result = matrix * SIMD3<Float>(normal.x, normal.y, normal.z)
        return Vector3(result.x, result.y, result.z)
    }
}

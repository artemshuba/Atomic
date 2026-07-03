import Foundation
import simd

/// Screen-space hit-testing for a ``HandleSet``, prioritizing handles over scene geometry.
///
/// Given a pointer position and the frame's view-projection + viewport, ``pick(in:at:)`` returns the
/// ``Handle/id`` of the handle under the cursor (or `nil`). A handle is hit when the cursor lands within
/// its constant on-screen radius of its projected position. This is the pure, unit-testable core of the
/// "handles win over the scene" pick priority: a host runs this **before** its scene ray-pick and only
/// falls through to the scene when it returns `nil`.
///
/// Projection uses ``ScreenSpaceProjector`` (Atomic's clip→pixel convention: origin top-left, y down),
/// so the caller must pass the same view-projection and viewport size its pointer coordinates use.
public enum HandlePicker {
    /// A handle hit: its id plus the pixel distance from the cursor to its projected center (for
    /// diagnostics/tie inspection).
    public struct Hit: Equatable {
        /// The picked handle's ``Handle/id``.
        public var id: Int
        /// Distance in pixels from the cursor to the handle's projected center.
        public var distanceInPixels: Float

        /// Creates a handle hit.
        public init(id: Int, distanceInPixels: Float) {
            self.id = id
            self.distanceInPixels = distanceInPixels
        }
    }

    /// The topmost handle under `point`, or `nil` if the cursor is over no handle.
    ///
    /// Picking honors draw order: among handles whose on-screen radius covers the cursor, the one
    /// **latest** in ``HandleSet/handles`` (drawn on top) wins, matching what the user sees. The hit
    /// radius is half the handle's ``Handle/screenSize`` plus a small slop so thin shapes stay grabbable.
    ///
    /// - Parameters:
    ///   - set: the registered handles (disabled or empty → always `nil`).
    ///   - point: pointer position in viewport pixel space (origin top-left).
    ///   - viewProjectionMatrix: the camera's `projection * view` (clip) transform.
    ///   - viewportSize: viewport size in the same pixel space as `point`.
    public static func pick(
        in set: HandleSet,
        at point: Vector2,
        viewProjectionMatrix: Matrix4x4,
        viewportSize: Vector2
    ) -> Hit? {
        guard set.isActive else { return nil }
        let width = Int(viewportSize.x.rounded())
        let height = Int(viewportSize.y.rounded())
        guard width > 0, height > 0 else { return nil }

        let projector = ScreenSpaceProjector(
            viewProjectionMatrix: viewProjectionMatrix,
            width: width,
            height: height
        )

        var best: Hit?
        // Iterate in draw order; a later handle covering the cursor overrides an earlier one (topmost
        // wins), even if the earlier one is nominally closer to center.
        for handle in set.handles {
            guard let projected = projector.project(handle.worldPosition) else { continue }
            let dx = projected.x - point.x
            let dy = projected.y - point.y
            let distance = (dx * dx + dy * dy).squareRoot()
            let radius = hitRadius(for: handle)
            if distance <= radius {
                best = Hit(id: handle.id, distanceInPixels: distance)
            }
        }
        return best
    }

    /// The pixel radius within which a click counts as hitting `handle` — half the on-screen size plus a
    /// few pixels of slop so thin arrows/rings stay grabbable.
    static func hitRadius(for handle: Handle) -> Float {
        handle.screenSize * 0.5 + 4
    }
}

/// Stateful driver that turns a pointer drag on a ``Handle`` into a constrained ``HandleDelta``.
///
/// The engine owns the geometry; the host owns the meaning. On drag begin the controller captures the
/// handle's anchor and constraint frame; on each change it solves the current cursor against the
/// constraint and returns the delta in the handle's own space (signed distance / plane point / signed
/// angle / free translation). It **never** interprets the delta.
///
/// This is a pure value type (no renderer/scene dependency): it constructs the pick ray itself from the
/// frame's inverse view-projection and camera position, exactly like ``ScenePicking/makeRay`` but
/// decoupled from a live camera so it can be unit-tested with plain matrices.
public struct HandleInteractionController: Equatable {
    /// Live per-drag state captured on begin.
    private struct DragSession: Equatable {
        var handleID: Int
        var constraint: HandleConstraint
        /// The handle's world anchor at drag start.
        var anchor: Vector3
        /// For `.alongAxis`: signed distance of the initial cursor solve along the axis (subtracted so
        /// the reported distance starts at 0).
        var startAlongAxis: Float
        /// For `.aroundAxis`: initial angle of the cursor about the axis (subtracted so the reported
        /// angle starts at 0).
        var startAngle: Float
        /// For `.free`: the view-facing plane normal captured at begin, so the point tracks stably.
        var freePlaneNormal: Vector3
    }

    private var session: DragSession?

    /// The id of the handle currently being dragged, or `nil` when idle.
    public var activeHandleID: Int? { session?.handleID }

    /// Whether a drag is in progress.
    public var isDragging: Bool { session != nil }

    /// Creates an idle controller.
    public init() {}

    /// Begins a drag on `handle`. Captures the constraint frame so subsequent ``update`` calls report a
    /// delta measured from this start. Returns the id (echoed for the host's `onHandleDragBegan`).
    ///
    /// - Parameters:
    ///   - handle: the handle the drag started on.
    ///   - point: pointer position in viewport pixels (origin top-left).
    ///   - viewProjectionMatrix: the frame's `projection * view` (clip) transform.
    ///   - cameraPosition: the camera's world position (the pick-ray origin).
    ///   - viewportSize: viewport size in the same pixel space as `point`.
    @discardableResult
    public mutating func begin(
        handle: Handle,
        at point: Vector2,
        viewProjectionMatrix: Matrix4x4,
        cameraPosition: Vector3,
        viewportSize: Vector2
    ) -> Int {
        let anchor = handle.worldPosition
        let ray = Self.ray(
            at: point,
            viewProjectionMatrix: viewProjectionMatrix,
            cameraPosition: cameraPosition,
            viewportSize: viewportSize
        )
        let viewNormal = Self.viewFacingNormal(cameraPosition: cameraPosition, anchor: anchor)

        var startAlongAxis: Float = 0
        var startAngle: Float = 0

        if let ray {
            switch handle.constraint {
            case .alongAxis(let axis):
                startAlongAxis = Self.solveAlongAxis(ray: ray, anchor: anchor, axis: axis) ?? 0
            case .aroundAxis(let axis):
                if let point = Self.solveOnPlane(ray: ray, planePoint: anchor, planeNormal: axis) {
                    startAngle = Self.angle(of: point, about: anchor, axis: axis) ?? 0
                }
            case .free, .onPlane:
                break
            }
        }

        session = DragSession(
            handleID: handle.id,
            constraint: handle.constraint,
            anchor: anchor,
            startAlongAxis: startAlongAxis,
            startAngle: startAngle,
            freePlaneNormal: viewNormal
        )
        return handle.id
    }

    /// Solves the current cursor against the active constraint and returns the geometric delta, or `nil`
    /// if no drag is active or the solve is degenerate (e.g. the ray parallels the constraint).
    ///
    /// - Parameters:
    ///   - point: pointer position in viewport pixels (origin top-left).
    ///   - viewProjectionMatrix: the frame's `projection * view` (clip) transform.
    ///   - cameraPosition: the camera's world position (the pick-ray origin).
    ///   - viewportSize: viewport size in the same pixel space as `point`.
    public mutating func update(
        at point: Vector2,
        viewProjectionMatrix: Matrix4x4,
        cameraPosition: Vector3,
        viewportSize: Vector2
    ) -> HandleDelta? {
        guard let session else { return nil }
        guard let ray = Self.ray(
            at: point,
            viewProjectionMatrix: viewProjectionMatrix,
            cameraPosition: cameraPosition,
            viewportSize: viewportSize
        ) else {
            return nil
        }

        switch session.constraint {
        case .alongAxis(let axis):
            guard let along = Self.solveAlongAxis(ray: ray, anchor: session.anchor, axis: axis) else {
                return nil
            }
            return .alongAxis(distance: along - session.startAlongAxis, axis: axis.normalized())

        case .onPlane(let normal):
            guard let world = Self.solveOnPlane(ray: ray, planePoint: session.anchor, planeNormal: normal) else {
                return nil
            }
            return .onPlane(point: world, normal: normal.normalized())

        case .aroundAxis(let axis):
            guard let world = Self.solveOnPlane(ray: ray, planePoint: session.anchor, planeNormal: axis),
                  let angle = Self.angle(of: world, about: session.anchor, axis: axis) else {
                return nil
            }
            let signed = Self.wrapAngle(angle - session.startAngle)
            return .aroundAxis(radians: signed, axis: axis.normalized())

        case .free:
            guard let world = Self.solveOnPlane(
                ray: ray,
                planePoint: session.anchor,
                planeNormal: session.freePlaneNormal
            ) else {
                return nil
            }
            return .free(translation: world - session.anchor)
        }
    }

    /// Ends the active drag (host's `onHandleDragEnded`). Returns the id that ended, or `nil` if idle.
    @discardableResult
    public mutating func end() -> Int? {
        defer { session = nil }
        return session?.handleID
    }

    /// Cancels the active drag without a final delta (host's `onHandleDragCancelled`, e.g. Escape).
    /// Returns the id that was cancelled, or `nil` if idle.
    @discardableResult
    public mutating func cancel() -> Int? {
        defer { session = nil }
        return session?.handleID
    }

    // MARK: - Pure geometry (static, unit-testable)

    /// A world-space pick ray from the camera through a viewport pixel, using the same inverse-VP
    /// unproject as ``ScenePicking/makeRay`` but taking plain matrices (no live camera) so it is testable.
    static func ray(
        at point: Vector2,
        viewProjectionMatrix: Matrix4x4,
        cameraPosition: Vector3,
        viewportSize: Vector2
    ) -> Ray? {
        guard viewportSize.x > 0, viewportSize.y > 0 else { return nil }
        let ndcX = (point.x / viewportSize.x) * 2 - 1
        let ndcY = 1 - (point.y / viewportSize.y) * 2
        let inverse = viewProjectionMatrix.inverse
        guard let near = unproject(Vector4(ndcX, ndcY, 0, 1), using: inverse),
              let far = unproject(Vector4(ndcX, ndcY, 1, 1), using: inverse) else {
            return nil
        }
        let direction = far - near
        guard direction.length() > 1e-6 else { return nil }
        return Ray(origin: cameraPosition, direction: direction)
    }

    private static func unproject(_ point: Vector4, using inverse: Matrix4x4) -> Vector3? {
        let world = inverse * point
        guard abs(world.w) > 1e-6 else { return nil }
        return Vector3(world.x / world.w, world.y / world.w, world.z / world.w)
    }

    /// The signed distance along `axis` (through `anchor`) of the point on the axis nearest to `ray`.
    ///
    /// Reduces the drag to 1-DOF motion on a line: the shared perpendicular between the axis and the
    /// pick ray gives the axis parameter that reads as the cursor's projection onto the axis. `nil` when
    /// the ray is parallel to the axis (no unique nearest point).
    static func solveAlongAxis(ray: Ray, anchor: Vector3, axis rawAxis: Vector3) -> Float? {
        let axis = rawAxis.normalized()
        guard axis.length() > 1e-6 else { return nil }
        let d = ray.direction
        // Closest-point-between-two-lines (Ericson, Real-Time Collision Detection): the axis line is
        // `anchor + s·axis`, the ray is `origin + t·d`. `w0` runs from the ray point to the axis point.
        let w0 = anchor - ray.origin
        let a = Vector3.dot(axis, axis) // == 1
        let b = Vector3.dot(axis, d)
        let c = Vector3.dot(d, d)
        let dd = Vector3.dot(axis, w0)
        let e = Vector3.dot(d, w0)
        let denom = a * c - b * b
        guard abs(denom) > 1e-6 else { return nil } // ray parallel to axis
        // s = signed parameter along `axis` of the closest point between the two lines.
        return (b * e - c * dd) / denom
    }

    /// The world point where `ray` meets the plane through `planePoint` with `planeNormal`, or `nil`
    /// when the ray is parallel to the plane.
    static func solveOnPlane(ray: Ray, planePoint: Vector3, planeNormal rawNormal: Vector3) -> Vector3? {
        let normal = rawNormal.normalized()
        guard normal.length() > 1e-6 else { return nil }
        let denom = Vector3.dot(normal, ray.direction)
        guard abs(denom) > 1e-6 else { return nil }
        let t = Vector3.dot(planePoint - ray.origin, normal) / denom
        guard t.isFinite else { return nil }
        return ray.origin + ray.direction * t
    }

    /// The angle (radians) of `point` about `center` measured in the plane whose normal is `axis`,
    /// relative to a stable in-plane reference basis. `nil` when `point` is on the axis (no direction).
    static func angle(of point: Vector3, about center: Vector3, axis rawAxis: Vector3) -> Float? {
        let axis = rawAxis.normalized()
        guard axis.length() > 1e-6 else { return nil }
        let (u, v) = planeBasis(for: axis)
        let radial = point - center
        let x = Vector3.dot(radial, u)
        let y = Vector3.dot(radial, v)
        guard (x * x + y * y).squareRoot() > 1e-6 else { return nil }
        return atan2(y, x)
    }

    /// A right-handed in-plane basis `(u, v)` for the plane with the given `axis` normal, chosen
    /// deterministically so repeated calls on one drag share the same reference direction.
    static func planeBasis(for axis: Vector3) -> (u: Vector3, v: Vector3) {
        // Pick the world axis least aligned with `axis` to avoid a degenerate cross product.
        let reference: Vector3
        if abs(axis.x) <= abs(axis.y) && abs(axis.x) <= abs(axis.z) {
            reference = Vector3(1, 0, 0)
        } else if abs(axis.y) <= abs(axis.z) {
            reference = Vector3(0, 1, 0)
        } else {
            reference = Vector3(0, 0, 1)
        }
        let u = Vector3.cross(reference, axis).normalized()
        let v = Vector3.cross(axis, u).normalized()
        return (u, v)
    }

    /// The view-facing plane normal through `anchor` (the direction from anchor to camera), used to
    /// solve `.free` drags on a plane that always faces the viewer.
    static func viewFacingNormal(cameraPosition: Vector3, anchor: Vector3) -> Vector3 {
        let toCamera = cameraPosition - anchor
        guard toCamera.length() > 1e-6 else { return Vector3(0, 0, 1) }
        return toCamera.normalized()
    }

    /// Wraps a signed angle delta into `(-π, π]` so a rotation crossing the ±π seam reports a small
    /// signed step rather than a full-turn jump.
    static func wrapAngle(_ angle: Float) -> Float {
        var a = angle
        let twoPi = Float.pi * 2
        while a > Float.pi { a -= twoPi }
        while a <= -Float.pi { a += twoPi }
        return a
    }
}

import Foundation

/// How dragging maps to panning the orbit target.
public enum OrbitCameraPanMode: Sendable, Equatable {
    /// Pan within the camera's view plane (up/right relative to the screen).
    case screenPlane
    /// Pan across the world ground (XZ) plane.
    case groundPlane
}

/// A turntable (orbit) camera model: spherical coordinates (``yaw``/``pitch``/``distance``) around a
/// ``target``, with clamped ranges and input sensitivities. A pure value type — apply
/// ``cameraPosition`` to a camera node; it does no per-frame work itself.
public struct OrbitCameraRig: Sendable {
    /// The point the camera orbits and looks at.
    public var target: Vector3
    /// Distance from ``target`` to the camera (clamped to `minDistance...maxDistance`).
    public var distance: Float
    /// Horizontal orbit angle in radians.
    public var yaw: Float
    /// Vertical orbit angle in radians (clamped to `minPitch...maxPitch`).
    public var pitch: Float
    /// Minimum allowed camera distance from ``target``.
    public var minDistance: Float
    /// Maximum allowed camera distance from ``target``.
    public var maxDistance: Float
    /// Minimum allowed pitch in radians.
    public var minPitch: Float
    /// Maximum allowed pitch in radians.
    public var maxPitch: Float
    /// Pixels-to-radians scale used by ``orbit(mouseDelta:)``.
    public var orbitSensitivity: Float
    /// Pixels-to-world scale used by ``pan(mouseDelta:mode:)``.
    public var panSensitivity: Float
    /// Scroll-to-distance scale used by ``zoom(scrollDelta:)``.
    public var zoomSensitivity: Float

    /// Creates an orbit rig from spherical orbit parameters.
    public init(
        target: Vector3 = .zero,
        distance: Float = 5,
        yaw: Float = 0,
        pitch: Float = 0,
        minDistance: Float = 0.5,
        maxDistance: Float = 100,
        minPitch: Float = -.pi * 0.48,
        maxPitch: Float = .pi * 0.48,
        orbitSensitivity: Float = 0.006,
        panSensitivity: Float = 0.0018,
        zoomSensitivity: Float = 0.04
    ) {
        self.target = target
        self.distance = distance
        self.yaw = yaw
        self.pitch = pitch
        self.minDistance = minDistance
        self.maxDistance = maxDistance
        self.minPitch = minPitch
        self.maxPitch = maxPitch
        self.orbitSensitivity = orbitSensitivity
        self.panSensitivity = panSensitivity
        self.zoomSensitivity = zoomSensitivity
        sanitize()
    }

    /// Creates an orbit rig from a camera position and target.
    public init(
        cameraPosition: Vector3,
        target: Vector3,
        minDistance: Float = 0.5,
        maxDistance: Float = 100,
        minPitch: Float = -.pi * 0.48,
        maxPitch: Float = .pi * 0.48,
        orbitSensitivity: Float = 0.006,
        panSensitivity: Float = 0.0018,
        zoomSensitivity: Float = 0.04
    ) {
        let offset = cameraPosition - target
        let distance = max(offset.length(), minDistance)
        let horizontal = max(sqrt(offset.x * offset.x + offset.z * offset.z), 0.0001)

        self.init(
            target: target,
            distance: distance,
            yaw: atan2(offset.x, offset.z),
            pitch: atan2(offset.y, horizontal),
            minDistance: minDistance,
            maxDistance: maxDistance,
            minPitch: minPitch,
            maxPitch: maxPitch,
            orbitSensitivity: orbitSensitivity,
            panSensitivity: panSensitivity,
            zoomSensitivity: zoomSensitivity
        )
    }

    /// The world-space camera position implied by the current orbit angles and distance.
    public var cameraPosition: Vector3 {
        let clampedPitch = clamped(pitch, minPitch, maxPitch)
        let horizontal = cos(clampedPitch) * distance
        return Vector3(
            target.x + sin(yaw) * horizontal,
            target.y + sin(clampedPitch) * distance,
            target.z + cos(yaw) * horizontal
        )
    }

    /// Rotates the orbit by a mouse drag delta (pixels), scaled by ``orbitSensitivity``.
    public mutating func orbit(mouseDelta: Vector2) {
        yaw -= mouseDelta.x * orbitSensitivity
        pitch += mouseDelta.y * orbitSensitivity
        sanitize()
    }

    /// Moves ``target`` by a mouse drag delta (pixels), scaled by distance and ``panSensitivity``.
    public mutating func pan(mouseDelta: Vector2, mode: OrbitCameraPanMode = .screenPlane) {
        let amount = distance * panSensitivity
        let right = Vector3(cos(yaw), 0, -sin(yaw)).normalized()
        switch mode {
        case .screenPlane:
            let up = Vector3(0, 1, 0)
            target = target - right * (mouseDelta.x * amount) + up * (mouseDelta.y * amount)
        case .groundPlane:
            let forward = Vector3(sin(yaw), 0, cos(yaw)).normalized()
            target = target - right * (mouseDelta.x * amount) - forward * (mouseDelta.y * amount)
        }
    }

    /// Zooms by a scroll delta, scaling ``distance`` by ``zoomSensitivity`` (clamped).
    public mutating func zoom(scrollDelta: Float) {
        guard scrollDelta != 0 else { return }
        let factor = 1 - scrollDelta * zoomSensitivity
        distance *= max(0.1, factor)
        sanitize()
    }

    /// Re-clamps distance/pitch (and orders the distance bounds) into valid ranges.
    public mutating func sanitize() {
        if maxDistance < minDistance {
            maxDistance = minDistance
        }
        distance = clamped(distance, minDistance, maxDistance)
        pitch = clamped(pitch, minPitch, maxPitch)
    }
}

/// Inertial-motion tuning for an orbit-camera controller: how quickly orbit/pan/zoom velocity decays
/// after the drag ends, and the velocity thresholds below which motion snaps to a stop.
public struct OrbitCameraMotionSettings: Sendable, Equatable {
    /// When `false`, motion stops immediately on release (no glide).
    public var isEnabled: Bool
    /// Exponential deceleration applied to orbit velocity.
    public var orbitDeceleration: Float
    /// Exponential deceleration applied to pan velocity.
    public var panDeceleration: Float
    /// Exponential deceleration applied to zoom easing.
    public var zoomDeceleration: Float
    /// Orbit velocity threshold below which orbit momentum stops.
    public var minimumOrbitVelocity: Float
    /// Pan velocity threshold below which pan momentum stops.
    public var minimumPanVelocity: Float
    /// Zoom distance threshold below which zoom easing snaps to the target.
    public var minimumZoomVelocity: Float

    /// Creates orbit camera motion settings.
    public init(
        isEnabled: Bool = true,
        orbitDeceleration: Float = 10,
        panDeceleration: Float = 12,
        zoomDeceleration: Float = 14,
        minimumOrbitVelocity: Float = 0.02,
        minimumPanVelocity: Float = 0.02,
        minimumZoomVelocity: Float = 0.01
    ) {
        self.isEnabled = isEnabled
        self.orbitDeceleration = orbitDeceleration
        self.panDeceleration = panDeceleration
        self.zoomDeceleration = zoomDeceleration
        self.minimumOrbitVelocity = minimumOrbitVelocity
        self.minimumPanVelocity = minimumPanVelocity
        self.minimumZoomVelocity = minimumZoomVelocity
    }

    /// Default inertial camera motion.
    public static let native = OrbitCameraMotionSettings()
    /// Reduced-motion settings with all inertia disabled.
    public static let reduced = OrbitCameraMotionSettings(isEnabled: false)
}

/// A ``Component`` that drives its node as an orbit camera: each ``update(deltaTime:)`` reads
/// ``Input`` (mouse/scroll/modifiers), applies orbit/pan/zoom to the ``rig`` with inertia per
/// ``motionSettings``, animates focus changes, and writes the result to the node's transform.
@MainActor
public final class OrbitCameraControllerComponent: Component {
    /// Node this component is attached to.
    public weak var node: Node?
    /// The underlying orbit model this controller drives.
    public var rig: OrbitCameraRig
    /// Inertia/glide tuning applied after a drag ends.
    public var motionSettings: OrbitCameraMotionSettings

    /// Require a left-mouse drag to orbit.
    public var orbitRequiresLeftMouse: Bool
    /// Optional modifier key that must be held to orbit.
    public var orbitRequiredModifier: InputModifier?
    /// Require a right-mouse drag to pan.
    public var panRequiresRightMouse: Bool
    /// Allow Shift + left-drag as an alternate pan gesture.
    public var panCanUseShiftLeftMouse: Bool
    /// Plane used by right-drag panning (and Shift + left-drag unless ``shiftLeftPanMode`` overrides it).
    public var panMode: OrbitCameraPanMode
    /// Plane used specifically by the Shift + left-drag pan gesture. Defaults to ``panMode`` so behavior
    /// is unchanged unless a host sets it. Hosts set `.groundPlane` to make Shift-drag pull the view
    /// across the ground (world XZ — forward/back + strafe) while right-drag keeps `.screenPlane`
    /// world-up (height) panning, so both movements remain available on distinct gestures.
    public var shiftLeftPanMode: OrbitCameraPanMode
    /// When true, scroll zoom dollies toward the world point under the cursor (and keeps advancing the
    /// pivot past the minimum distance — fly-through) instead of always dollying toward the pivot. Needs
    /// the node to carry a `CameraComponent`; falls back to pivot-dolly when the cursor ray is unavailable.
    public var zoomToCursor: Bool
    /// Default duration (seconds) for animated ``focus(on:animated:duration:)``.
    public var focusAnimationDuration: Float

    private var orbitVelocity: Vector2 = .zero
    private var panVelocity: Vector2 = .zero
    /// The pan plane of the gesture that produced the current ``panVelocity``, so inertial glide
    /// continues in the same plane the drag used (ground vs screen).
    private var panMomentumMode: OrbitCameraPanMode = .screenPlane
    private var zoomTargetDistance: Float?
    private var focusAnimation: OrbitCameraFocusAnimation?

    /// Creates an orbit camera controller from an existing rig.
    public init(
        rig: OrbitCameraRig,
        motionSettings: OrbitCameraMotionSettings = .native,
        orbitRequiresLeftMouse: Bool = true,
        orbitRequiredModifier: InputModifier? = nil,
        panRequiresRightMouse: Bool = true,
        panCanUseShiftLeftMouse: Bool = true,
        panMode: OrbitCameraPanMode = .screenPlane,
        shiftLeftPanMode: OrbitCameraPanMode? = nil,
        zoomToCursor: Bool = false,
        focusAnimationDuration: Float = 0.3
    ) {
        self.rig = rig
        self.motionSettings = motionSettings
        self.orbitRequiresLeftMouse = orbitRequiresLeftMouse
        self.orbitRequiredModifier = orbitRequiredModifier
        self.panRequiresRightMouse = panRequiresRightMouse
        self.panCanUseShiftLeftMouse = panCanUseShiftLeftMouse
        self.panMode = panMode
        self.shiftLeftPanMode = shiftLeftPanMode ?? panMode
        self.zoomToCursor = zoomToCursor
        self.focusAnimationDuration = focusAnimationDuration
    }

    /// Creates an orbit camera controller from a camera position and target.
    public convenience init(
        cameraPosition: Vector3,
        target: Vector3,
        minDistance: Float = 0.5,
        maxDistance: Float = 100
    ) {
        self.init(
            rig: OrbitCameraRig(
                cameraPosition: cameraPosition,
                target: target,
                minDistance: minDistance,
                maxDistance: maxDistance
            )
        )
    }

    /// Per-frame update: reads input, applies orbit/pan/zoom + inertia + focus animation, and
    /// writes the resulting transform to the node. Called by the scene's update loop.
    public func update(deltaTime: Float) {
        let input = Input.shared
        let mouseDelta = input.getMouseDelta()
        let scrollDelta = input.getScrollDelta()
        let simulationDeltaTime = normalizedDeltaTime(deltaTime)
        let shiftPressed = input.isKeyPressed(KeyCode.shift)
        let canPanWithLeftMouse = panCanUseShiftLeftMouse && input.isLeftMouseButtonPressed && shiftPressed
        let isPanning = (panRequiresRightMouse && input.isRightMouseButtonPressed) || canPanWithLeftMouse
        let canOrbit = orbitRequiredModifier.map(input.isModifierPressed) ?? true
        let isOrbiting = orbitRequiresLeftMouse && input.isLeftMouseButtonPressed && !isPanning && canOrbit

        if isPanning {
            focusAnimation = nil
            // The Shift + left-drag gesture pans in `shiftLeftPanMode` (e.g. `.groundPlane` for a
            // grab-the-ground pull); right-drag panning stays on `panMode` (e.g. `.screenPlane` height).
            let gestureMode: OrbitCameraPanMode = canPanWithLeftMouse ? shiftLeftPanMode : panMode
            rig.pan(mouseDelta: mouseDelta, mode: gestureMode)
            panMomentumMode = gestureMode
            panVelocity = velocity(from: mouseDelta, deltaTime: simulationDeltaTime)
            orbitVelocity = .zero
        } else if isOrbiting {
            focusAnimation = nil
            rig.orbit(mouseDelta: mouseDelta)
            orbitVelocity = velocity(from: mouseDelta, deltaTime: simulationDeltaTime)
            panVelocity = .zero
        } else {
            applyMomentum(deltaTime: simulationDeltaTime)
            applyFocusAnimation(deltaTime: simulationDeltaTime)
        }

        if scrollDelta != 0 {
            focusAnimation = nil
            applyScroll(scrollDelta, deltaTime: simulationDeltaTime)
        } else {
            applyZoomAnimation(deltaTime: simulationDeltaTime)
        }

        // Shift + scroll: screen-plane pan (x = strafe along camera-right, y = height along world-up), the
        // same math as a right-drag pan, so it reads as sliding the view sideways and up/down.
        let shiftScrollPan = input.getShiftScrollPan()
        if shiftScrollPan != .zero {
            focusAnimation = nil
            rig.pan(mouseDelta: shiftScrollPan, mode: .screenPlane)
        }

        applyRigToNode()

        if mouseDelta != .zero || scrollDelta != 0 || isOrbiting || isPanning || hasMomentum {
            AtomicInputDiagnostics.log(
                "cameraUpdate dt=\(deltaTime) mouseDelta=(\(mouseDelta.x), \(mouseDelta.y)) scroll=\(scrollDelta) orbitVelocity=(\(orbitVelocity.x), \(orbitVelocity.y)) panVelocity=(\(panVelocity.x), \(panVelocity.y)) zoomTarget=\(zoomTargetDistance ?? -1) left=\(input.isLeftMouseButtonPressed) right=\(input.isRightMouseButtonPressed) orbit=\(isOrbiting) pan=\(isPanning) yaw=\(rig.yaw) pitch=\(rig.pitch) distance=\(rig.distance)"
            )
        }
    }

    /// Recenters the orbit on `target`, optionally easing over `duration` (defaults to
    /// ``focusAnimationDuration``). Distance is preserved. Cancels any in-flight momentum first.
    public func focus(on target: Vector3, animated: Bool = false, duration: Float? = nil) {
        focus(on: target, distance: rig.distance, animated: animated, duration: duration)
    }

    /// Recenters the orbit on `target` AND sets the orbit `distance` (clamped), optionally easing both.
    /// Used by "frame selected" to both center on an object and back off to a distance that fits it.
    public func focus(on target: Vector3, distance: Float, animated: Bool = false, duration: Float? = nil) {
        resetMotion()
        let clampedDistance = clamped(distance, rig.minDistance, rig.maxDistance)
        let resolvedDuration = duration ?? focusAnimationDuration
        guard animated, motionSettings.isEnabled, resolvedDuration > 0 else {
            rig.target = target
            rig.distance = clampedDistance
            rig.sanitize()
            applyRigToNode()
            return
        }

        focusAnimation = OrbitCameraFocusAnimation(
            startTarget: rig.target,
            target: target,
            startDistance: rig.distance,
            targetDistance: clampedDistance,
            elapsed: 0,
            duration: resolvedDuration
        )
    }

    /// Frames a bounding sphere (`center`, `radius`) in the view: recenters on it and backs off to a
    /// distance that fits it into the camera's vertical field of view (with `margin` headroom). Reads
    /// the field of view from the node's `CameraComponent`, falling back to a 60° default. This is the
    /// "frame selected" (F) action.
    public func frame(center: Vector3, radius: Float, margin: Float = 1.4, animated: Bool = false) {
        let fovY = node?.getComponent(CameraComponent.self)?.fieldOfViewYRadians ?? (60 * .pi / 180)
        let halfFov = clamped(fovY * 0.5, 0.05, .pi / 2 - 0.01)
        let safeRadius = max(radius, 0.01)
        // Distance for a sphere of `safeRadius` to subtend `fovY`: r / sin(halfFov). Margin adds headroom.
        let fitDistance = safeRadius / sin(halfFov) * max(margin, 1)
        focus(on: center, distance: fitDistance, animated: animated)
    }

    /// Moves the orbit pivot to `target` **without moving the camera**: the camera keeps its exact world
    /// position, and yaw/pitch/distance are recomputed so the rig now orbits and zooms around `target`.
    /// Unlike ``focus(on:)`` (which slides the camera to keep distance), this changes nothing on screen —
    /// it just re-homes the invisible orbit center. Hosts call it on selection so a later drag orbits
    /// around the selected object. Cancels in-flight motion. A pivot coincident with the camera is ignored.
    public func recenterPivot(on target: Vector3) {
        let camera = rig.cameraPosition
        let offset = camera - target
        let distance = offset.length()
        guard distance > 0.0001 else { return }
        resetMotion()
        let horizontal = max(sqrt(offset.x * offset.x + offset.z * offset.z), 0.0001)
        rig.target = target
        rig.distance = distance
        rig.yaw = atan2(offset.x, offset.z)
        rig.pitch = atan2(offset.y, horizontal)
        rig.sanitize()
        applyRigToNode()
    }

    /// Cancels all in-flight motion (orbit/pan momentum, zoom easing, focus animation).
    public func resetMotion() {
        orbitVelocity = .zero
        panVelocity = .zero
        zoomTargetDistance = nil
        focusAnimation = nil
    }

    /// Repositions the rig so the camera sits at `position` looking along `forward`, keeping the
    /// current orbit distance plus all limits and sensitivities, and applies the pose to the node
    /// immediately. Cancels in-flight momentum, zoom easing, and focus animation. Hosts use this to
    /// hand the rig a pose authored elsewhere — e.g. another camera the view was looking through —
    /// so the next drag continues from that view. A degenerate (near-zero) `forward` is ignored.
    /// Note the pitch clamp still applies: a `forward` steeper than `minPitch`/`maxPitch` lands on
    /// the nearest allowed pitch.
    public func adoptPose(position: Vector3, forward: Vector3) {
        let length = forward.length()
        guard length > 0.0001 else { return }
        resetMotion()
        let direction = forward * (1 / length)
        rig.target = position + direction * rig.distance
        let offset = position - rig.target
        let horizontal = max(sqrt(offset.x * offset.x + offset.z * offset.z), 0.0001)
        rig.yaw = atan2(offset.x, offset.z)
        rig.pitch = atan2(offset.y, horizontal)
        rig.sanitize()
        applyRigToNode()
    }

    /// Orbits immediately by a screen-space delta (no inertia), e.g. from a keyboard/button nudge.
    public func orbit(byScreenDelta delta: Vector2) {
        guard delta != .zero else { return }
        resetMotion()
        rig.orbit(mouseDelta: delta)
        applyRigToNode()
    }

    /// Orbits immediately by explicit yaw/pitch angles in radians (no inertia).
    public func orbit(yawRadians: Float, pitchRadians: Float = 0) {
        guard yawRadians != 0 || pitchRadians != 0 else { return }
        resetMotion()
        rig.yaw += yawRadians
        rig.pitch += pitchRadians
        rig.sanitize()
        applyRigToNode()
    }

    /// Pans immediately by a screen-space delta (no inertia).
    public func pan(byScreenDelta delta: Vector2, mode: OrbitCameraPanMode? = nil) {
        guard delta != .zero else { return }
        resetMotion()
        rig.pan(mouseDelta: delta, mode: mode ?? panMode)
        applyRigToNode()
    }

    /// Zooms toward a target distance by a magnification amount (e.g. a trackpad pinch), eased over
    /// subsequent frames.
    public func zoom(byMagnification magnification: Float) {
        guard magnification != 0 else { return }
        focusAnimation = nil
        let currentTarget = zoomTargetDistance ?? rig.distance
        let factor = max(0.1, 1 - magnification)
        zoomTargetDistance = clamped(currentTarget * factor, rig.minDistance, rig.maxDistance)
    }

    private func applyRigToNode() {
        guard let node else { return }
        node.position = rig.cameraPosition
        node.lookAt(target: rig.target)
    }

    private var hasMomentum: Bool {
        orbitVelocity != .zero || panVelocity != .zero || zoomTargetDistance != nil || focusAnimation != nil
    }

    private func applyMomentum(deltaTime: Float) {
        guard motionSettings.isEnabled else {
            resetMotion()
            return
        }

        if orbitVelocity.length() > motionSettings.minimumOrbitVelocity {
            rig.orbit(mouseDelta: orbitVelocity * deltaTime)
            orbitVelocity = damped(orbitVelocity, deceleration: motionSettings.orbitDeceleration, deltaTime: deltaTime)
        } else {
            orbitVelocity = .zero
        }

        if panVelocity.length() > motionSettings.minimumPanVelocity {
            rig.pan(mouseDelta: panVelocity * deltaTime, mode: panMomentumMode)
            panVelocity = damped(panVelocity, deceleration: motionSettings.panDeceleration, deltaTime: deltaTime)
        } else {
            panVelocity = .zero
        }
    }

    private func applyFocusAnimation(deltaTime: Float) {
        guard var animation = focusAnimation else { return }
        animation.elapsed += deltaTime
        let t = min(max(animation.elapsed / animation.duration, 0), 1)
        let eased = t * t * (3 - 2 * t)
        rig.target = animation.startTarget + (animation.target - animation.startTarget) * eased
        rig.distance = animation.startDistance + (animation.targetDistance - animation.startDistance) * eased
        if t >= 1 {
            rig.target = animation.target
            rig.distance = animation.targetDistance
            focusAnimation = nil
        } else {
            focusAnimation = animation
        }
        rig.sanitize()
    }

    private func applyScroll(_ scrollDelta: Float, deltaTime: Float) {
        if zoomToCursor {
            applyCursorZoom(scrollDelta)
            return
        }

        guard motionSettings.isEnabled else {
            rig.zoom(scrollDelta: scrollDelta)
            zoomTargetDistance = nil
            return
        }

        let currentTarget = zoomTargetDistance ?? rig.distance
        zoomTargetDistance = zoomedDistance(from: currentTarget, scrollDelta: scrollDelta)
        applyZoomAnimation(deltaTime: deltaTime)
    }

    /// Immediate, coherent zoom toward the cursor. Distance and pivot move together in a single step (no
    /// easing), so the two never fight — that fight was the "wave" where the eased distance chased the
    /// pivot after it had already slid sideways. Only zoom-IN slides the pivot toward the cursor (and keeps
    /// advancing past the near limit — fly-through); zoom-OUT is a plain dolly straight back from the
    /// current pivot (no cursor slide), which reads as pulling away from what you're looking at.
    private func applyCursorZoom(_ scrollDelta: Float) {
        zoomTargetDistance = nil
        let factor = max(0.1, 1 - scrollDelta * rig.zoomSensitivity)
        let zoomingIn = factor < 1
        if zoomingIn, let focus = cursorFocusPoint() {
            rig.target = rig.target + (focus - rig.target) * (1 - factor)
        }
        rig.distance = clamped(rig.distance * factor, rig.minDistance, rig.maxDistance)
        rig.sanitize()
    }

    /// The world point under the cursor at pivot depth: the origin of the cursor ray plus its direction
    /// scaled by the current orbit distance. `nil` when the node has no `CameraComponent` or the viewport
    /// is degenerate. Uses the same unprojection as click-picking, so zoom aligns with selection.
    private func cursorFocusPoint() -> Vector3? {
        guard let node, let camera = node.getComponent(CameraComponent.self) else { return nil }
        let cursor = Input.shared.mousePosition
        let viewport = Input.shared.viewportSize
        guard let ray = ScenePicker.makeRay(
            cameraNode: node,
            camera: camera,
            screenPoint: cursor,
            viewportSize: viewport
        ) else { return nil }
        return ray.origin + ray.direction * rig.distance
    }

    private func applyZoomAnimation(deltaTime: Float) {
        guard motionSettings.isEnabled else {
            zoomTargetDistance = nil
            return
        }
        guard let zoomTargetDistance else { return }

        let distanceDelta = zoomTargetDistance - rig.distance
        if abs(distanceDelta) > motionSettings.minimumZoomVelocity {
            let response = 1 - dampingFactor(
                deceleration: motionSettings.zoomDeceleration,
                deltaTime: deltaTime
            )
            rig.distance += distanceDelta * response
            rig.sanitize()
        } else {
            rig.distance = zoomTargetDistance
            rig.sanitize()
            self.zoomTargetDistance = nil
        }
    }

    private func velocity(from delta: Vector2, deltaTime: Float) -> Vector2 {
        guard motionSettings.isEnabled, delta != .zero else { return .zero }
        return delta / deltaTime
    }

    private func zoomedDistance(from distance: Float, scrollDelta: Float) -> Float {
        let factor = max(0.1, 1 - scrollDelta * rig.zoomSensitivity)
        return clamped(distance * factor, rig.minDistance, rig.maxDistance)
    }
}

private func clamped(_ value: Float, _ minimum: Float, _ maximum: Float) -> Float {
    min(max(value, minimum), maximum)
}

private func normalizedDeltaTime(_ deltaTime: Float) -> Float {
    min(max(deltaTime, 1.0 / 240.0), 1.0 / 30.0)
}

private func damped(_ velocity: Vector2, deceleration: Float, deltaTime: Float) -> Vector2 {
    velocity * dampingFactor(deceleration: deceleration, deltaTime: deltaTime)
}

private func dampingFactor(deceleration: Float, deltaTime: Float) -> Float {
    exp(-max(0, deceleration) * deltaTime)
}

private struct OrbitCameraFocusAnimation: Sendable, Equatable {
    var startTarget: Vector3
    var target: Vector3
    var startDistance: Float
    var targetDistance: Float
    var elapsed: Float
    var duration: Float
}

import Foundation

public struct OrbitCameraRig: Sendable {
    public var target: Vector3
    public var distance: Float
    public var yaw: Float
    public var pitch: Float
    public var minDistance: Float
    public var maxDistance: Float
    public var minPitch: Float
    public var maxPitch: Float
    public var orbitSensitivity: Float
    public var panSensitivity: Float
    public var zoomSensitivity: Float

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

    public var cameraPosition: Vector3 {
        let clampedPitch = clamped(pitch, minPitch, maxPitch)
        let horizontal = cos(clampedPitch) * distance
        return Vector3(
            target.x + sin(yaw) * horizontal,
            target.y + sin(clampedPitch) * distance,
            target.z + cos(yaw) * horizontal
        )
    }

    public mutating func orbit(mouseDelta: Vector2) {
        yaw -= mouseDelta.x * orbitSensitivity
        pitch += mouseDelta.y * orbitSensitivity
        sanitize()
    }

    public mutating func pan(mouseDelta: Vector2) {
        let amount = distance * panSensitivity
        let right = Vector3(cos(yaw), 0, -sin(yaw)).normalized()
        let up = Vector3(0, 1, 0)
        target = target - right * (mouseDelta.x * amount) + up * (mouseDelta.y * amount)
    }

    public mutating func zoom(scrollDelta: Float) {
        guard scrollDelta != 0 else { return }
        let factor = 1 - scrollDelta * zoomSensitivity
        distance *= max(0.1, factor)
        sanitize()
    }

    public mutating func sanitize() {
        if maxDistance < minDistance {
            maxDistance = minDistance
        }
        distance = clamped(distance, minDistance, maxDistance)
        pitch = clamped(pitch, minPitch, maxPitch)
    }
}

public struct OrbitCameraMotionSettings: Sendable, Equatable {
    public var isEnabled: Bool
    public var orbitDeceleration: Float
    public var panDeceleration: Float
    public var zoomDeceleration: Float
    public var minimumOrbitVelocity: Float
    public var minimumPanVelocity: Float
    public var minimumZoomVelocity: Float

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

    public static let native = OrbitCameraMotionSettings()
    public static let reduced = OrbitCameraMotionSettings(isEnabled: false)
}

@MainActor
public final class OrbitCameraControllerComponent: Component {
    public weak var node: Node?
    public var rig: OrbitCameraRig
    public var motionSettings: OrbitCameraMotionSettings

    public var orbitRequiresLeftMouse: Bool
    public var panRequiresRightMouse: Bool
    public var panCanUseShiftLeftMouse: Bool

    private var orbitVelocity: Vector2 = .zero
    private var panVelocity: Vector2 = .zero
    private var zoomTargetDistance: Float?

    public init(
        rig: OrbitCameraRig,
        motionSettings: OrbitCameraMotionSettings = .native,
        orbitRequiresLeftMouse: Bool = true,
        panRequiresRightMouse: Bool = true,
        panCanUseShiftLeftMouse: Bool = true
    ) {
        self.rig = rig
        self.motionSettings = motionSettings
        self.orbitRequiresLeftMouse = orbitRequiresLeftMouse
        self.panRequiresRightMouse = panRequiresRightMouse
        self.panCanUseShiftLeftMouse = panCanUseShiftLeftMouse
    }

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

    public func update(deltaTime: Float) {
        let input = Input.shared
        let mouseDelta = input.getMouseDelta()
        let scrollDelta = input.getScrollDelta()
        let simulationDeltaTime = normalizedDeltaTime(deltaTime)
        let shiftPressed = input.isKeyPressed(KeyCode.shift)
        let canPanWithLeftMouse = panCanUseShiftLeftMouse && input.isLeftMouseButtonPressed && shiftPressed
        let isPanning = (panRequiresRightMouse && input.isRightMouseButtonPressed) || canPanWithLeftMouse
        let isOrbiting = orbitRequiresLeftMouse && input.isLeftMouseButtonPressed && !isPanning

        if isPanning {
            rig.pan(mouseDelta: mouseDelta)
            panVelocity = velocity(from: mouseDelta, deltaTime: simulationDeltaTime)
            orbitVelocity = .zero
        } else if isOrbiting {
            rig.orbit(mouseDelta: mouseDelta)
            orbitVelocity = velocity(from: mouseDelta, deltaTime: simulationDeltaTime)
            panVelocity = .zero
        } else {
            applyMomentum(deltaTime: simulationDeltaTime)
        }

        if scrollDelta != 0 {
            applyScroll(scrollDelta, deltaTime: simulationDeltaTime)
        } else {
            applyZoomAnimation(deltaTime: simulationDeltaTime)
        }

        applyRigToNode()

        if mouseDelta != .zero || scrollDelta != 0 || isOrbiting || isPanning || hasMomentum {
            AtomicInputDiagnostics.log(
                "cameraUpdate dt=\(deltaTime) mouseDelta=(\(mouseDelta.x), \(mouseDelta.y)) scroll=\(scrollDelta) orbitVelocity=(\(orbitVelocity.x), \(orbitVelocity.y)) panVelocity=(\(panVelocity.x), \(panVelocity.y)) zoomTarget=\(zoomTargetDistance ?? -1) left=\(input.isLeftMouseButtonPressed) right=\(input.isRightMouseButtonPressed) orbit=\(isOrbiting) pan=\(isPanning) yaw=\(rig.yaw) pitch=\(rig.pitch) distance=\(rig.distance)"
            )
        }
    }

    public func focus(on target: Vector3) {
        resetMotion()
        rig.target = target
        applyRigToNode()
    }

    public func resetMotion() {
        orbitVelocity = .zero
        panVelocity = .zero
        zoomTargetDistance = nil
    }

    private func applyRigToNode() {
        guard let node else { return }
        node.position = rig.cameraPosition
        node.lookAt(target: rig.target)
    }

    private var hasMomentum: Bool {
        orbitVelocity != .zero || panVelocity != .zero || zoomTargetDistance != nil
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
            rig.pan(mouseDelta: panVelocity * deltaTime)
            panVelocity = damped(panVelocity, deceleration: motionSettings.panDeceleration, deltaTime: deltaTime)
        } else {
            panVelocity = .zero
        }
    }

    private func applyScroll(_ scrollDelta: Float, deltaTime: Float) {
        guard motionSettings.isEnabled else {
            rig.zoom(scrollDelta: scrollDelta)
            zoomTargetDistance = nil
            return
        }

        let currentTarget = zoomTargetDistance ?? rig.distance
        zoomTargetDistance = zoomedDistance(from: currentTarget, scrollDelta: scrollDelta)
        applyZoomAnimation(deltaTime: deltaTime)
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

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

@MainActor
public final class OrbitCameraControllerComponent: Component {
    public weak var node: Node?
    public var rig: OrbitCameraRig

    public var orbitRequiresLeftMouse: Bool
    public var panRequiresRightMouse: Bool
    public var panCanUseShiftLeftMouse: Bool

    public init(
        rig: OrbitCameraRig,
        orbitRequiresLeftMouse: Bool = true,
        panRequiresRightMouse: Bool = true,
        panCanUseShiftLeftMouse: Bool = true
    ) {
        self.rig = rig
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
        let shiftPressed = input.isKeyPressed(KeyCode.shift)
        let canPanWithLeftMouse = panCanUseShiftLeftMouse && input.isLeftMouseButtonPressed && shiftPressed
        let isPanning = (panRequiresRightMouse && input.isRightMouseButtonPressed) || canPanWithLeftMouse
        let isOrbiting = orbitRequiresLeftMouse && input.isLeftMouseButtonPressed && !isPanning

        if isPanning {
            rig.pan(mouseDelta: mouseDelta)
        } else if isOrbiting {
            rig.orbit(mouseDelta: mouseDelta)
        }
        rig.zoom(scrollDelta: scrollDelta)
        applyRigToNode()

        if mouseDelta != .zero || scrollDelta != 0 || isOrbiting || isPanning {
            AtomicInputDiagnostics.log(
                "cameraUpdate dt=\(deltaTime) mouseDelta=(\(mouseDelta.x), \(mouseDelta.y)) scroll=\(scrollDelta) left=\(input.isLeftMouseButtonPressed) right=\(input.isRightMouseButtonPressed) orbit=\(isOrbiting) pan=\(isPanning) yaw=\(rig.yaw) pitch=\(rig.pitch)"
            )
        }
    }

    public func focus(on target: Vector3) {
        rig.target = target
        applyRigToNode()
    }

    private func applyRigToNode() {
        guard let node else { return }
        node.position = rig.cameraPosition
        node.lookAt(target: rig.target)
    }
}

private func clamped(_ value: Float, _ minimum: Float, _ maximum: Float) -> Float {
    min(max(value, minimum), maximum)
}

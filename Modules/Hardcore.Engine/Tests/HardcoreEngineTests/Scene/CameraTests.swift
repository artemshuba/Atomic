import XCTest
@testable import HardcoreEngine

final class CameraTests: XCTestCase {
    
    func testCameraViewMatrix() {
        let node = Node(name: "Camera")
        node.position = Vector3(0, 10, 0) // Up 10 units
        
        let camera = CameraComponent()
        node.addComponent(camera)
        
        let viewMatrix = camera.viewMatrix
        
        // Camera at (0, 10, 0) looking default (usually -Z or +Z depending on rotation)
        // Default rotation is identity.
        // World Matrix: Translation(0, 10, 0)
        // View Matrix: Inverse(World) = Translation(0, -10, 0)
        
        let v = Vector4(0, 0, 0, 1) // World origin
        let vView = viewMatrix * v
        
        // In camera space, the world origin should be at (0, -10, 0)
        XCTAssertEqual(vView.x, 0, accuracy: 0.001)
        XCTAssertEqual(vView.y, -10, accuracy: 0.001)
        XCTAssertEqual(vView.z, 0, accuracy: 0.001)
    }
    
    func testCameraLookAt() {
        // Test LookAt logic if we had it exposed, or verify rotation
        let node = Node(name: "Camera")
        node.position = Vector3(0, 0, 10)
        // Look at origin (0,0,0)
        // Forward vector should be (0, 0, -1)
        // Rotation should reflect this.
        
        // Currently we don't have a lookAt helper on Node, we just set rotation.
        // Let's verify that setting rotation affects view matrix correctly.
        
        // Rotate 180 deg around Y. Now looking at +Z.
        node.rotation = Vector3(0, .pi, 0)
        
        let camera = CameraComponent()
        node.addComponent(camera)
        let viewMatrix = camera.viewMatrix
        
        // Camera at (0, 0, 10), rotated 180Y.
        // World: T(0,0,10) * R(180Y)
        // View: Inverse(R) * Inverse(T)
        // Inverse(R(180Y)) = R(-180Y) = R(180Y)
        // Inverse(T) = T(0,0,-10)
        
        // Point (0,0,20) is "behind" the camera in world space (since camera is at 10 looking +Z).
        // Wait, if camera is at 10 looking +Z, then 20 is in front of it (distance 10).
        
        let p = Vector4(0, 0, 20, 1)
        let pView = viewMatrix * p
        
        // Should be at (0, 0, 10) in view space?
        // Let's trace:
        // p_translated = p - cam_pos = (0,0,20) - (0,0,10) = (0,0,10)
        // p_rotated = R_inv * p_translated
        // R_inv is rotation around Y by 180 (or -180).
        // Rotating (0,0,10) by 180 deg Y gives (0, 0, -10).
        
        // So pView.z should be -10.
        // In Camera space, -Z is forward. So a point at Z=-10 is 10 units in front.
        
        XCTAssertEqual(pView.z, -10, accuracy: 0.001)
    }
}

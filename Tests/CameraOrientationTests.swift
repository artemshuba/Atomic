//
//  CameraOrientationTests.swift
//  HardcoreEngineTests
//
//  Created by Artem Shuba on 27/11/2025.
//

import XCTest
@testable import DemoApp
import HardcoreEngine

class CameraOrientationTests: XCTestCase {
    
    @MainActor
    func testLookAt() {
        let cameraNode = Node(name: "Camera")
        // Place camera at (0, 0, 10)
        cameraNode.position = Vector3(0, 0, 10)
        
        // Look at origin (0, 0, 0)
        // Expected direction: (0, 0, -1) (Forward is -Z)
        // This means rotation should be 0 (if default forward is -Z)
        cameraNode.lookAt(target: Vector3(0, 0, 0))
        
        // Verify rotation
        // If forward is -Z, and we look down -Z, rotation should be 0.
        // Let's check the forward vector derived from rotation.
        let rotation = cameraNode.rotation
        
        // Forward vector from rotation (assuming YXZ order as in Node.swift)
        // But wait, Node.swift uses Z * Y * X matrix construction.
        // Let's check the resulting World Matrix.
        let viewMatrix = cameraNode.worldMatrix.inverse
        
        // Transform the target point (0,0,0) by view matrix.
        // It should end up at (0, 0, -10) in view space (because camera is at +10 Z looking at origin).
        let target = Vector4(0, 0, 0, 1)
        let transformedTarget = viewMatrix * target
        
        print("Camera Pos: \(cameraNode.position)")
        print("Target: (0,0,0)")
        print("Rotation: \(rotation)")
        print("Transformed Target: \(transformedTarget)")
        
        XCTAssertEqual(transformedTarget.x, 0, accuracy: 0.001)
        XCTAssertEqual(transformedTarget.y, 0, accuracy: 0.001)
        XCTAssertEqual(transformedTarget.z, -10, accuracy: 0.001)
    }
    
    @MainActor
    func testLookAtFromSide() {
        let cameraNode = Node(name: "Camera")
        // Place camera at (10, 0, 0)
        cameraNode.position = Vector3(10, 0, 0)
        
        // Look at origin
        // Expected direction: (-1, 0, 0)
        // Camera needs to rotate -90 degrees (or +270) around Y?
        // If default forward is -Z.
        // Rotating +90 deg around Y (CCW from top) -> Forward becomes -X.
        // Rotating -90 deg around Y -> Forward becomes +X.
        // Wait, let's verify axis rotation direction.
        
        cameraNode.lookAt(target: Vector3(0, 0, 0))
        
        let viewMatrix = cameraNode.worldMatrix.inverse
        let target = Vector4(0, 0, 0, 1)
        let transformedTarget = viewMatrix * target
        
        print("Camera Pos: \(cameraNode.position)")
        print("Transformed Target: \(transformedTarget)")
        
        XCTAssertEqual(transformedTarget.x, 0, accuracy: 0.001)
        XCTAssertEqual(transformedTarget.y, 0, accuracy: 0.001)
        XCTAssertEqual(transformedTarget.z, -10, accuracy: 0.001)
    }
    
    @MainActor
    func testLookAtDown() {
        let cameraNode = Node(name: "Camera")
        // Place camera high up (0, 10, 0)
        cameraNode.position = Vector3(0, 10, 0)
        
        // Look at origin (0, 0, 0)
        // Expected direction: (0, -1, 0) (Down)
        cameraNode.lookAt(target: Vector3(0, 0, 0))
        
        let viewMatrix = cameraNode.worldMatrix.inverse
        let target = Vector4(0, 0, 0, 1)
        let transformedTarget = viewMatrix * target
        
        print("Camera Pos: \(cameraNode.position)")
        print("Transformed Target: \(transformedTarget)")
        
        // In view space, the target should be at (0, 0, -10)
        // Because the camera is looking AT the target from 10 units away.
        XCTAssertEqual(transformedTarget.x, 0, accuracy: 0.001)
        XCTAssertEqual(transformedTarget.y, 0, accuracy: 0.001)
        XCTAssertEqual(transformedTarget.z, -10, accuracy: 0.001)
    }
}

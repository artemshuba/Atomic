import XCTest
import MetalKit
@testable import HardcoreEngine

@MainActor
final class RenderVerificationTests: XCTestCase {
    var device: MTLDevice!
    var renderer: MetalRenderer!
    var view: MTKView!
    
    override func setUp() {
        super.setUp()
        device = MTLCreateSystemDefaultDevice()
        view = MTKView(frame: CGRect(x: 0, y: 0, width: 100, height: 100), device: device)
        renderer = try! MetalRenderer()
        try! renderer.attachTo(view: view)
    }
    
    func testCameraMath() {
        // Setup Scene
        let root = Node(name: "Root")
        
        // Camera looking at origin
        let cameraNode = Node(name: "Camera")
        cameraNode.position = Vector3(0, 0, 5)
        cameraNode.addComponent(CameraComponent())
        root.addChild(cameraNode)
        
        // Verify View Matrix
        let camera = cameraNode.getComponent(CameraComponent.self)!
        let viewMatrix = camera.viewMatrix
        
        // View Matrix should be translation by (0, 0, -5)
        XCTAssertEqual(viewMatrix.m[14], -5, accuracy: 0.001)
        
        // Project a point (0,0,0) -> Should be in center of screen
        let projMatrix = camera.projectionMatrix
        let point = Vector4(0, 0, 0, 1)
        
        let viewPoint = viewMatrix * point
        let projPoint = projMatrix * viewPoint
        
        // Perspective divide
        if projPoint.w != 0 {
            let ndc = Vector3(projPoint.x / projPoint.w, projPoint.y / projPoint.w, projPoint.z / projPoint.w)
            
            XCTAssertEqual(ndc.x, 0, accuracy: 0.001)
            XCTAssertEqual(ndc.y, 0, accuracy: 0.001)
            // Z should be in [0, 1]
            XCTAssertGreaterThanOrEqual(ndc.z, 0)
            XCTAssertLessThanOrEqual(ndc.z, 1)
        }
    }
}

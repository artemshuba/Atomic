import MetalKit
import Foundation

/// Main engine coordinator - manages all systems and main loop
class Engine {
    // MARK: - Properties
    
    private let scene: Scene
    private let renderer: MetalRenderer
    private let device: MTLDevice
    
    // Timestep configuration
    private let fixedTimestep: Float = 1.0 / 60.0  // 60 FPS for physics
    private let maxDeltaTime: Float = 1.0 / 30.0   // Max 30 FPS for logic
    private var accumulatedTime: Float = 0
    
    // MARK: - Initialization
    
    init() throws {
        // Create Metal device
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw EngineError.noMetalDevice
        }
        self.device = device
        
        // Create scene with camera positioned in center of typical BSP map
        let camera = Camera(position: Vector3(224, 1100, 40), rotation: Quaternion.identity)
        self.scene = Scene(camera: camera)
        
        // Create renderer
        self.renderer = try MetalRenderer(device: device, scene: scene)
    }
    
    // MARK: - Main Loop
    
    func update(deltaTime: Float) {
        // Fixed timestep for physics
        accumulatedTime += deltaTime
        while accumulatedTime >= fixedTimestep {
            scene.updatePhysics(timestep: fixedTimestep)
            accumulatedTime -= fixedTimestep
        }
        
        // Variable timestep for logic (with clamping)
        let clampedDeltaTime = min(deltaTime, maxDeltaTime)
        scene.update(deltaTime: clampedDeltaTime)
    }
    
    func render(in view: MTKView) {
        renderer.draw(in: view)
    }
    
    // MARK: - Public API
    
    var currentScene: Scene { return self.scene }
    var currentRenderer: Renderer { return self.renderer }
}

// MARK: - Errors

enum EngineError: Error {
    case noMetalDevice
}

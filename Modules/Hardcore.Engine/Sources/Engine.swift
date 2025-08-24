import Foundation
import MetalKit
import QuartzCore
import HardcoreRender
import HardcoreCore

/// Main engine class that coordinates all systems
/// This class is completely platform-agnostic and doesn't know about Metal, OpenGL, etc.
public class Engine {
    private let scene: Scene
    private let renderer: GraphicsRenderer
    
    // Timestep management
    private var lastUpdateTime: CFTimeInterval = 0
    private var accumulatedTime: CFTimeInterval = 0
    private let fixedTimestep: CFTimeInterval = 1.0 / 60.0  // 60 FPS for physics
    private let maxDeltaTime: CFTimeInterval = 1.0 / 30.0   // Cap at 30 FPS minimum
    
    /// Initialize engine with abstract renderer and scene
    /// The app is responsible for creating the concrete renderer (Metal, OpenGL, etc.)
    public init(renderer: GraphicsRenderer, scene: Scene) {
        self.renderer = renderer
        self.scene = scene
        
        // Set the scene in the renderer
        self.renderer.setScene(scene)
        
        // Initialize time
        lastUpdateTime = CACurrentMediaTime()
    }
    
    /// Update game logic with variable timestep (clamped)
    public func update(deltaTime: CFTimeInterval) {
        // Clamp delta time to prevent spiral of death
        let clampedDeltaTime = min(deltaTime, maxDeltaTime)
        
        // Update scene logic
        scene.update(deltaTime: Float(clampedDeltaTime))
        
        // Accumulate time for fixed timestep physics
        accumulatedTime += clampedDeltaTime
        
        // Update physics at fixed timestep
        while accumulatedTime >= fixedTimestep {
//            scene.updatePhysics(timestep: Float(fixedTimestep))
            accumulatedTime -= fixedTimestep
        }
    }
    
    /// Render the current frame
    public func render(in view: MTKView) {
        renderer.draw(in: view)
    }
    
    // MARK: - Public Accessors
    
    /// Get the current scene
    public var currentScene: Scene { scene }
    
    /// Get the current renderer
    public var currentRenderer: GraphicsRenderer { renderer }
    
    /// Get the graphics device from the renderer
    public var graphicsDevice: GraphicsDevice { renderer.graphicsDevice }
}

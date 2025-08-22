import Foundation
import MetalKit
import HardcoreCore

/// Abstract renderer interface for cross-platform rendering
/// This allows the engine to work with any rendering backend (Metal, OpenGL, Vulkan, DirectX)
protocol GraphicsRenderer {
    /// Draw the current scene
    func draw(in view: MTKView)
    
    /// Set the scene to render
    func setScene(_ scene: Scene)
    
    /// Get the graphics device used by this renderer
    var graphicsDevice: GraphicsDevice { get }
}

/// Abstract renderer that can work with any graphics backend
class GenericRenderer<T: GraphicsDevice>: GraphicsRenderer {
    private let device: T
    private var scene: Scene?
    
    var graphicsDevice: GraphicsDevice { return device }
    
    init(device: T) {
        self.device = device
    }
    
    func setScene(_ scene: Scene) {
        self.scene = scene
    }
    
    func draw(in view: MTKView) {
        guard let scene = scene else { return }
        
        // Begin frame
        device.beginFrame()
        
        // Clear screen
        device.clear(color: Vector4(0.1, 0.1, 0.1, 1.0))
        
        // Create render commands from scene
        let commands = createRenderCommands(from: scene)
        
        // Submit commands
        device.submit(commands)
        
        // End frame
        device.endFrame()
    }
    
    private func createRenderCommands(from scene: Scene) -> [RenderCommand] {
        var commands: [RenderCommand] = []
        
        // Create draw commands for each object in the scene
        for object in scene.allObjects {
            guard let mesh = object.mesh else { continue }
            
            let command = DrawMeshCommand(
                mesh: mesh,
                material: object.materials.first ?? Material.default,
                transform: object.transform.matrix
            )
            commands.append(command)
        }
        
        return commands
    }
}

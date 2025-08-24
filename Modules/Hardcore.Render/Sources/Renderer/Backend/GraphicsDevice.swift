import Foundation
import Metal
import HardcoreCore

/// Abstract graphics device interface for cross-platform rendering.
public protocol GraphicsDevice {
    /// Create a texture from image data
    func createTexture(from data: Data, width: Int, height: Int) -> Texture
    
    /// Create a shader from source code
    func createShader(from source: String, type: ShaderType) -> Shader

    /// Begin a new frame
    func beginFrame()
    
    /// End the current frame
    func endFrame()
    
    /// Clear the screen with specified color
    func clear(color: Vector4)
    
    /// Submit draw commands
    func submit(_ commands: [RenderCommand])
}

/// Abstract render command interface
public protocol RenderCommand {
    func execute(device: GraphicsDevice)
}

/// Draw mesh command
//struct DrawMeshCommand: RenderCommand {
//    let mesh: Mesh
//    let material: Material?
//    let transform: Matrix4
//    
//    func execute(device: GraphicsDevice) {
//        // This will be implemented by concrete backends
//        // For now, it's a placeholder
//    }
//}

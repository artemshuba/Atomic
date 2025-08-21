import Foundation
import Metal

/// Abstract graphics device interface for cross-platform rendering
/// This allows the engine to work with any graphics API (Metal, OpenGL, Vulkan, DirectX)
protocol GraphicsDevice {
    /// Create a texture from image data
    func createTexture(from data: Data, width: Int, height: Int) -> Texture
    
    /// Create a shader from source code
    func createShader(from source: String, type: ShaderType) -> Shader
    
    /// Create a vertex buffer from vertex data
    func createVertexBuffer<T>(from data: [T]) -> Buffer
    
    /// Create an index buffer from index data
    func createIndexBuffer(from indices: [UInt32]) -> Buffer
    
    /// Begin a new frame
    func beginFrame()
    
    /// End the current frame
    func endFrame()
    
    /// Clear the screen with specified color
    func clear(color: Vector4)
    
    /// Submit draw commands
    func submit(_ commands: [RenderCommand])
}

/// Shader types supported by the graphics device
enum ShaderType {
    case vertex
    case fragment
    case compute
}

/// Abstract texture interface
protocol Texture {
    var width: Int { get }
    var height: Int { get }
    var isLoaded: Bool { get }
    
    /// Get the underlying Metal texture (for Metal-specific code)
    var metalTexture: MTLTexture? { get }
}

/// Abstract shader interface
protocol Shader {
    var type: ShaderType { get }
    var isCompiled: Bool { get }
    
    func bind()
    func setUniform(_ name: String, value: Any)
}

/// Abstract buffer interface
protocol Buffer {
    var size: Int { get }
    var isCreated: Bool { get }
    
    func bind()
    func update<T>(with data: [T])
}

/// Abstract render command interface
protocol RenderCommand {
    func execute(device: GraphicsDevice)
}

/// Draw mesh command
struct DrawMeshCommand: RenderCommand {
    let mesh: Mesh
    let material: Material
    let transform: Matrix4
    
    func execute(device: GraphicsDevice) {
        // This will be implemented by concrete backends
        // For now, it's a placeholder
    }
}

import Foundation
import Metal
import HardcoreRender

/// Type-safe Metal backend container
/// This provides direct access to Metal types without casting
struct MetalBackend {
    let graphicsDevice: GraphicsDevice
    let renderer: GraphicsRenderer
    let metalDevice: MTLDevice
    
    // Convenience accessors for Metal-specific types
    var metalRenderer: MetalRenderer { 
        return renderer as! MetalRenderer 
    }
    
    var metalGraphicsDevice: MetalGraphicsDevice { 
        return graphicsDevice as! MetalGraphicsDevice 
    }
}

/// Factory for creating graphics backends
/// This allows the app to choose which graphics API to use
enum GraphicsBackendFactory {
    
    /// Create a Metal backend
    static func createMetalBackend() throws -> MetalBackend {
        // Create Metal device
        guard let metalDevice = MTLCreateSystemDefaultDevice() else {
            throw GraphicsBackendError.failedToCreateMetalDevice
        }
        
        // Create Metal graphics device
        let graphicsDevice = try MetalGraphicsDevice(device: metalDevice)
        
        // Create Metal renderer
        let renderer = try MetalRenderer(device: graphicsDevice)
        
        return MetalBackend(
            graphicsDevice: graphicsDevice,
            renderer: renderer,
            metalDevice: metalDevice
        )
    }
    

}

// MARK: - Errors

enum GraphicsBackendError: Error {
    case failedToCreateMetalDevice
}

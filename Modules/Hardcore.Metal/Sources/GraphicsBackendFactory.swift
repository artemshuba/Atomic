import Foundation
import Metal
import HardcoreRender

/// Type-safe Metal backend container
public struct MetalBackend {
    public let graphicsDevice: MetalGraphicsDevice
    public let renderer: MetalRenderer
}

/// Factory for creating graphics backends
/// This allows the app to choose which graphics API to use
public enum GraphicsBackendFactory {
    
    /// Create a Metal backend
    public static func createMetalBackend() throws -> MetalBackend {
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
            renderer: renderer
        )
    }
}

// MARK: - Errors

enum GraphicsBackendError: Error {
    case failedToCreateMetalDevice
}

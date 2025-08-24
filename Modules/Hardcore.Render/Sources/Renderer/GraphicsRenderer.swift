import Foundation
import MetalKit
import HardcoreCore

/// Abstract renderer interface for cross-platform rendering
public protocol GraphicsRenderer {
    /// Get the graphics device used by this renderer
    var graphicsDevice: GraphicsDevice { get }
    
    /// Draw the current scene
    func draw(in view: MTKView)
    
    /// Set the scene to render
    func setScene(_ scene: Scene)
}

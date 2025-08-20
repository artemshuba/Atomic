import Foundation
import Metal

/// Represents a loaded 3D model with Metal buffers
class Model {
    let name: String
    let vertexBuffer: MTLBuffer
    let indexBuffer: MTLBuffer
    let indexCount: Int
    let boundingBox: (min: SIMD3<Float>, max: SIMD3<Float>)
    
    init(name: String, 
         vertexBuffer: MTLBuffer, 
         indexBuffer: MTLBuffer, 
         indexCount: Int,
         boundingBox: (min: SIMD3<Float>, max: SIMD3<Float>)) {
        self.name = name
        self.vertexBuffer = vertexBuffer
        self.indexBuffer = indexBuffer
        self.indexCount = indexCount
        self.boundingBox = boundingBox
    }
    
    /// Calculate the center of the model's bounding box
    var center: SIMD3<Float> {
        return (boundingBox.min + boundingBox.max) * 0.5
    }
    
    /// Calculate the size of the model's bounding box
    var size: SIMD3<Float> {
        return boundingBox.max - boundingBox.min
    }
    
    /// Calculate optimal scale to fit model in viewport
    var optimalScale: Float {
        let maxDimension = max(size.x, max(size.y, size.z))
        let targetSize: Float = 2.0
        return maxDimension > 0 ? targetSize / maxDimension : 1.0
    }
}

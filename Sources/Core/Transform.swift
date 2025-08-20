import Foundation
import simd

/// Represents the position, rotation, and scale of a scene object
struct Transform {
    var position: SIMD3<Float> = SIMD3<Float>(0, 0, 0)
    var rotation: SIMD3<Float> = SIMD3<Float>(0, 0, 0) // Euler angles in radians
    var scale: SIMD3<Float> = SIMD3<Float>(1, 1, 1)
    
    init(position: SIMD3<Float> = SIMD3<Float>(0, 0, 0),
         rotation: SIMD3<Float> = SIMD3<Float>(0, 0, 0),
         scale: SIMD3<Float> = SIMD3<Float>(1, 1, 1)) {
        self.position = position
        self.rotation = rotation
        self.scale = scale
    }
    
    /// Get the transformation matrix for this transform
    var matrix: float4x4 {
        let translationMatrix = float4x4.translation(position)
        let rotationMatrix = float4x4.rotationZ(rotation.z) * 
                           float4x4.rotationY(rotation.y) * 
                           float4x4.rotationX(rotation.x)
        let scaleMatrix = float4x4.scale(scale.x, scale.y, scale.z)
        
        return translationMatrix * rotationMatrix * scaleMatrix
    }
    
    /// Get the normal matrix (for lighting calculations)
    var normalMatrix: float3x3 {
        let rotationMatrix = float4x4.rotationZ(rotation.z) * 
                           float4x4.rotationY(rotation.y) * 
                           float4x4.rotationX(rotation.x)
        return rotationMatrix.upperLeft3x3
    }
}

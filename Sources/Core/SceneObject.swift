import Foundation
import simd

/// Represents an object in the 3D scene
class SceneObject {
    let id: UUID
    var transform: Transform
    var model: Model?
    
    init(id: UUID = UUID(), transform: Transform = Transform(), model: Model? = nil) {
        self.id = id
        self.transform = transform
        self.model = model
    }
    
    /// Get the final transformation matrix for this object
    var worldMatrix: float4x4 {
        guard let model = model else { return transform.matrix }
        
        // Center the model around its origin, then apply object transform
        let modelCenter = model.center
        let modelScale = model.optimalScale
        
        return transform.matrix * 
               float4x4.translation(modelCenter) * 
               float4x4.scale(modelScale, modelScale, modelScale) * 
               float4x4.translation(-modelCenter)
    }
    
    /// Get the normal matrix for this object
    var worldNormalMatrix: float3x3 {
        return transform.normalMatrix
    }
}

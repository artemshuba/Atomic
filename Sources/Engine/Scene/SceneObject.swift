import Foundation
import simd

/// Represents an object in the 3D scene
class SceneObject {
    let id: UUID
    var transform: Transform
    var mesh: Mesh?
    var materials: [Material]
    
    init(id: UUID = UUID(), transform: Transform = Transform(), mesh: Mesh? = nil, materials: [Material] = [Material.default]) {
        self.id = id
        self.transform = transform
        self.mesh = mesh
        self.materials = materials
    }
    
    /// Get the final transformation matrix for this object
    var worldMatrix: float4x4 {
        guard let mesh = mesh else { return transform.matrix }
        
        // Center the mesh around its origin, then apply object transform
        let meshCenter = mesh.center
        let meshScale = mesh.optimalScale
        
        return transform.matrix * 
               float4x4.translation(meshCenter) * 
               float4x4.scale(meshScale, meshScale, meshScale) * 
               float4x4.translation(-meshCenter)
    }
    
    /// Get the normal matrix for this object
    var worldNormalMatrix: float3x3 {
        return transform.normalMatrix
    }
}

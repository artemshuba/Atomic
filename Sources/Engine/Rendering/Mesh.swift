import Foundation
import HardcoreCore

/// Represents a generic 3D mesh that can be rendered
/// This is the common interface that all loaders convert their data to
struct Mesh {
    let vertices: [Vertex]
    let indices: [UInt32]
    let name: String
    
    init(name: String, vertices: [Vertex], indices: [UInt32]) {
        self.name = name
        self.vertices = vertices
        self.indices = indices
    }

    /// Calculate bounding box for this mesh
    var boundingBox: (min: Vector3, max: Vector3) {
        guard !vertices.isEmpty else {
            return (Vector3.zero, Vector3.zero)
        }
        
        var minPos = vertices[0].position
        var maxPos = vertices[0].position
        
        for vertex in vertices {
            let pos = vertex.position
            minPos.x = min(minPos.x, pos.x)
            minPos.y = min(minPos.y, pos.y)
            minPos.z = min(minPos.z, pos.z)
            
            maxPos.x = max(maxPos.x, pos.x)
            maxPos.y = max(maxPos.y, pos.y)
            maxPos.z = max(maxPos.z, pos.z)
        }
        
        return (minPos, maxPos)
    }
    
    /// Calculate center of the mesh
    var center: Vector3 {
        let (min, max) = boundingBox
        return (min + max) * 0.5
    }
    
    /// Calculate size of the mesh
    var size: Vector3 {
        let (min, max) = boundingBox
        return max - min
    }
    
    /// Calculate optimal scale to fit mesh in viewport
    var optimalScale: Float {
        let maxDimension = max(size.x, max(size.y, size.z))
        let targetSize: Float = 4.0 // Scale to fit in [-2, 2] cube
        return maxDimension > 0 ? targetSize / maxDimension : 1.0
    }
}



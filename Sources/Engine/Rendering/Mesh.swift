import Foundation
import Metal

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
    
    /// Create Metal buffers for this mesh
    func createMetalBuffers(device: MTLDevice) throws -> (vertexBuffer: MTLBuffer, indexBuffer: MTLBuffer) {
        guard let vertexBuffer = device.makeBuffer(bytes: vertices, length: vertices.count * MemoryLayout<Vertex>.stride, options: []) else {
            throw MeshError.bufferCreationFailed("Vertex buffer")
        }
        guard let indexBuffer = device.makeBuffer(bytes: indices, length: indices.count * MemoryLayout<UInt32>.stride, options: []) else {
            throw MeshError.bufferCreationFailed("Index buffer")
        }
        
        return (vertexBuffer, indexBuffer)
    }
    
    /// Calculate bounding box for this mesh
    var boundingBox: (min: SIMD3<Float>, max: SIMD3<Float>) {
        guard !vertices.isEmpty else {
            return (SIMD3<Float>(0, 0, 0), SIMD3<Float>(0, 0, 0))
        }
        
        var minPos = vertices[0].pos
        var maxPos = vertices[0].pos
        
        for vertex in vertices {
            minPos.x = min(minPos.x, vertex.pos.x)
            minPos.y = min(minPos.y, vertex.pos.y)
            minPos.z = min(minPos.z, vertex.pos.z)
            
            maxPos.x = max(maxPos.x, vertex.pos.x)
            maxPos.y = max(maxPos.y, vertex.pos.y)
            maxPos.z = max(maxPos.z, vertex.pos.z)
        }
        
        return (minPos, maxPos)
    }
    
    /// Calculate center of the mesh
    var center: SIMD3<Float> {
        let (min, max) = boundingBox
        return (min + max) * 0.5
    }
    
    /// Calculate size of the mesh
    var size: SIMD3<Float> {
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

// MARK: - Errors

enum MeshError: Error {
    case bufferCreationFailed(String)
}

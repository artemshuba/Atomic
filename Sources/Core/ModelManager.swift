import Foundation
import Metal

/// Manages loading and caching of 3D models
class ModelManager {
    private let device: MTLDevice
    private var loadedModels: [String: Model] = [:]
    
    init(device: MTLDevice) {
        self.device = device
    }
    
        /// Load a model from file name, returns cached version if already loaded
    func loadModel(named fileName: String) async throws -> Model {
        // Return cached model if available
        if let cachedModel = loadedModels[fileName] {
            return cachedModel
        }

        // Try to load as BSP first, then as OBJ
        let mesh: OBJLoader.LoadedMesh
        
        if fileName.hasSuffix(".bsp") {
            // Load BSP map
            let bspMap = try await BSPLoader.loadMap(from: String(fileName.dropLast(4)))
            mesh = BSPLoader.convertToMesh(bspMap)
            print("Loaded BSP map '\(fileName)': \(mesh.vertices.count) vertices, \(mesh.indices.count) indices")
        } else {
            // Load OBJ model
            mesh = try await OBJLoader.loadMesh(from: fileName)
            print("Loaded OBJ model '\(fileName)': \(mesh.vertices.count) vertices")
        }

        // Create Metal buffers
        let vertexBuffer = try createVertexBuffer(from: mesh.vertices)
        let indexBuffer = try createIndexBuffer(from: mesh.indices)

        // Calculate bounding box
        let boundingBox = calculateBoundingBox(from: mesh.vertices)

        // Create and cache model
        let model = Model(name: fileName,
                         vertexBuffer: vertexBuffer,
                         indexBuffer: indexBuffer,
                         indexCount: mesh.indices.count,
                         boundingBox: boundingBox)

        loadedModels[fileName] = model

        return model
    }
    
    /// Create vertex buffer from vertex data
    private func createVertexBuffer(from vertices: [Vertex]) throws -> MTLBuffer {
        let length = MemoryLayout<Vertex>.stride * vertices.count
        guard let buffer = device.makeBuffer(bytes: vertices, length: length, options: .storageModeShared) else {
            throw ModelError.bufferCreationFailed("Vertex buffer")
        }
        buffer.label = "VertexBuffer_\(vertices.count)"
        return buffer
    }
    
    /// Create index buffer from index data
    private func createIndexBuffer(from indices: [UInt32]) throws -> MTLBuffer {
        let length = MemoryLayout<UInt32>.stride * indices.count
        guard let buffer = device.makeBuffer(bytes: indices, length: length, options: .storageModeShared) else {
            throw ModelError.bufferCreationFailed("Index buffer")
        }
        buffer.label = "IndexBuffer_\(indices.count)"
        return buffer
    }
    
    /// Calculate bounding box from vertex positions
    private func calculateBoundingBox(from vertices: [Vertex]) -> (min: SIMD3<Float>, max: SIMD3<Float>) {
        guard !vertices.isEmpty else {
            return (min: SIMD3<Float>(0, 0, 0), max: SIMD3<Float>(0, 0, 0))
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
        
        return (min: minPos, max: maxPos)
    }
    
    /// Clear all loaded models
    func clearCache() {
        loadedModels.removeAll()
    }
}

/// Errors that can occur during model loading
enum ModelError: Error {
    case bufferCreationFailed(String)
}

//
//  OBJLoader.swift
//  DemoApp
//
//  Created by Artem Shuba on 20/08/2025.
//

//import Foundation
//import HardcoreCore
//import HardcoreRender
//
//struct OBJLoader {
//    // Internal structure for parsing (not exposed outside)
//    private struct ParsedMesh {
//        let vertices: [Vertex]
//        let indices: [UInt32]
//    }
//    
//    enum OBJError: Error {
//        case fileNotFound(String)
//        case invalidFormat(String)
//        case parseError(String)
//    }
//    
//    static func loadMesh(from fileName: String) async throws -> Mesh {
//        // Find the file in the app bundle
//        guard let url = Bundle.main.url(forResource: fileName, withExtension: "obj") else {
//            throw OBJError.fileNotFound("Could not find \(fileName).obj in bundle")
//        }
//
//        // Use streaming approach for large files
//        let parsedMesh = try await parseMeshFromFile(at: url)
//        return Mesh(name: fileName, vertices: parsedMesh.vertices, indices: parsedMesh.indices)
//    }
//    
//        // Stream-based parsing for large OBJ files
//    private static func parseMeshFromFile(at url: URL) async throws -> Mesh {
//        var positions: [Vector3] = []
//        var faces: [(Int, Int, Int)] = []
//
//        // Pre-allocate arrays with reasonable capacity for large models
//        positions.reserveCapacity(100000)  // Most models have < 100k vertices
//        faces.reserveCapacity(200000)      // Most models have < 200k faces
//
//        // Use FileHandle for streaming read
//        let fileHandle = try FileHandle(forReadingFrom: url)
//        defer { try? fileHandle.close() }
//
//        // Read file line by line to avoid memory issues
//        var buffer = ""
//        let chunkSize = 8192  // 8KB chunks for efficient reading
//        
//        while let data = try? fileHandle.read(upToCount: chunkSize) {
//            if let chunk = String(data: data, encoding: .utf8) {
//                buffer += chunk
//
//                // Process complete lines
//                while let newlineRange = buffer.range(of: "\n") {
//                    let line = String(buffer[..<newlineRange.lowerBound])
//                    buffer.removeSubrange(..<newlineRange.upperBound)
//
//                    try processOBJLine(line, positions: &positions, faces: &faces)
//                }
//            }
//            
//            // Yield to allow other tasks to run periodically
//            if positions.count % 10000 == 0 {
//                await Task.yield()
//            }
//        }
//
//        // Process remaining buffer content
//        if !buffer.isEmpty {
//            try processOBJLine(buffer, positions: &positions, faces: &faces)
//        }
//
//        print("Parsed OBJ: \(positions.count) vertices, \(faces.count) faces")
//
//        // Convert to our vertex format with proper normal calculation
//        let parsedMesh = try buildMeshFromParsedData(positions: positions, faces: faces)
//        return Mesh(name: "streamed", vertices: parsedMesh.vertices, indices: parsedMesh.indices)
//    }
//    
//    // Process a single OBJ line
//    private static func processOBJLine(_ line: String, positions: inout [Vector3], faces: inout [(Int, Int, Int)]) throws {
//        let trimmed = line.trimmingCharacters(in: .whitespaces)
//        
//        // Skip empty lines and comments
//        if trimmed.isEmpty || trimmed.hasPrefix("#") {
//            return
//        }
//        
//        let components = trimmed.components(separatedBy: .whitespaces)
//        
//        if components[0] == "v" {
//            // Parse vertex position
//            guard components.count >= 4,
//                  let x = Float(components[1]),
//                  let y = Float(components[2]),
//                  let z = Float(components[3]) else {
//                throw OBJError.parseError("Invalid vertex format: \(line)")
//            }
//            positions.append(Vector3(x, y, z))
//            
//        } else if components[0] == "f" {
//            // Parse face (triangle)
//            guard components.count >= 4 else {
//                throw OBJError.parseError("Invalid face format: \(line)")
//            }
//            
//            // Parse vertex indices (OBJ uses 1-based indexing)
//            var faceIndices: [Int] = []
//            for i in 1..<components.count {
//                let indexStr = components[i].components(separatedBy: "/")[0] // Handle v/vt/vn format
//                guard let index = Int(indexStr) else {
//                    throw OBJError.parseError("Invalid face index: \(components[i])")
//                }
//                faceIndices.append(index - 1) // Convert to 0-based indexing
//            }
//            
//            // Convert quad to triangles if needed
//            if faceIndices.count == 3 {
//                // Triangle
//                faces.append((faceIndices[0], faceIndices[1], faceIndices[2]))
//            } else if faceIndices.count == 4 {
//                // Quad -> two triangles
//                faces.append((faceIndices[0], faceIndices[1], faceIndices[2]))
//                faces.append((faceIndices[0], faceIndices[2], faceIndices[3]))
//            }
//        }
//    }
//    
//    // Build final mesh from parsed data
//    private static func buildMeshFromParsedData(positions: [Vector3], faces: [(Int, Int, Int)]) throws -> ParsedMesh {
//        // For now, we'll assign colors based on face index to differentiate faces
//        let faceColors: [Vector4] = [
//            Vector4(1, 0, 0, 1), // Red
//            Vector4(0, 1, 0, 1), // Green
//            Vector4(0, 0, 1, 1), // Blue
//            Vector4(1, 1, 0, 1), // Yellow
//            Vector4(1, 0, 1, 1), // Magenta
//            Vector4(0, 1, 1, 1), // Cyan
//        ]
//        
//        var vertices: [Vertex] = []
//        var indices: [UInt32] = []
//        var vertexIndex: UInt32 = 0
//        
//        // Pre-allocate arrays for efficiency
//        vertices.reserveCapacity(faces.count * 3)
//        indices.reserveCapacity(faces.count * 3)
//        
//        for (faceIdx, face) in faces.enumerated() {
//            let color = faceColors[faceIdx / 2 % faceColors.count] // 2 triangles per face
//            
//            // Calculate face normal using cross product
//            let v0 = positions[face.0]
//            let v1 = positions[face.1]
//            let v2 = positions[face.2]
//            
//            // Calculate two edge vectors
//            let edge1 = v1 - v0
//            let edge2 = v2 - v0
//            
//            // Cross product gives us the face normal
//            let faceNormal = normalize(cross(edge1, edge2))
//            
//            // Generate UV coordinates for cube faces
//            let uvs = generateCubeUVs(for: faceIdx)
//            
//            // Add vertices for this triangle with the calculated normal and UVs
//            // Invert winding order to fix normal direction
//            vertices.append(Vertex(position: v0, color: color, normal: faceNormal, uv: uvs[0]))
//            vertices.append(Vertex(position: v2, color: color, normal: faceNormal, uv: uvs[1]))  // Swapped v1 and v2
//            vertices.append(Vertex(position: v1, color: color, normal: faceNormal, uv: uvs[2]))
//            
//            // Add indices
//            indices.append(vertexIndex)
//            indices.append(vertexIndex + 1)
//            indices.append(vertexIndex + 2)
//            
//            vertexIndex += 3
//        }
//        
//        return ParsedMesh(vertices: vertices, indices: indices)
//    }
//    
//    /// Generate UV coordinates for cube faces
//    private static func generateCubeUVs(for faceIndex: Int) -> [Vector2] {
//        // Each face gets a different UV mapping
//        // This creates a simple UV layout where each face gets the full texture
//        let uvs: [Vector2]
//        
//        switch faceIndex / 2 { // 2 triangles per face
//        case 0: // Front face
//            uvs = [
//                Vector2(0, 0),   // Bottom-left
//                Vector2(1, 1),   // Top-right
//                Vector2(0, 1)    // Top-left
//            ]
//        case 1: // Back face
//            uvs = [
//                Vector2(1, 0),   // Bottom-right
//                Vector2(0, 1),   // Top-left
//                Vector2(1, 1)    // Top-right
//            ]
//        case 2: // Left face
//            uvs = [
//                Vector2(1, 0),   // Bottom-right
//                Vector2(0, 1),   // Top-left
//                Vector2(0, 0)    // Bottom-left
//            ]
//        case 3: // Right face
//            uvs = [
//                Vector2(0, 0),   // Bottom-left
//                Vector2(1, 1),   // Top-right
//                Vector2(1, 0)    // Bottom-right
//            ]
//        case 4: // Top face
//            uvs = [
//                Vector2(0, 1),   // Top-left
//                Vector2(1, 0),   // Bottom-right
//                Vector2(0, 0)    // Bottom-left
//            ]
//        case 5: // Bottom face
//            uvs = [
//                Vector2(0, 0),   // Bottom-left
//                Vector2(1, 1),   // Top-right
//                Vector2(1, 0)    // Bottom-right
//            ]
//        default:
//            uvs = [
//                Vector2(0, 0),
//                Vector2(1, 1),
//                Vector2(0, 1)
//            ]
//        }
//        
//        return uvs
//    }
//    
//    // Legacy function for small files (kept for compatibility)
//    static func parseMesh(from content: String) throws -> Mesh {
//        var positions: [Vector3] = []
//        var faces: [(Int, Int, Int)] = []
//        
//        let lines = content.components(separatedBy: .newlines)
//        
//        for line in lines {
//            try processOBJLine(line, positions: &positions, faces: &faces)
//        }
//        
//        let parsedMesh = try buildMeshFromParsedData(positions: positions, faces: faces)
//        return Mesh(name: "legacy", vertices: parsedMesh.vertices, indices: parsedMesh.indices)
//    }
//}

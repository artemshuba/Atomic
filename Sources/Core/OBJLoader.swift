//
//  OBJLoader.swift
//  DemoApp
//
//  Created by Artem Shuba on 20/08/2025.
//

import Foundation
import simd

// Vertex structure matching the one in Renderer
struct Vertex { 
    var pos: SIMD3<Float>      // 3D position
    var color: SIMD4<Float>    // Color
    var normal: SIMD3<Float>   // Surface normal
}

struct OBJLoader {
    // Structure to hold loaded mesh data
    struct LoadedMesh {
        let vertices: [Vertex]
        let indices: [UInt16]
    }
    
    enum OBJError: Error {
        case fileNotFound(String)
        case invalidFormat(String)
        case parseError(String)
    }
    
    static func loadMesh(from fileName: String) throws -> LoadedMesh {
        // Find the file in the app bundle
        guard let url = Bundle.main.url(forResource: fileName, withExtension: "obj") else {
            throw OBJError.fileNotFound("Could not find \(fileName).obj in bundle")
        }
        
        // Read the file content
        let content = try String(contentsOf: url, encoding: .utf8)
        return try parseMesh(from: content)
    }
    
    static func parseMesh(from content: String) throws -> LoadedMesh {
        var positions: [SIMD3<Float>] = []
        var faces: [(Int, Int, Int)] = []
        
        let lines = content.components(separatedBy: .newlines)
        
        for line in lines {
            let trimmed = line.trimmingCharacters(in: .whitespaces)
            
            // Skip empty lines and comments
            if trimmed.isEmpty || trimmed.hasPrefix("#") {
                continue
            }
            
            let components = trimmed.components(separatedBy: .whitespaces)
            
            if components[0] == "v" {
                // Parse vertex position
                guard components.count >= 4,
                      let x = Float(components[1]),
                      let y = Float(components[2]),
                      let z = Float(components[3]) else {
                    throw OBJError.parseError("Invalid vertex format: \(line)")
                }
                positions.append(SIMD3<Float>(x, y, z))
                
            } else if components[0] == "f" {
                // Parse face (triangle)
                guard components.count >= 4 else {
                    throw OBJError.parseError("Invalid face format: \(line)")
                }
                
                // Parse vertex indices (OBJ uses 1-based indexing)
                var faceIndices: [Int] = []
                for i in 1..<components.count {
                    let indexStr = components[i].components(separatedBy: "/")[0] // Handle v/vt/vn format
                    guard let index = Int(indexStr) else {
                        throw OBJError.parseError("Invalid face index: \(components[i])")
                    }
                    faceIndices.append(index - 1) // Convert to 0-based indexing
                }
                
                // Convert quad to triangles if needed
                if faceIndices.count == 3 {
                    // Triangle
                    faces.append((faceIndices[0], faceIndices[1], faceIndices[2]))
                } else if faceIndices.count == 4 {
                    // Quad -> two triangles
                    faces.append((faceIndices[0], faceIndices[1], faceIndices[2]))
                    faces.append((faceIndices[0], faceIndices[2], faceIndices[3]))
                }
            }
        }
        
        // Convert to our vertex format with proper normal calculation
        // For now, we'll assign colors based on face index to differentiate faces
        let faceColors: [SIMD4<Float>] = [
            [1, 0, 0, 1], // Red
            [0, 1, 0, 1], // Green
            [0, 0, 1, 1], // Blue
            [1, 1, 0, 1], // Yellow
            [1, 0, 1, 1], // Magenta
            [0, 1, 1, 1], // Cyan
        ]
        
        var vertices: [Vertex] = []
        var indices: [UInt16] = []
        var vertexIndex: UInt16 = 0
        
        for (faceIdx, face) in faces.enumerated() {
            let color = faceColors[faceIdx / 2 % faceColors.count] // 2 triangles per face
            
            // Calculate face normal using cross product
            let v0 = positions[face.0]
            let v1 = positions[face.1]
            let v2 = positions[face.2]
            
            // Calculate two edge vectors
            let edge1 = v1 - v0
            let edge2 = v2 - v0
            
            // Cross product gives us the face normal
            let faceNormal = normalize(cross(edge1, edge2))
            
            // Add vertices for this triangle with the calculated normal
            // Invert winding order to fix normal direction
            vertices.append(Vertex(pos: v0, color: color, normal: faceNormal))
            vertices.append(Vertex(pos: v2, color: color, normal: faceNormal))  // Swapped v1 and v2
            vertices.append(Vertex(pos: v1, color: color, normal: faceNormal))
            
            // Add indices
            indices.append(vertexIndex)
            indices.append(vertexIndex + 1)
            indices.append(vertexIndex + 2)
            
            vertexIndex += 3
        }
        
        return LoadedMesh(vertices: vertices, indices: indices)
    }
}

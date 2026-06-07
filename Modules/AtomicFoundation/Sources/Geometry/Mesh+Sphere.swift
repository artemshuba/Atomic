//
//  Mesh+Sphere.swift
//  AtomicFoundation
//
//  Created by Artem Shuba on 27/11/2025.
//

import Foundation

public extension Mesh {
    static func generateSphere(radius: Float, rings: Int, sectors: Int) -> Mesh {
        var vertices: [Vertex] = []
        var indices: [UInt16] = []
        
        let R = 1.0 / Float(rings - 1)
        let S = 1.0 / Float(sectors - 1)
        
        for r in 0..<rings {
            for s in 0..<sectors {
                let y = sin(-Float.pi / 2 + Float.pi * Float(r) * R)
                let x = cos(2 * Float.pi * Float(s) * S) * sin(Float.pi * Float(r) * R)
                let z = sin(2 * Float.pi * Float(s) * S) * sin(Float.pi * Float(r) * R)
                
                let position = Vector3(x, y, z) * radius
                let normal = Vector3(x, y, z)
                let uv = Vector2(Float(s) * S, Float(r) * R)
                
                vertices.append(Vertex(position: position, color: Vector3(1, 1, 1), normal: normal, uv: uv))
            }
        }
        
        for r in 0..<rings-1 {
            for s in 0..<sectors-1 {
                let curRow = r * sectors
                let nextRow = (r + 1) * sectors
                
                let i0 = UInt16(curRow + s)
                let i1 = UInt16(nextRow + s)
                let i2 = UInt16(nextRow + (s + 1))
                let i3 = UInt16(curRow + (s + 1))
                
                indices.append(contentsOf: [i0, i1, i2])
                indices.append(contentsOf: [i0, i2, i3])
            }
        }
        
        return Mesh(vertices: vertices, indices: indices)
    }
}

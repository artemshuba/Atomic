//
//  Primitives.swift
//  Hardcore.Engine
//
//  Created by Artem Shuba on 31/08/2025.
//

import Foundation

public enum Primitives {
    public static func triangle() -> Mesh {
        let v: [Vertex] = [
            .init(position: .init( 0,  1, 0), color: .init(1, 0, 0)),   // top
            .init(position: .init(-1, -1, 0), color: .init(0, 1, 0)),   // bottom-left
            .init(position: .init( 1, -1, 0), color: .init(0, 0, 1)),   // bottom-right
        ]
        // CCW winding (top → right → left)
        let i: [UInt16] = [0, 2, 1]
        return Mesh(vertices: v, indices: i)
    }
    
    public static func quad(size: Float = 1) -> Mesh {
        let h = size * 0.5
        // CCW: (−x,−y) → (−x,+y) → (+x,+y) → (+x,−y)
        let v: [Vertex] = [
            .init(position: .init(-h, -h, 0), color: .init(1, 0, 0)), // 0
            .init(position: .init(-h,  h, 0), color: .init(0, 1, 0)), // 1
            .init(position: .init( h,  h, 0), color: .init(0, 0, 1)), // 2
            .init(position: .init( h, -h, 0), color: .init(1, 1, 0)), // 3
        ]
        let i: [UInt16] = [
            0, 1, 2,  // upper triangle
            0, 2, 3,  // lower triangle
        ]
        return Mesh(vertices: v, indices: i)
    }
    public static func cube(size: Float = 1) -> Mesh {
        let h = size * 0.5

            // 24 positions: 6 faces × 4 verts each (front, right, back, left, top, bottom)
            let p: [Vector3] = [
                // FRONT (+Z)
                .init(-h,-h, h), .init(-h, h, h), .init( h, h, h), .init( h,-h, h),
                // RIGHT (+X)
                .init( h,-h, h), .init( h, h, h), .init( h, h,-h), .init( h,-h,-h),
                // BACK  (-Z)
                .init( h,-h,-h), .init( h, h,-h), .init(-h, h,-h), .init(-h,-h,-h),
                // LEFT  (-X)
                .init(-h,-h,-h), .init(-h, h,-h), .init(-h, h, h), .init(-h,-h, h),
                // TOP   (+Y)
                .init(-h, h, h), .init( h, h, h), .init( h, h,-h), .init(-h, h,-h),
                // BOTTOM(-Y)
                .init(-h,-h,-h), .init( h,-h,-h), .init( h,-h, h), .init(-h,-h, h),
            ]

            // Per-face solid colors (front, right, back, left, top, bottom)
            let face: [Vector3] = [
                .init(1,0,1), // front  magenta
                .init(1,1,0), // right  yellow
                .init(0,1,1), // back   cyan
                .init(0,1,0), // left   green
                .init(1,0,0), // top    red
                .init(0,0,1), // bottom blue
            ]
            var colors: [Vector3] = []
            colors.reserveCapacity(24)
            for f in 0..<6 { for _ in 0..<4 { colors.append(face[f]) } }

            let verts: [Vertex] = (0..<24).map { i in Vertex(position: p[i], color: colors[i]) }

            // Indices: CW outward (derived from a known-good 8-vertex cube, mapped to 24-vertex layout)
            let idx: [UInt16] = [
                // FRONT  (0..3)
                0,3,2,  0,2,1,
                // RIGHT  (4..7)
                4,7,6,  4,6,5,
                // BACK   (8..11)
                8,11,10, 8,10,9,
                // LEFT   (12..15)
                12,15,14, 12,14,13,
                // TOP    (16..19)
                16,17,18, 16,18,19,
                // BOTTOM (20..23)
                20,21,22, 20,22,23,
            ]

            return Mesh(vertices: verts, indices: idx)
    }
    
    public static func plane(width: Float = 1, depth: Float = 1,
                             segmentsX: Int = 1, segmentsZ: Int = 1) -> Mesh {
        precondition(segmentsX >= 1 && segmentsZ >= 1)
        
        let hx = width * 0.5
        let hz = depth * 0.5
        let nx = segmentsX + 1
        let nz = segmentsZ + 1

        var vertices: [Vertex] = []
        vertices.reserveCapacity(nx * nz)

        for z in 0..<nz {
            let tz = Float(z) / Float(segmentsZ)           // 0..1
            let posZ = -hz + tz * depth                    // from -hz to +hz
            for x in 0..<nx {
                let tx = Float(x) / Float(segmentsX)
                let posX = -hx + tx * width
                let col = Vector3(tx, 1 - max(tx, tz), tz)
                vertices.append(.init(position: .init(posX, 0, posZ), color: col))
            }
        }

        var indices: [UInt16] = []
        indices.reserveCapacity(segmentsX * segmentsZ * 6)

        for z in 0..<segmentsZ {
            for x in 0..<segmentsX {
                let a = UInt16(z * nx + x)
                let b = UInt16(z * nx + x + 1)
                let c = UInt16((z + 1) * nx + x + 1)
                let d = UInt16((z + 1) * nx + x)
                // two triangles for each cell (CCW)
                indices += [a, b, c,  a, c, d]
            }
        }

        return Mesh(vertices: vertices, indices: indices)
    }
}

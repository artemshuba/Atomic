import Foundation

public extension Mesh {
    static func generateBox(width: Float, height: Float, depth: Float) -> Mesh {
        let w = width / 2
        let h = height / 2
        let d = depth / 2
        
        // 8 corners
        let p0 = Vector3(-w, -h,  d)
        let p1 = Vector3( w, -h,  d)
        let p2 = Vector3( w,  h,  d)
        let p3 = Vector3(-w,  h,  d)
        let p4 = Vector3(-w, -h, -d)
        let p5 = Vector3( w, -h, -d)
        let p6 = Vector3( w,  h, -d)
        let p7 = Vector3(-w,  h, -d)
        
        // Normals
        let front  = Vector3( 0,  0,  1)
        let back   = Vector3( 0,  0, -1)
        let left   = Vector3(-1,  0,  0)
        let right  = Vector3( 1,  0,  0)
        let top    = Vector3( 0,  1,  0)
        let bottom = Vector3( 0, -1,  0)
        
        // UVs
        let uv00 = Vector2(0, 1)
        let uv10 = Vector2(1, 1)
        let uv01 = Vector2(0, 0)
        let uv11 = Vector2(1, 0)
        
        let color = Vector3(1, 1, 1)
        
        let vertices: [Vertex] = [
            // Front
            Vertex(position: p0, color: color, normal: front, uv: uv00),
            Vertex(position: p1, color: color, normal: front, uv: uv10),
            Vertex(position: p2, color: color, normal: front, uv: uv11),
            Vertex(position: p3, color: color, normal: front, uv: uv01),
            
            // Back
            Vertex(position: p5, color: color, normal: back, uv: uv00),
            Vertex(position: p4, color: color, normal: back, uv: uv10),
            Vertex(position: p7, color: color, normal: back, uv: uv11),
            Vertex(position: p6, color: color, normal: back, uv: uv01),
            
            // Left
            Vertex(position: p4, color: color, normal: left, uv: uv00),
            Vertex(position: p0, color: color, normal: left, uv: uv10),
            Vertex(position: p3, color: color, normal: left, uv: uv11),
            Vertex(position: p7, color: color, normal: left, uv: uv01),
            
            // Right
            Vertex(position: p1, color: color, normal: right, uv: uv00),
            Vertex(position: p5, color: color, normal: right, uv: uv10),
            Vertex(position: p6, color: color, normal: right, uv: uv11),
            Vertex(position: p2, color: color, normal: right, uv: uv01),
            
            // Top
            Vertex(position: p3, color: color, normal: top, uv: uv00),
            Vertex(position: p2, color: color, normal: top, uv: uv10),
            Vertex(position: p6, color: color, normal: top, uv: uv11),
            Vertex(position: p7, color: color, normal: top, uv: uv01),
            
            // Bottom
            Vertex(position: p4, color: color, normal: bottom, uv: uv00),
            Vertex(position: p5, color: color, normal: bottom, uv: uv10),
            Vertex(position: p1, color: color, normal: bottom, uv: uv11),
            Vertex(position: p0, color: color, normal: bottom, uv: uv01),
        ]
        
        let indices: [UInt32] = [
            0, 1, 2, 2, 3, 0,       // Front
            4, 5, 6, 6, 7, 4,       // Back
            8, 9, 10, 10, 11, 8,    // Left
            12, 13, 14, 14, 15, 12, // Right
            16, 17, 18, 18, 19, 16, // Top
            20, 21, 22, 22, 23, 20  // Bottom
        ]
        
        return Mesh(vertices: vertices, indices: indices)
    }
}

//
//  Primitives.swift
//  AtomicBase
//
//  Created by Artem Shuba on 31/08/2025.
//

import Foundation

/// Factory functions for built-in primitive ``Mesh`` shapes (CCW winding, per-face normals, UVs).
public enum Primitives {
    /// A unit triangle in the XY plane facing `+Z`.
    public static func triangle() -> Mesh {
        let v: [Vertex] = [
            .init(position: .init( 0,  1, 0), color: .init(1, 0, 0), normal: .init(0, 0, 1), uv: .init(0.5, 1)),   // top
            .init(position: .init(-1, -1, 0), color: .init(0, 1, 0), normal: .init(0, 0, 1), uv: .init(0, 0)),   // bottom-left
            .init(position: .init( 1, -1, 0), color: .init(0, 0, 1), normal: .init(0, 0, 1), uv: .init(1, 0)),   // bottom-right
        ]
        // CCW winding (top → left → right)
        let i: [UInt32] = [0, 1, 2]
        return Mesh(vertices: v, indices: i)
    }
    
    /// A square in the XY plane (side `size`) facing `+Z`.
    public static func quad(size: Float = 1) -> Mesh {
        let h = size * 0.5
        // CCW: (−x,−y) → (−x,+y) → (+x,+y) → (+x,−y)
        let v: [Vertex] = [
            .init(position: .init(-h, -h, 0), color: .init(1, 0, 0), normal: .init(0, 0, 1), uv: .init(0, 0)), // 0
            .init(position: .init(-h,  h, 0), color: .init(0, 1, 0), normal: .init(0, 0, 1), uv: .init(0, 1)), // 1
            .init(position: .init( h,  h, 0), color: .init(0, 0, 1), normal: .init(0, 0, 1), uv: .init(1, 1)), // 2
            .init(position: .init( h, -h, 0), color: .init(1, 1, 0), normal: .init(0, 0, 1), uv: .init(1, 0)), // 3
        ]
        let i: [UInt32] = [
            0, 2, 1,  // upper triangle (0->2->1 is CCW)
            0, 3, 2,  // lower triangle (0->3->2 is CCW)
        ]
        return Mesh(vertices: v, indices: i)
    }
    /// A cube centered at the origin with edge length `size`.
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

        // Per-face normals
        let normals: [Vector3] = [
            .init(0,0,1),  // front  +Z
            .init(1,0,0),  // right  +X
            .init(0,0,-1), // back   -Z
            .init(-1,0,0), // left   -X
            .init(0,1,0),  // top    +Y
            .init(0,-1,0), // bottom -Y
        ]
        var faceNormals: [Vector3] = []
        faceNormals.reserveCapacity(24)
        for f in 0..<6 { for _ in 0..<4 { faceNormals.append(normals[f]) } }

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

        // UV coordinates for each face (0,0 to 1,1)
        let uvs: [Vector2] = [
            .init(0,0), .init(0,1), .init(1,1), .init(1,0), // front
            .init(0,0), .init(0,1), .init(1,1), .init(1,0), // right
            .init(0,0), .init(0,1), .init(1,1), .init(1,0), // back
            .init(0,0), .init(0,1), .init(1,1), .init(1,0), // left
            .init(0,0), .init(0,1), .init(1,1), .init(1,0), // top
            .init(0,0), .init(0,1), .init(1,1), .init(1,0), // bottom
        ]

        let verts: [Vertex] = (0..<24).map { i in 
            Vertex(position: p[i], color: colors[i], normal: faceNormals[i], uv: uvs[i]) 
        }

        // Indices: CW outward (derived from a known-good 8-vertex cube, mapped to 24-vertex layout)
        let idx: [UInt32] = [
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
    
    /// A horizontal plane in the XZ ground plane (facing `+Y`), optionally subdivided.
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
                let uv = Vector2(tx, tz)
                let normal = Vector3(0, 1, 0) // Y-up normal
                vertices.append(.init(position: .init(posX, 0, posZ), color: col, normal: normal, uv: uv))
            }
        }

        var indices: [UInt32] = []
        indices.reserveCapacity(segmentsX * segmentsZ * 6)

        for z in 0..<segmentsZ {
            for x in 0..<segmentsX {
                let a = UInt32(z * nx + x)
                let b = UInt32(z * nx + x + 1)
                let c = UInt32((z + 1) * nx + x + 1)
                let d = UInt32((z + 1) * nx + x)
                // Two triangles per cell wound so the +Y (normal) side is front-facing
                // under the renderer's CCW front convention — a plane lit/shadowed from
                // above, matching its Y-up normal, instead of on its underside.
                indices += [a, c, b,  a, d, c]
            }
        }

        return Mesh(vertices: vertices, indices: indices)
    }

    /// A UV sphere built from latitude/longitude segments.
    public static func sphere(
        radius: Float = 1,
        latitudeSegments: Int = 32,
        longitudeSegments: Int = 64,
        color: Vector3 = Vector3(1, 1, 1)
    ) -> Mesh {
        precondition(radius > 0)
        precondition(latitudeSegments >= 3)
        precondition(longitudeSegments >= 3)
        precondition((latitudeSegments + 1) * (longitudeSegments + 1) <= Int(UInt32.max))

        var vertices: [Vertex] = []
        var indices: [UInt32] = []
        vertices.reserveCapacity((latitudeSegments + 1) * (longitudeSegments + 1))
        indices.reserveCapacity(latitudeSegments * longitudeSegments * 6)

        for latitude in 0...latitudeSegments {
            let v = Float(latitude) / Float(latitudeSegments)
            let phi = v * .pi
            let sinPhi = sin(phi)
            let cosPhi = cos(phi)

            for longitude in 0...longitudeSegments {
                let u = Float(longitude) / Float(longitudeSegments)
                let theta = u * .pi * 2
                let normal = Vector3(
                    sinPhi * cos(theta),
                    cosPhi,
                    sinPhi * sin(theta)
                )
                vertices.append(Vertex(
                    position: normal * radius,
                    color: color,
                    normal: normal,
                    uv: Vector2(u, 1 - v)
                ))
            }
        }

        let rowStride = longitudeSegments + 1
        for latitude in 0..<latitudeSegments {
            for longitude in 0..<longitudeSegments {
                let a = UInt32(latitude * rowStride + longitude)
                let b = UInt32(latitude * rowStride + longitude + 1)
                let c = UInt32((latitude + 1) * rowStride + longitude)
                let d = UInt32((latitude + 1) * rowStride + longitude + 1)

                indices += [a, b, c, b, d, c]
            }
        }

        return Mesh(vertices: vertices, indices: indices)
    }

    /// A cube-sphere: each of the 6 cube faces is a `subdivisions × subdivisions` grid spherified onto
    /// the sphere. Unlike ``sphere(radius:latitudeSegments:longitudeSegments:color:)`` (a UV sphere) it
    /// has no pole pinch and a near-even vertex distribution — better for planets and any sphere that
    /// needs uniform surface detail. Deterministic for a given `subdivisions`; per-face UVs in `0...1`;
    /// outward-facing.
    ///
    /// - Parameters:
    ///   - radius: sphere radius (> 0).
    ///   - subdivisions: grid cells per face edge (>= 1). Vertices = `6 * (subdivisions + 1)^2`.
    ///   - color: per-vertex color.
    public static func cubeSphere(
        radius: Float = 1,
        subdivisions: Int = 16,
        color: Vector3 = Vector3(1, 1, 1)
    ) -> Mesh {
        precondition(radius > 0)
        precondition(subdivisions >= 1)
        precondition(6 * (subdivisions + 1) * (subdivisions + 1) <= Int(UInt32.max))

        // Each face: (right, up) span the [-1,1]^2 cube face; `right × up` is the outward normal, so the
        // standard quad winding below is consistently front-facing across all six faces.
        let faces: [(right: Vector3, up: Vector3, normal: Vector3)] = [
            (Vector3(1, 0, 0), Vector3(0, 1, 0), Vector3(0, 0, 1)),   // +Z
            (Vector3(-1, 0, 0), Vector3(0, 1, 0), Vector3(0, 0, -1)), // -Z
            (Vector3(0, 0, -1), Vector3(0, 1, 0), Vector3(1, 0, 0)),  // +X
            (Vector3(0, 0, 1), Vector3(0, 1, 0), Vector3(-1, 0, 0)),  // -X
            (Vector3(1, 0, 0), Vector3(0, 0, -1), Vector3(0, 1, 0)),  // +Y
            (Vector3(1, 0, 0), Vector3(0, 0, 1), Vector3(0, -1, 0))   // -Y
        ]

        // Maps a point on the cube surface ([-1,1]^3) onto the unit sphere with a more even area
        // distribution than a plain normalize (Philip Nowell's cube-to-sphere mapping).
        func spherify(_ p: Vector3) -> Vector3 {
            let x2 = p.x * p.x, y2 = p.y * p.y, z2 = p.z * p.z
            return Vector3(
                p.x * (1 - y2 / 2 - z2 / 2 + y2 * z2 / 3).squareRoot(),
                p.y * (1 - z2 / 2 - x2 / 2 + z2 * x2 / 3).squareRoot(),
                p.z * (1 - x2 / 2 - y2 / 2 + x2 * y2 / 3).squareRoot())
        }

        var vertices: [Vertex] = []
        var indices: [UInt32] = []
        let perRow = subdivisions + 1
        vertices.reserveCapacity(6 * perRow * perRow)
        indices.reserveCapacity(6 * subdivisions * subdivisions * 6)

        for face in faces {
            let base = UInt32(vertices.count)
            for j in 0...subdivisions {
                let sv = Float(j) / Float(subdivisions)
                let v = sv * 2 - 1
                for i in 0...subdivisions {
                    let su = Float(i) / Float(subdivisions)
                    let u = su * 2 - 1
                    let cube = face.normal + face.right * u + face.up * v
                    let dir = spherify(cube)
                    vertices.append(Vertex(
                        position: dir * radius,
                        color: color,
                        normal: dir,
                        uv: Vector2(su, 1 - sv)))
                }
            }
            for j in 0..<subdivisions {
                for i in 0..<subdivisions {
                    let a = base + UInt32(j * perRow + i)
                    let b = base + UInt32(j * perRow + i + 1)
                    let c = base + UInt32((j + 1) * perRow + i)
                    let d = base + UInt32((j + 1) * perRow + i + 1)
                    indices += [a, b, c, b, d, c]
                }
            }
        }

        return Mesh(vertices: vertices, indices: indices)
    }

    /// A line-list mesh of grid lines on the XZ plane (for an editor floor grid).
    public static func grid(
        size: Float = 10,
        divisions: Int = 10,
        lineWidth: Float = 0.01,
        color: Vector3 = Vector3(0.55, 0.58, 0.60),
        majorLineEvery: Int? = nil,
        majorColor: Vector3 = Vector3(0.78, 0.80, 0.82)
    ) -> Mesh {
        precondition(size > 0)
        precondition(divisions >= 1)
        precondition(lineWidth > 0)

        let halfSize = size * 0.5
        let step = size / Float(divisions)
        let majorInterval = majorLineEvery ?? divisions
        let clampedLineWidth = min(lineWidth, step)
        var vertices: [Vertex] = []
        var indices: [UInt32] = []
        vertices.reserveCapacity((divisions + 1) * 8)
        indices.reserveCapacity((divisions + 1) * 12)

        for index in 0...divisions {
            let offset = -halfSize + Float(index) * step
            let isMajor = majorInterval > 0 && (index == 0 || index == divisions || index % majorInterval == 0)
            let lineColor = isMajor ? majorColor : color
            appendGridLine(
                from: Vector3(offset, 0, -halfSize),
                to: Vector3(offset, 0, halfSize),
                width: clampedLineWidth,
                color: lineColor,
                vertices: &vertices,
                indices: &indices
            )
            appendGridLine(
                from: Vector3(-halfSize, 0, offset),
                to: Vector3(halfSize, 0, offset),
                width: clampedLineWidth,
                color: lineColor,
                vertices: &vertices,
                indices: &indices
            )
        }

        return Mesh(vertices: vertices, indices: indices)
    }

    /// A line-list wireframe mesh of an axis-aligned box (for bounds/selection overlays).
    public static func bounds(
        _ bounds: AxisAlignedBoundingBox,
        lineWidth: Float = 0.03,
        color: Vector3 = Vector3(1.0, 0.82, 0.24)
    ) -> Mesh {
        precondition(lineWidth > 0)

        let halfWidth = lineWidth * 0.5
        var vertices: [Vertex] = []
        var indices: [UInt32] = []
        vertices.reserveCapacity(12 * 24)
        indices.reserveCapacity(12 * 36)

        for y in [bounds.min.y, bounds.max.y] {
            for z in [bounds.min.z, bounds.max.z] {
                appendCuboid(
                    min: Vector3(bounds.min.x, y - halfWidth, z - halfWidth),
                    max: Vector3(bounds.max.x, y + halfWidth, z + halfWidth),
                    color: color,
                    vertices: &vertices,
                    indices: &indices
                )
            }
        }

        for x in [bounds.min.x, bounds.max.x] {
            for z in [bounds.min.z, bounds.max.z] {
                appendCuboid(
                    min: Vector3(x - halfWidth, bounds.min.y, z - halfWidth),
                    max: Vector3(x + halfWidth, bounds.max.y, z + halfWidth),
                    color: color,
                    vertices: &vertices,
                    indices: &indices
                )
            }
        }

        for x in [bounds.min.x, bounds.max.x] {
            for y in [bounds.min.y, bounds.max.y] {
                appendCuboid(
                    min: Vector3(x - halfWidth, y - halfWidth, bounds.min.z),
                    max: Vector3(x + halfWidth, y + halfWidth, bounds.max.z),
                    color: color,
                    vertices: &vertices,
                    indices: &indices
                )
            }
        }

        return Mesh(vertices: vertices, indices: indices)
    }

    private static func appendGridLine(
        from start: Vector3,
        to end: Vector3,
        width: Float,
        color: Vector3,
        vertices: inout [Vertex],
        indices: inout [UInt32]
    ) {
        guard vertices.count <= Int(UInt32.max) - 4 else { return }

        let direction = end - start
        let length = sqrt(direction.x * direction.x + direction.z * direction.z)
        guard length > 0 else { return }

        let halfWidth = width * 0.5
        let perpendicular = Vector3(-direction.z / length * halfWidth, 0, direction.x / length * halfWidth)
        let normal = Vector3(0, 1, 0)
        let base = UInt32(vertices.count)

        vertices.append(Vertex(position: start + perpendicular, color: color, normal: normal, uv: Vector2(0, 0)))
        vertices.append(Vertex(position: end + perpendicular, color: color, normal: normal, uv: Vector2(1, 0)))
        vertices.append(Vertex(position: end - perpendicular, color: color, normal: normal, uv: Vector2(1, 1)))
        vertices.append(Vertex(position: start - perpendicular, color: color, normal: normal, uv: Vector2(0, 1)))
        indices.append(contentsOf: [base, base + 1, base + 2, base, base + 2, base + 3])
    }

    private static func appendCuboid(
        min: Vector3,
        max: Vector3,
        color: Vector3,
        vertices: inout [Vertex],
        indices: inout [UInt32]
    ) {
        guard vertices.count <= Int(UInt32.max) - 24 else { return }
        guard min.x < max.x, min.y < max.y, min.z < max.z else { return }

        let p: [Vector3] = [
            Vector3(min.x, min.y, max.z), Vector3(min.x, max.y, max.z), Vector3(max.x, max.y, max.z), Vector3(max.x, min.y, max.z),
            Vector3(max.x, min.y, max.z), Vector3(max.x, max.y, max.z), Vector3(max.x, max.y, min.z), Vector3(max.x, min.y, min.z),
            Vector3(max.x, min.y, min.z), Vector3(max.x, max.y, min.z), Vector3(min.x, max.y, min.z), Vector3(min.x, min.y, min.z),
            Vector3(min.x, min.y, min.z), Vector3(min.x, max.y, min.z), Vector3(min.x, max.y, max.z), Vector3(min.x, min.y, max.z),
            Vector3(min.x, max.y, max.z), Vector3(max.x, max.y, max.z), Vector3(max.x, max.y, min.z), Vector3(min.x, max.y, min.z),
            Vector3(min.x, min.y, min.z), Vector3(max.x, min.y, min.z), Vector3(max.x, min.y, max.z), Vector3(min.x, min.y, max.z),
        ]
        let normals: [Vector3] = [
            Vector3(0, 0, 1), Vector3(1, 0, 0), Vector3(0, 0, -1),
            Vector3(-1, 0, 0), Vector3(0, 1, 0), Vector3(0, -1, 0),
        ]
        let uvs = [
            Vector2(0, 0), Vector2(0, 1), Vector2(1, 1), Vector2(1, 0),
            Vector2(0, 0), Vector2(0, 1), Vector2(1, 1), Vector2(1, 0),
            Vector2(0, 0), Vector2(0, 1), Vector2(1, 1), Vector2(1, 0),
            Vector2(0, 0), Vector2(0, 1), Vector2(1, 1), Vector2(1, 0),
            Vector2(0, 0), Vector2(0, 1), Vector2(1, 1), Vector2(1, 0),
            Vector2(0, 0), Vector2(0, 1), Vector2(1, 1), Vector2(1, 0),
        ]

        let base = UInt32(vertices.count)
        for index in 0..<24 {
            vertices.append(Vertex(position: p[index], color: color, normal: normals[index / 4], uv: uvs[index]))
        }

        let localIndices: [UInt32] = [
            0,3,2, 0,2,1,
            4,7,6, 4,6,5,
            8,11,10, 8,10,9,
            12,15,14, 12,14,13,
            16,17,18, 16,18,19,
            20,21,22, 20,22,23,
        ]
        indices.append(contentsOf: localIndices.map { base + $0 })
    }
}

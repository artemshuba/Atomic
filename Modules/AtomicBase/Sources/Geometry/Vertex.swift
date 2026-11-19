//
//  Vertex.swift
//  AtomicBase
//
//  Created by Artem Shuba on 31/08/2025.
//

import Foundation

/// A single mesh vertex: object-space position, vertex color, normal, texture coordinates and an
/// optional authored tangent. 56 bytes, matching the Metal vertex descriptor.
public struct Vertex: Sendable, Equatable {
    /// Object-space vertex position.
    public var position: Vector3
    /// Per-vertex color, used when a material enables vertex coloring.
    public var color: Vector3
    /// Object-space vertex normal. Should point *outward* and agree with the triangle's
    /// counter-clockwise front-face winding (see ``Mesh``); shading uses this normal directly, so it
    /// can look plausible even when the winding is reversed — check the winding, not just the normal,
    /// when a surface culls wrong.
    public var normal: Vector3
    /// Primary texture coordinates (albedo / material maps).
    public var uv: Vector2
    /// Secondary texture coordinates, used for lightmaps. Defaults to `.zero` for meshes with no
    /// second UV set.
    public var uv1: Vector2
    /// Object-space tangent along increasing `uv.x`, with the bitangent's sign; ``VertexTangent/none``
    /// lets the renderer derive the frame from the UVs.
    public var tangent: VertexTangent

    /// Creates a mesh vertex.
    public init(
        position: Vector3,
        color: Vector3,
        normal: Vector3 = Vector3(0, 1, 0),
        uv: Vector2 = Vector2(0, 0),
        uv1: Vector2 = Vector2(0, 0),
        tangent: VertexTangent = .none
    ) {
        self.position = position
        self.color = color
        self.normal = normal
        self.uv = uv
        self.uv1 = uv1
        self.tangent = tangent
    }
}

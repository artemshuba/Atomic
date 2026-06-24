//
//  Mesh.swift
//  AtomicBase
//
//  Created by Artem Shuba on 31/08/2025.
//

import Foundation

/// Geometry data: a vertex buffer with optional `UInt32` indices. Identified by a stable ``id``
/// and a ``contentVersion`` so the renderer can cache GPU buffers and detect in-place edits.
public struct Mesh {
    /// Stable identity used as the GPU buffer cache key.
    public let id: UUID
    /// Vertex data. Mutating recomputes ``bounds`` and bumps ``contentVersion``.
    public var vertices: [Vertex] {
        didSet {
            bounds = AxisAlignedBoundingBox.enclosing(vertices: vertices)
            contentVersion &+= 1
        }
    }
    /// Triangle indices into ``vertices``; empty means non-indexed (sequential triples).
    public var indices: [UInt32] {
        didSet {
            contentVersion &+= 1
        }
    }
    /// Object-space bounds enclosing the current vertices, or `nil` when empty.
    public private(set) var bounds: AxisAlignedBoundingBox?
    /// Cache key component for GPU resources: `id` is stable mesh identity, while
    /// `contentVersion` changes whenever vertices or indices are mutated in place.
    public private(set) var contentVersion: UInt64 = 0

    /// Creates a mesh from vertices and optional `UInt32` indices.
    public init(id: UUID = UUID(), vertices: [Vertex], indices: [UInt32] = []) {
        self.id = id
        self.vertices = vertices
        self.indices = indices
        self.bounds = AxisAlignedBoundingBox.enclosing(vertices: vertices)
    }
}

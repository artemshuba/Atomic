//
//  Mesh.swift
//  AtomicFoundation
//
//  Created by Artem Shuba on 31/08/2025.
//

import Foundation

public struct Mesh {
    public let id: UUID
    public var vertices: [Vertex] {
        didSet {
            bounds = AxisAlignedBoundingBox.enclosing(vertices: vertices)
            contentVersion &+= 1
        }
    }
    public var indices: [UInt16] {
        didSet {
            contentVersion &+= 1
        }
    }
    public private(set) var bounds: AxisAlignedBoundingBox?
    /// Cache key component for GPU resources: `id` is stable mesh identity, while
    /// `contentVersion` changes whenever vertices or indices are mutated in place.
    public private(set) var contentVersion: UInt64 = 0

    public init(id: UUID = UUID(), vertices: [Vertex], indices: [UInt16] = []) {
        self.id = id
        self.vertices = vertices
        self.indices = indices
        self.bounds = AxisAlignedBoundingBox.enclosing(vertices: vertices)
    }
}

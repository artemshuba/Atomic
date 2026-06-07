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
        }
    }
    public var indices: [UInt16]
    public private(set) var bounds: AxisAlignedBoundingBox?

    public init(id: UUID = UUID(), vertices: [Vertex], indices: [UInt16] = []) {
        self.id = id
        self.vertices = vertices
        self.indices = indices
        self.bounds = AxisAlignedBoundingBox.enclosing(vertices: vertices)
    }
}

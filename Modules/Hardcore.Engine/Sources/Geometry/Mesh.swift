//
//  Mesh.swift
//  Hardcore.Engine
//
//  Created by Artem Shuba on 31/08/2025.
//

import Foundation

public struct Mesh {
    public var vertices: [Vertex]
    public var indices: [UInt16]
    
    public let id = UUID()
    
    public init(vertices: [Vertex], indices: [UInt16] = []) {
        self.vertices = vertices; self.indices = indices
    }
}

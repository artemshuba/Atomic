//
//  Vertex.swift
//  Hardcore.Engine
//
//  Created by Artem Shuba on 31/08/2025.
//

import Foundation

public struct Vertex {
    public var position: Vector3
    public var color: Vector3
    
    public init(position: Vector3, color: Vector3) {
        self.position = position; self.color = color
    }
}

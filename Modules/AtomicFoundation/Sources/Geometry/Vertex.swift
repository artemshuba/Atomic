//
//  Vertex.swift
//  AtomicFoundation
//
//  Created by Artem Shuba on 31/08/2025.
//

import Foundation

public struct Vertex: Sendable {
    public var position: Vector3
    public var color: Vector3
    public var normal: Vector3
    public var uv: Vector2
    
    public init(position: Vector3, color: Vector3, normal: Vector3 = Vector3(0, 1, 0), uv: Vector2 = Vector2(0, 0)) {
        self.position = position
        self.color = color
        self.normal = normal
        self.uv = uv
    }
}

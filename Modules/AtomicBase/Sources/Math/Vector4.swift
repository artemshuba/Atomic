//
//  Vector4.swift
//  AtomicBase
//
//  Created by Artem Shuba on 31/08/2025.
//

import Foundation

/// A 4-component single-precision vector, used as a homogeneous coordinate (`w = 1` for points,
/// `w = 0` for directions) when multiplying with a ``Matrix4x4``.
public struct Vector4: Sendable, Equatable {
    /// Vector components.
    public var x, y, z, w: Float
    
    /// Creates a vector from four components.
    public init(_ x: Float, _ y: Float, _ z: Float, _ w: Float) {
        self.x = x; self.y = y; self.z = z; self.w = w
    }
}

//
//  Vector2.swift
//  AtomicFoundation
//
//  Created by Artem Shuba on 27/01/2025.
//

import Foundation

public struct Vector2 : Sendable, Equatable {
    public var x: Float
    public var y: Float
    
    public static let zero: Vector2 = .init(0, 0)
    
    public init(_ x: Float, _ y: Float) {
        self.x = x
        self.y = y
    }
    
    public static func + (lhs: Vector2, rhs: Vector2) -> Vector2 {
        Vector2(lhs.x + rhs.x, lhs.y + rhs.y)
    }
    
    public static func - (lhs: Vector2, rhs: Vector2) -> Vector2 {
        Vector2(lhs.x - rhs.x, lhs.y - rhs.y)
    }
    
    public static prefix func - (v: Vector2) -> Vector2 {
        Vector2(-v.x, -v.y)
    }
    
    public static func * (lhs: Vector2, rhs: Float) -> Vector2 {
        Vector2(lhs.x * rhs, lhs.y * rhs)
    }
    
    public static func / (lhs: Vector2, rhs: Float) -> Vector2 {
        Vector2(lhs.x / rhs, lhs.y / rhs)
    }
    
    public func length() -> Float {
        sqrt(x*x + y*y)
    }
    
    public func normalized() -> Vector2 {
        let len = length()
        return len > 0 ? self / len : self
    }
    
    public static func dot(_ a: Vector2, _ b: Vector2) -> Float {
        a.x*b.x + a.y*b.y
    }
}

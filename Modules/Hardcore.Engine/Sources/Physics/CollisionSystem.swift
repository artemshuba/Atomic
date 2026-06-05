import Foundation

public struct TraceResult {
    public var fraction: Float // 0.0 to 1.0 (1.0 = no collision)
    public var endPos: Vector3 // Collision point or end point
    public var planeNormal: Vector3? // Normal of the surface hit
    public var startSolid: Bool
    public var allSolid: Bool
    
    public init(fraction: Float, endPos: Vector3, planeNormal: Vector3? = nil, startSolid: Bool = false, allSolid: Bool = false) {
        self.fraction = fraction
        self.endPos = endPos
        self.planeNormal = planeNormal
        self.startSolid = startSolid
        self.allSolid = allSolid
    }
}

public enum CollisionShape {
    case point
    case box(halfExtents: Vector3)
    case capsule(radius: Float, height: Float)
}

public protocol CollisionSystem {
    func trace(start: Vector3, end: Vector3, shape: CollisionShape) -> TraceResult
}

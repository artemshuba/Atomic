import Foundation

public class PhysicsWorld: CollisionSystem {
    private var systems: [CollisionSystem] = []
    
    public init() {}
    
    public func addSystem(_ system: CollisionSystem) {
        systems.append(system)
    }
    
    public func trace(start: Vector3, end: Vector3, shape: CollisionShape) -> TraceResult {
        var closestTrace = TraceResult(fraction: 1.0, endPos: end)
        
        for system in systems {
            let trace = system.trace(start: start, end: end, shape: shape)
            if trace.fraction < closestTrace.fraction {
                closestTrace = trace
            } else if trace.startSolid && !closestTrace.startSolid {
                // If we started solid in this system, it takes precedence?
                // Or maybe we should prioritize the earliest hit.
                // If fraction is 0, it's startSolid usually.
                closestTrace = trace
            }
        }
        
        return closestTrace
    }
}

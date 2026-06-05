import Foundation
import HardcoreEngine

public class TerrainSystem: Component {
    public var node: Node?
    
    private let player: Node
    private let chunkSize: Float = 32.0
    private let viewDistance: Int = 4 // Radius in chunks
    
    private var activeChunks: [String: TerrainChunk] = [:]
    
    public init(player: Node) {
        self.player = player
    }
    
    public func update(deltaTime: Float) {
        guard let node = node else { return }
        
        let playerX = Int(floor(player.position.x / chunkSize))
        let playerZ = Int(floor(player.position.z / chunkSize))
        
        var neededChunks: Set<String> = []
        
        // Determine needed chunks
        for x in (playerX - viewDistance)...(playerX + viewDistance) {
            for z in (playerZ - viewDistance)...(playerZ + viewDistance) {
                let key = "\(x)_\(z)"
                neededChunks.insert(key)
                
                if activeChunks[key] == nil {
                    // Create new chunk
                    let chunk = TerrainChunk(chunkX: x, chunkZ: z, size: chunkSize)
                    node.addChild(chunk)
                    activeChunks[key] = chunk
                    // print("Loaded chunk \(key)")
                }
            }
        }
        
        // Remove old chunks
        for (key, chunk) in activeChunks {
            if !neededChunks.contains(key) {
                chunk.removeFromParent()
                activeChunks.removeValue(forKey: key)
                // print("Unloaded chunk \(key)")
            }
        }
    }
}

extension TerrainSystem: CollisionSystem {
    public func trace(start: Vector3, end: Vector3, shape: CollisionShape) -> TraceResult {
        // Simple ray-heightmap intersection
        // We only check vertical collision with the terrain surface for now
        // For full collision (walls), we'd need to check horizontal steps too.
        
        // 1. Determine which chunk we are in
        // 2. Get height at current position
        // 3. If end.y < height, we hit the ground
        
        // For movement sliding, we need a normal.
        
        // Let's implement a simple step-based trace
        let direction = (end - start)
        let distance = direction.length()
        if distance < 0.001 {
            return TraceResult(fraction: 1.0, endPos: end, startSolid: false, allSolid: false)
        }
        
        let dir = direction.normalized()
        let steps = Int(ceil(distance / 0.5)) // Check every 0.5 units
        
        var currentPos = start
        
        for i in 0...steps {
            let t = Float(i) / Float(steps)
            let pos = start + direction * t
            
            let height = getHeight(at: pos)
            
            if pos.y < height {
                // Collision!
                let normal = getNormal(at: pos)
                
                // If we are at the very start (i==0), we are starting below terrain.
                if i == 0 {
                    // If we are not too deep, treat it as touching the surface
                    // This allows the physics system to gently push us out using the normal
                    let penetration = height - pos.y
                    if penetration < 0.5 {
                        // Return fraction 0, but NOT startSolid.
                        // Provide the surface point as endPos so we snap to it?
                        // Or just startPos?
                        // FPSController uses endPos + normal * epsilon.
                        // If we use startPos, we move up by epsilon.
                        // If we use surfacePos, we move to surface + epsilon.
                        // Surface pos is better.
                        let surfacePos = Vector3(pos.x, height, pos.z)
                        return TraceResult(fraction: 0.0, endPos: surfacePos, planeNormal: normal, startSolid: false, allSolid: false)
                    } else {
                        // Too deep, we are stuck
                        return TraceResult(fraction: 0.0, endPos: pos, planeNormal: normal, startSolid: true, allSolid: true)
                    }
                }
                
                // Normal collision
                // We hit the terrain at this step.
                // Refine point? For now just use pos.
                // Ideally we should interpolate between previous step and this step to find exact intersection.
                // But step is small (0.5).
                
                // Let's try to find exact intersection point between prevPos and pos
                let prevT = Float(max(0, i - 1)) / Float(steps)
                let prevPos = start + direction * prevT
                let prevHeight = getHeight(at: prevPos)
                
                // Line segment: prevPos (y > prevHeight) -> pos (y < height)
                // We want point where y = height(x,z).
                // Approx: linear interp of height.
                // Ray: P(u) = prevPos + (pos - prevPos) * u
                // Height: H(u) = prevHeight + (height - prevHeight) * u
                // Solve P(u).y = H(u)
                // prevPos.y + (pos.y - prevPos.y) * u = prevHeight + (height - prevHeight) * u
                // prevPos.y - prevHeight = u * (height - prevHeight - (pos.y - prevPos.y))
                // u = (prevPos.y - prevHeight) / ( (height - prevHeight) - (pos.y - prevPos.y) )
                
                let dyRay = pos.y - prevPos.y
                let dyTerrain = height - prevHeight
                let denom = dyTerrain - dyRay
                
                var exactPos = pos
                var exactT = t
                
                if abs(denom) > 0.001 {
                    let u = (prevPos.y - prevHeight) / denom
                    if u >= 0 && u <= 1 {
                        exactPos = prevPos + (pos - prevPos) * u
                        exactT = prevT + (t - prevT) * u
                    }
                }
                
                return TraceResult(fraction: exactT, endPos: exactPos, planeNormal: normal, startSolid: false, allSolid: false)
            }
        }
        
        return TraceResult(fraction: 1.0, endPos: end, startSolid: false, allSolid: false)
    }
    
    private func getHeight(at position: Vector3) -> Float {
        let chunkX = Int(floor(position.x / chunkSize))
        let chunkZ = Int(floor(position.z / chunkSize))
        let key = "\(chunkX)_\(chunkZ)"
        
        if let chunk = activeChunks[key] {
            let localX = position.x - chunk.position.x
            let localZ = position.z - chunk.position.z
            return chunk.getHeight(localX: localX, localZ: localZ)
        }
        
        return -1000 // No terrain
    }
    
    private func getNormal(at position: Vector3) -> Vector3 {
        // Finite difference
        let hL = getHeight(at: position + Vector3(-0.1, 0, 0))
        let hR = getHeight(at: position + Vector3(0.1, 0, 0))
        let hD = getHeight(at: position + Vector3(0, 0, -0.1))
        let hU = getHeight(at: position + Vector3(0, 0, 0.1))
        
        return Vector3(hL - hR, 2.0 * 0.1, hD - hU).normalized()
    }
}

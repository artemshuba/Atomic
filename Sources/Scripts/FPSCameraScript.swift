import Foundation
import HardcoreEngine

@MainActor
public class FPSCameraScript: Component {
    public weak var node: Node?
    private var collisionSystem: BSPCollision?
    
    // Physics
    private var velocity: Vector3 = Vector3(0, 0, 0)
    private let gravity: Float = 25.0 // ~800 quake units * 0.03
    private let moveSpeed: Float = 10.0 // ~320 quake units * 0.03
    private let jumpSpeed: Float = 8.0
    private let friction: Float = 6.0
    private let acceleration: Float = 10.0
    private var onGround: Bool = false
    
    // Input
    private var rotationX: Float = 0
    private var rotationY: Float = 0
    
    public init(collisionSystem: BSPCollision?) {
        self.collisionSystem = collisionSystem
    }
    
    public func update(deltaTime: Float) {
        guard let node = node else { return }
        let dt = deltaTime
        
        // 1. Rotation (Mouse Look)
        if Input.shared.isLeftMouseButtonPressed {
            let mouseDelta = Input.shared.getMouseDelta()
            let sensitivity: Float = 0.003
            
            rotationY += mouseDelta.x * sensitivity
            rotationX += mouseDelta.y * sensitivity
            
            // Clamp pitch
            rotationX = max(-Float.pi/2 + 0.1, min(Float.pi/2 - 0.1, rotationX))
            
            node.rotation = Vector3(rotationX, rotationY, 0)
        }
        
        // 2. Movement Input
        var wishDir = Vector3(0, 0, 0)
        let forward = Vector3(sin(rotationY), 0, cos(rotationY))
        let right = Vector3(cos(rotationY), 0, -sin(rotationY))
        
        if Input.shared.isKeyPressed(KeyCode.w) { wishDir = wishDir - forward }
        if Input.shared.isKeyPressed(KeyCode.s) { wishDir = wishDir + forward }
        if Input.shared.isKeyPressed(KeyCode.a) { wishDir = wishDir - right }
        if Input.shared.isKeyPressed(KeyCode.d) { wishDir = wishDir + right }
        
        if wishDir.length() > 0.001 {
            wishDir = wishDir.normalized()
            print("WishDir: \(wishDir)")
        }
        
        // 3. Apply Physics
        applyFriction(dt: dt)
        accelerate(wishDir: wishDir, wishSpeed: moveSpeed, accel: acceleration, dt: dt)
        
        // Gravity
        if !onGround {
            velocity.y -= gravity * dt
        }
        
        // Jump
        if onGround && Input.shared.isKeyPressed(KeyCode.space) {
            velocity.y = jumpSpeed
            onGround = false
            print("Jump!")
        }
        
        // 4. Move and Slide
        let timeStep = dt
        var timeLeft = timeStep
        var currentPos = node.position
        
        // Perform move
        // We split the move into small steps if needed, but for now just one slide loop
        // Quake uses "ClipVelocity" to slide against planes
        
        var planes: [Vector3] = []
        var bumpCount = 0
        
        // Assume we want to move full distance
        var moveDelta = velocity * dt
        
        // Ground check before moving?
        // Actually, trace downwards to check ground state for next frame
        checkGround()
        
        for _ in 0..<4 { // Max 4 bumps
            if moveDelta.length() < 0.001 { break }
            
            // Trace player hull (Hull 1 or 2). Using 1 for now (ClipNode)
            // If collision system is missing, just move
            guard let sys = collisionSystem else {
                currentPos = currentPos + moveDelta
                break
            }
            
            let trace = sys.trace(start: currentPos, end: currentPos + moveDelta, hull: 1)
            
            // Move to collision
            if trace.startSolid {
                print("Stuck in solid! Fraction: \(trace.fraction) at pos: \(currentPos)")
            }
            if trace.fraction < 1.0 {
                print("Trace hit: \(trace.fraction) (StartSolid: \(trace.startSolid)) at pos: \(currentPos)")
            }
            
            if trace.fraction > 0 {
                currentPos = trace.endPos
                // Move slightly less to avoid getting stuck?
                // Quake moves to endPos.
            }
            
            if trace.fraction == 1.0 {
                break // Moved full distance
            }
            
            // We hit something
            timeLeft -= timeLeft * trace.fraction
            
            if let normal = trace.planeNormal {
                planes.append(normal)
                print("Hit plane: \(normal), fraction: \(trace.fraction)")
                
                // Clip velocity against plane
                // velocity = velocity - normal * dot(velocity, normal)
                // But we also need to handle "overbounce" or getting stuck in corners (multiple planes)
                
                // Simple slide:
                let backoff: Float = 1.001
                let d = Vector3.dot(moveDelta, normal)
                // moveDelta = moveDelta - normal * d * backoff
                
                // Update actual velocity for next frame
                let velD = Vector3.dot(velocity, normal)
                if velD < 0 {
                    velocity = velocity - normal * velD
                }
                
                // Project velocity
                let dot = Vector3.dot(velocity, normal)
                velocity = velocity - normal * dot
                
                // Nudge position slightly off the surface to prevent getting stuck
                // Quake uses 1/32 units (~0.03125).
                // Our scale is 0.03, so 0.03125 * 0.03 ~= 0.001
                // 0.002 was not enough. Try 0.01 (1cm).
                let epsilon: Float = 0.01
                currentPos = trace.endPos + normal * epsilon
                
                // If we hit a floor (normal.y > 0.7), we are grounded
                if normal.y > 0.7 {
                    onGround = true
                }
                
                // Update remaining moveDelta
                let remD = Vector3.dot(moveDelta, normal)
                moveDelta = moveDelta - normal * remD
            }
            
            bumpCount += 1
        }
        
        node.position = currentPos
    }
    
    private func applyFriction(dt: Float) {
        if !onGround { return }
        
        let speed = velocity.length()
        if speed < 0.1 {
            velocity = Vector3(0, 0, 0)
            return
        }
        
        let drop = speed * friction * dt
        let newSpeed = max(0, speed - drop)
        velocity = velocity * (newSpeed / speed)
    }
    
    private func accelerate(wishDir: Vector3, wishSpeed: Float, accel: Float, dt: Float) {
        let currentSpeed = Vector3.dot(velocity, wishDir)
        let addSpeed = wishSpeed - currentSpeed
        if addSpeed <= 0 { return }
        
        let accelSpeed = min(addSpeed, wishSpeed * accel * dt)
        velocity = velocity + wishDir * accelSpeed
    }
    
    private func checkGround() {
        guard let node = node else { return }
        guard let sys = collisionSystem else { return }
        
        let start = node.position
        let end = start - Vector3(0, 0.1, 0) // Check 10cm down
        
        let trace = sys.trace(start: start, end: end, hull: 1)
        
        if trace.fraction < 1.0 && (trace.planeNormal?.y ?? 0) > 0.7 {
            onGround = true
        } else {
            onGround = false
        }
    }
}

import Foundation
import HardcoreEngine
import Metal

@MainActor
public class FPSController: ComponentAttachable {
    public var node: Node?
    
    // Player Physics
    private let playerShape: CollisionShape = .box(halfExtents: Vector3(0.5, 0.9, 0.5))
    private var velocity: Vector3 = .zero
    private let gravity: Float = 25.0 // ~800 quake units * 0.03
    private let moveSpeed: Float = 10.0 // ~320 quake units * 0.03
    private let jumpSpeed: Float = 8.0
    private let friction: Float = 6.0
    private let acceleration: Float = 10.0
    private var onGround: Bool = false
    
    private let eyeHeight: Float
    
    // Input
    private var rotationX: Float = 0
    private var rotationY: Float = 0
    private var collisionSystem: CollisionSystem?
    
    // Weapon
    private var currentWeapon: Weapon?
    
    public init(collisionSystem: CollisionSystem?, device: MTLDevice?, eyeHeight: Float = 1.6) {
        self.collisionSystem = collisionSystem
        self.eyeHeight = eyeHeight
        
        // Equip default weapon
        self.currentWeapon = RocketLauncher(collisionSystem: collisionSystem, device: device)
    }
    
    public func onAttach() {
        if let node = node, let weapon = currentWeapon {
            weapon.equip(on: node)
        }
    }
    
    public func update(deltaTime: Float) {
        guard let node = node else { return }

        currentWeapon?.update(deltaTime: deltaTime)
        
        let dt = deltaTime
        
        if Input.shared.isLeftMouseButtonPressed {
            let mouseDelta = Input.shared.getMouseDelta()
            let sensitivity: Float = 0.003
            
            rotationY += mouseDelta.x * sensitivity
            rotationX += mouseDelta.y * sensitivity
            
            // Clamp pitch
            rotationX = max(-Float.pi/2 + 0.1, min(Float.pi/2 - 0.1, rotationX))
            
            node.rotation = Vector3(rotationX, rotationY, 0)
            
            if let weapon = currentWeapon, let sys = collisionSystem {
                _ = weapon.fire(from: node.position, direction: node.forward, collisionSystem: sys)
            }
        }
        
        var wishDir = Vector3(0, 0, 0)
        var forward = Vector3(node.forward.x, 0, node.forward.z)
        if forward.length() > 0.001 {
            forward = forward.normalized()
        }
        var right = Vector3(node.right.x, 0, node.right.z)
        if right.length() > 0.001 {
            right = right.normalized()
        }
        
        if Input.shared.isKeyPressed(KeyCode.w) { wishDir = wishDir + forward }
        if Input.shared.isKeyPressed(KeyCode.s) { wishDir = wishDir - forward }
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
        
        let timeStep = dt
        var timeLeft = timeStep
        var collisionOrigin = node.position - Vector3(0, eyeHeight, 0)
        
        // Perform movement from the clip-hull origin. In BSP maps this is the Quake
        // collision origin; the camera node is stored separately at eye height.
        
        var planes: [Vector3] = []
        var bumpCount = 0
        
        // Assume we want to move full distance
        var moveDelta = velocity * dt
        
        // Ground check before moving?
        // Actually, trace downwards to check ground state for next frame
        checkGround()
        
        for _ in 0..<4 { // Max 4 bumps
            if moveDelta.length() < 0.001 { break }
            
            guard let sys = collisionSystem else {
                collisionOrigin = collisionOrigin + moveDelta
                break
            }

            var trace = sys.trace(start: collisionOrigin, end: collisionOrigin + moveDelta, shape: playerShape)
            
            // Move to collision
            if trace.startSolid {
                print("Stuck in solid! Fraction: \(trace.fraction) at pos: \(collisionOrigin)")
                // Try to nudge up?
                collisionOrigin.y += 0.1
                trace = sys.trace(start: collisionOrigin, end: collisionOrigin + moveDelta, shape: playerShape)
            }
            
            if trace.fraction > 0 {
                collisionOrigin = trace.endPos
            }
            
            if trace.fraction == 1.0 {
                break // Moved full distance
            }
            
            // We hit something
            timeLeft -= timeLeft * trace.fraction
            
            if let normal = trace.planeNormal {
                planes.append(normal)
                
                // Update actual velocity for next frame
                let velD: Float = Vector3.dot(velocity, normal)
                if velD < 0 {
                    velocity = velocity - normal * velD
                }
                
                // Project velocity
                let dot = Vector3.dot(velocity, normal)
                velocity = velocity - normal * dot
                
                // Nudge position slightly off the surface to prevent getting stuck
                let epsilon: Float = 0.01
                collisionOrigin = trace.endPos + normal * epsilon
                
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
        
        node.position = collisionOrigin + Vector3(0, eyeHeight, 0)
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
        
        let start = node.position - Vector3(0, eyeHeight, 0)
        let end = start - Vector3(0, 0.1, 0) // Check 10cm down
        
        let trace = sys.trace(start: start, end: end, shape: .hull(1))
        
        if trace.fraction < 1.0 && (trace.planeNormal?.y ?? 0) > 0.7 {
            onGround = true
        } else {
            onGround = false
        }
    }
}

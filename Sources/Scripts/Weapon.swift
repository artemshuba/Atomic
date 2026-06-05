import Foundation
import HardcoreEngine
import Metal

public protocol Weapon: AnyObject {
    var node: Node { get }
    var name: String { get }
    var damage: Float { get }
    var fireRate: Float { get } // Shots per second
    
    func equip(on parent: Node)
    func unequip()
    func update(deltaTime: Float)
    func fire(from origin: Vector3, direction: Vector3, collisionSystem: CollisionSystem) -> Bool
}

public class RocketLauncher: Weapon {
    public let node: Node
    public let name: String = "Rocket Launcher"
    public let damage: Float = 100.0
    public let fireRate: Float = 1.0 // 1s cooldown
    
    private var cooldownTimer: Float = 0.0
    private let recoilOffset: Float = 0.2
    private var currentRecoil: Float = 0.0
    private let originalPosition: Vector3
    
    private let collisionSystem: CollisionSystem?
    private let device: MTLDevice?
    
    public init(collisionSystem: CollisionSystem?, device: MTLDevice?) {
        self.node = Node(name: "WeaponNode")
        self.collisionSystem = collisionSystem
        self.device = device
        
        // Load MDL
        do {
            let path = Bundle.main.path(forResource: "v_rock", ofType: "mdl", inDirectory: "Models") 
                ?? Bundle.main.path(forResource: "v_rock", ofType: "mdl")
                ?? "Sources/Resources/v_rock.mdl" // Fallback for raw path
                
            let model = try QuakeLoader.load(from: path)
            let mesh = QuakeToMeshConverter.convert(model: model, frameIndex: 0)
            var material: Material?
            
            // Load Texture (Skin 0)
            if let skin = model.skins.first, let device = device {
                let width = Int(model.header.skinWidth)
                let height = Int(model.header.skinHeight)
                var rgbaData = Data(capacity: width * height * 4)
                
                for i in 0..<(width * height) {
                    let colorIndex = skin.data[i]
                    let (r, g, b, a) = QuakePalette.getColor(index: colorIndex)
                    rgbaData.append(contentsOf: [r, g, b, a]) // RGBA for .rgba8Unorm
                }
                
                let loader = TextureLoader(device: device)
                // We need to create texture from raw bytes.
                // TextureLoader has createTexture(from bytes: ...)
                // But it takes UnsafeRawPointer.
                // We can use withUnsafeBytes on Data.
                
                rgbaData.withUnsafeBytes { (buffer: UnsafeRawBufferPointer) in
                    if let baseAddress = buffer.baseAddress {
                        if let texture = loader.createTexture(from: baseAddress, width: width, height: height) {
                            material = TextureMaterial(diffuse: texture)
                        }
                    }
                }
            }
            
            let meshComponent = MeshComponent(mesh: mesh, material: material)
            self.node.addComponent(meshComponent)
            
            // Adjust position for v_rock.mdl
            self.node.scale = Vector3(0.03, 0.03, 0.03)
            self.node.rotation = Vector3(0, Float.pi/2, 0)
            
        } catch {
            print("Failed to load v_rock.mdl: \(error)")
            // Fallback to box
            let mesh = Mesh.generateBox(width: 0.1, height: 0.1, depth: 0.4)
            let meshComponent = MeshComponent(mesh: mesh)
            self.node.addComponent(meshComponent)
        }
        
        self.originalPosition = Vector3(0.2, -0.2, -0.4) // Adjust as needed
        self.node.position = self.originalPosition
    }
    
    public func equip(on parent: Node) {
        parent.addChild(node)
    }
    
    public func unequip() {
        node.removeFromParent()
    }
    
    public func update(deltaTime: Float) {
        if cooldownTimer > 0 {
            cooldownTimer -= deltaTime
        }
        
        // Recoil
        if currentRecoil > 0 {
            currentRecoil = max(0, currentRecoil - deltaTime * 2.0)
            // Weapon position is relative to the camera parent; +Z moves it back.
            let recoilVec = Vector3(0, 0, currentRecoil * 0.1)
            node.position = originalPosition + recoilVec
        }
    }
    
    public func fire(from origin: Vector3, direction: Vector3, collisionSystem: CollisionSystem) -> Bool {
        if cooldownTimer > 0 { return false }
        
        cooldownTimer = 1.0 / fireRate
        currentRecoil = recoilOffset
        
        print("Fired Rocket!")
        
        // Spawn Projectile
        let projectileNode = Node(name: "Rocket")
        // Start slightly forward to avoid hitting self/player
        projectileNode.position = origin + direction * 0.5
        
        // Add mesh to projectile (missile.mdl or box)
        do {
             let path = Bundle.main.path(forResource: "missile", ofType: "mdl", inDirectory: "Models") 
                ?? Bundle.main.path(forResource: "missile", ofType: "mdl")
                ?? "Sources/Resources/missile.mdl"
            let model = try QuakeLoader.load(from: path)
            let mesh = QuakeToMeshConverter.convert(model: model)
            var material: Material?
            
            // Load Texture (Skin 0)
            if let skin = model.skins.first, let device = device {
                let width = Int(model.header.skinWidth)
                let height = Int(model.header.skinHeight)
                var rgbaData = Data(capacity: width * height * 4)
                
                for i in 0..<(width * height) {
                    let colorIndex = skin.data[i]
                    let (r, g, b, a) = QuakePalette.getColor(index: colorIndex)
                    rgbaData.append(contentsOf: [r, g, b, a])
                }
                
                let loader = TextureLoader(device: device)
                rgbaData.withUnsafeBytes { (buffer: UnsafeRawBufferPointer) in
                    if let baseAddress = buffer.baseAddress {
                        if let texture = loader.createTexture(from: baseAddress, width: width, height: height) {
                            material = TextureMaterial(diffuse: texture)
                        }
                    }
                }
            }
            
            let meshComp = MeshComponent(mesh: mesh, material: material)
            projectileNode.addComponent(meshComp)
            projectileNode.scale = Vector3(0.03, 0.03, 0.03)
            
            // Initial rotation handled by Projectile.launch
            
        } catch {
            let mesh = Mesh.generateBox(width: 0.1, height: 0.1, depth: 0.3)
            let meshComp = MeshComponent(mesh: mesh)
            projectileNode.addComponent(meshComp)
        }
        
        let projectile = Projectile(speed: 20.0, damage: damage, collisionSystem: collisionSystem)
        projectileNode.addComponent(projectile)
        projectile.launch(from: projectileNode.position, direction: direction)
        
        // Add to scene root?
        // We need access to scene root.
        // `node` is child of Camera. Camera is child of Player? Or Scene Root?
        // `node.parent` is Camera. `node.parent.parent`...
        // We can traverse up to find root.
        var root = node.parent
        while root?.parent != nil {
            root = root?.parent
        }
        
        if let root = root {
            root.addChild(projectileNode)
        } else {
            print("Error: Could not find scene root to spawn projectile")
        }
        
        return true
    }
}

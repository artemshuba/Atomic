import Foundation
import Metal

public class SolarSystemLevel: Level {
    public var scene: Scene
    public var collisionSystem: CollisionSystem?
    
    private let device: MTLDevice
    
    public init(device: MTLDevice) {
        self.device = device
        let root = Node(name: "SolarSystemRoot")
        self.scene = Scene(root: root)
        
        // Dummy collision system for now
        self.collisionSystem = PhysicsWorld()
        
        setupSolarSystem()
    }
    
    private func setupSolarSystem() {
        let root = scene.root
        let textureLoader = TextureLoader(device: device)
        
        // Sun
        let sunNode = Node(name: "Sun")
        sunNode.scale = Vector3(5, 5, 5) // Big sun
        let sunMaterial = BasicMaterial(color: Vector3(1, 1, 0.8), isEmissive: true) // Yellowish
        sunNode.addComponent(MeshComponent(mesh: Mesh.generateSphere(radius: 1, rings: 32, sectors: 32), material: sunMaterial))
        
        // Sun Light
        let sunLight = LightComponent(type: .point, color: Vector3(1, 1, 0.9), intensity: 2000.0, range: 1000.0)
        sunNode.addComponent(sunLight)
        
        root.addChild(sunNode)
        
        // Earth
        let earthNode = Node(name: "Earth")
        earthNode.position = Vector3(30, 0, 0)
        earthNode.scale = Vector3(1, 1, 1)
        
        // Load Earth Textures
        var earthDiffuse: MTLTexture?
        var earthSpecular: MTLTexture?
        var earthNormal: MTLTexture?
        
        do {
            if let url = Bundle.main.url(forResource: "2k_earth_daymap", withExtension: "jpg") {
                earthDiffuse = try textureLoader.loadTexture(from: url)
            } else {
                print("Failed to find 2k_earth_daymap.jpg")
            }
            
            if let url = Bundle.main.url(forResource: "2k_earth_specular_map", withExtension: "tif") {
                earthSpecular = try textureLoader.loadTexture(from: url)
            }
            
            if let url = Bundle.main.url(forResource: "2k_earth_normal_map", withExtension: "tif") {
                earthNormal = try textureLoader.loadTexture(from: url)
            }
        } catch {
            print("Failed to load Earth textures: \(error)")
        }
        
        let earthMaterial = TextureMaterial(diffuse: earthDiffuse, specular: earthSpecular, normal: earthNormal)
        
        earthNode.addComponent(MeshComponent(mesh: Mesh.generateSphere(radius: 1, rings: 32, sectors: 32), material: earthMaterial))
        earthNode.addComponent(OrbitComponent(center: Vector3(0, 0, 0), radius: 30, speed: 0.5, axis: Vector3(0, 1, 0)))
        earthNode.addComponent(OrbitComponent(center: Vector3(0, 0, 0), radius: 30, speed: 0.1, axis: Vector3(0, 1, 0)))
        earthNode.addComponent(RotationComponent(speed: Vector3(0, 0.2, 0)))
        scene.root.addChild(earthNode)
        
        // Sky Sphere
        let skyNode = Node(name: "Sky")
        skyNode.scale = Vector3(-500, 500, 500)
        
        let skyMaterial = ProceduralSkyMaterial()
        skyNode.addComponent(MeshComponent(mesh: Mesh.generateSphere(radius: 1, rings: 32, sectors: 32), material: skyMaterial))
        scene.root.addChild(skyNode)
        
        // Planets (Slower speeds)
        let mercury = createPlanet(name: "Mercury", radius: 0.38, distance: 10, speed: 0.3, color: Vector3(0.7, 0.7, 0.7), parent: scene.root)
        let venus = createPlanet(name: "Venus", radius: 0.95, distance: 15, speed: 0.24, color: Vector3(0.9, 0.7, 0.5), parent: scene.root)
        // The original code had a duplicate Earth (one textured, one basic).
        // The textured Earth is `earthNode` created above.
        // This line is removed to avoid duplication:
        // let earth = createPlanet(name: "Earth", radius: 1.0, distance: 20, speed: 1.0, color: Vector3(0.2, 0.4, 0.8), parent: scene.root)
        
        let mars = createPlanet(name: "Mars", radius: 0.53, distance: 25, speed: 0.16, color: Vector3(0.8, 0.3, 0.2), parent: scene.root)
        let jupiter = createPlanet(name: "Jupiter", radius: 11.2, distance: 40, speed: 0.08, color: Vector3(0.8, 0.6, 0.4), parent: scene.root)
        let saturn = createPlanet(name: "Saturn", radius: 9.45, distance: 60, speed: 0.06, color: Vector3(0.9, 0.8, 0.6), parent: scene.root)
        
        // Moon (Attach to earthNode)
        let _ = createPlanet(name: "Moon", radius: 0.27, distance: 2.5, speed: 0.6, color: Vector3(0.6, 0.6, 0.6), parent: scene.root, centerNode: earthNode)
    }
    
    @discardableResult
    private func createPlanet(name: String, radius: Float, distance: Float, speed: Float, color: Vector3, parent: Node, centerNode: Node? = nil) -> Node {
        let planetNode = Node(name: name)
        planetNode.scale = Vector3(radius, radius, radius)
        let material = BasicMaterial(color: color, lightingEnabled: true)
        planetNode.addComponent(MeshComponent(mesh: Mesh.generateSphere(radius: 1, rings: 24, sectors: 24), material: material))
        
        // Orbit
        let center = centerNode?.position ?? .zero
        let orbit = OrbitComponent(center: center, radius: distance, speed: speed, centerNode: centerNode)
        planetNode.addComponent(orbit)
        
        // Self rotation
        planetNode.addComponent(RotationComponent(speed: Vector3(0, 1, 0)))
        
        parent.addChild(planetNode)
        return planetNode
    }
    
    public func update(deltaTime: Float) {
        scene.update(deltaTime)
    }
}

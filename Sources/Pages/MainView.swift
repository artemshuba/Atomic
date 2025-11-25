//
//  MainView.swift
//  DemoApp
//
//  Created by Artem Shuba on 24/08/2025.
//

import SwiftUI
import HardcoreEngine

struct MainView: View {
    private enum Demos: CaseIterable, CustomStringConvertible {
        case primitives
        case bsp
        
        var description: String {
            switch self {
            case .primitives:
                "Primitives"
            case .bsp:
                "BSP Map"
            }
        }
    }
    
    private let renderer: MetalRenderer
    private let engine: Engine
    
    @State
    private var selectedDemo: Demos = .primitives
    
    @State
    private var showInspector: Bool = true
    
    @State
    private var enableWireframe: Bool = false
    
    init() {
        renderer = try! MetalRenderer()
        engine = Engine(renderer: renderer)
        
        Task {
            await EngineVerification.runTests()
        }
    }
    
    var body: some View {
        EngineHostView(engine: engine, renderer: renderer)
            .inspector(isPresented: $showInspector) {
                List {
                    Section("Demo") {
                        Picker("Selected demo", selection: $selectedDemo) {
                            ForEach(Demos.allCases, id: \.self) { demo in
                                Text(demo.description)
                            }
                        }
                    }
                    
                    Section("Controls") {
                        Text("WASD to move")
                        Text("Mouse to look")
                        Text("Space/Shift to go up/down")
                    }
                    
                    Section("Wireframe") {
                        Toggle(isOn: $enableWireframe) {
                            Text("Enable Wireframe Mode")
                        }
                        .onChange(of: enableWireframe) { _, _ in
                            renderer.isWireframeModeEnabled = enableWireframe
                        }
                    }
                }
                .listStyle(.sidebar)
            }
            .onAppear {
                setupBasicScene()
            }
            .onChange(of: selectedDemo) { _, newDemo in
                switch newDemo {
                case .primitives:
                    setupBasicScene()
                case .bsp:
                    setupBSPScene()
                }
            }
    }
    
    private func setupBasicScene() {
        let root = Node(name: "Root")
        let scene = Scene(root: root)
        
        // Camera
        let cameraNode = Node(name: "Camera")
        cameraNode.position = Vector3(0, 0, 3)
        cameraNode.addComponent(CameraComponent())
        cameraNode.addComponent(FlyCameraScript())
        root.addChild(cameraNode)
        scene.activeCamera = cameraNode
        
        // Cube
        let cubeNode = Node(name: "Cube")
        let material = BasicMaterial(color: Vector3(1, 0.5, 0))
        cubeNode.addComponent(MeshComponent(mesh: Primitives.cube(), material: material))
        cubeNode.addComponent(RotationScript(speed: Vector3(0.5, 1.0, 0.0)))
        root.addChild(cubeNode)
        
        // Floor
        let floorNode = Node(name: "Floor")
        floorNode.position = Vector3(0, -2, 0)
        floorNode.scale = Vector3(10, 0.1, 10)
        let floorMaterial = BasicMaterial(color: Vector3(0.2, 0.2, 0.2))
        floorNode.addComponent(MeshComponent(mesh: Primitives.cube(), material: floorMaterial))
        root.addChild(floorNode)
        
        // Animate cube
        // We could add a rotation script here if we had one, or just let it be static
        
        engine.setScene(scene)
    }
    
    private func setupBSPScene() {
        let root = Node(name: "Root")
        let scene = Scene(root: root)
        
        // Camera
        let cameraNode = Node(name: "Camera")
        cameraNode.position = Vector3(0, 2, 0) // Start slightly up
        cameraNode.addComponent(CameraComponent())
        // Script added after map load
        root.addChild(cameraNode)
        scene.activeCamera = cameraNode
        
        engine.setScene(scene)
        
        // Load BSP
        Task {
            do {
                let bspMap = try await BSPLoader.loadMap(from: "dm1.bsp")
                
                // Scale down (Quake units are inches, 1 unit ~ 2.54cm. If 1 engine unit = 1m, scale should be ~0.0254)
                let scale: Float = 0.03
                
                await MainActor.run {
                    engine.setBSPMap(bspMap, scale: scale)
                    
                    let textureLoader = TextureLoader(device: renderer.device)
                    let mapNode = BSPLoader.createSceneNode(from: bspMap, textureLoader: textureLoader)
                    mapNode.scale = Vector3(scale, scale, scale)
                    
                    // Find player start
                    if let playerStart = bspMap.entities.first(where: { $0.classname == "info_player_start" }),
                       let origin = playerStart.origin {
                        
                        // Convert Quake origin to Metal coordinates using our converter
                        let metalOrigin = CoordinateSystemConverter.quakeToMetal(origin)
                        
                        // Apply scale
                        let cameraPos = metalOrigin * scale
                        print("Player Start Origin (Quake): \(origin)")
                        print("Player Start Metal: \(metalOrigin)")
                        print("Camera Pos (Scaled): \(cameraPos)")
                        
                        cameraNode.position = cameraPos
                        // Adjust for eye height.
                        // Try 1.0m to be safe (approx 33 units).
                        // Hull 1 floor is expanded by 24 units. We need > 24 units above origin.
                        cameraNode.position.y += 1.0
                        print("Final Camera Pos: \(cameraNode.position)")
                        
                        if let angle = playerStart.angle {
                            // Quake angle is yaw in degrees (0 = East/X, 90 = North/Y).
                            // Metal: 0 = -Z (Forward).
                            // We need to map this.
                            // Quake 0 (X) -> Metal -Z? No, Metal X is Right.
                            // Quake X is Forward. Metal -Z is Forward.
                            // So 0 degrees in Quake (Forward) should match 0 degrees in Metal (Forward)?
                            // Let's assume 0 is fine for now, or just let mouse look handle it.
                        }
                        
                        root.addChild(mapNode)
                        
                        // Add FPS Controller
                        let fpsScript = FPSCameraScript(collisionSystem: engine.collisionSystem)
                        cameraNode.addComponent(fpsScript)
                    } else {
                        root.addChild(mapNode)
                    }
                }
            } catch {
                print("Error loading BSP: \(error)")
            }
        }
    }
    
    private func updateCameraPosition() {
        // No-op, handled by FlyCameraScript
    }
}

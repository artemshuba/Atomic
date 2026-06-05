//
//  MainView.swift
//  DemoApp
//
//  Created by Artem Shuba on 24/08/2025.
//

import SwiftUI
import Foundation
import HardcoreEngine

struct MainView: View {
    private enum DemoType: String, CaseIterable, CustomStringConvertible {
        case primitives = "Primitives"
        case bspMap = "BSP Map"
        case terrain = "Terrain (Procedural)"
        case space = "Space (Solar System)"
        
        var description: String { rawValue }
    }
    
    @State private var runtime: EngineRuntime?
    
    @State
    private var selectedDemo: DemoType
    
    @State
    private var showInspector: Bool = true
    
    @State
    private var enableWireframe: Bool = false
    
    @State
    private var useRayTracing: Bool = false
    
    init() {
        _selectedDemo = State(initialValue: Self.startupDemo())
        // Renderer and engine are now initialized in setupRenderer()
        // Task for EngineVerification can remain, but it doesn't depend on renderer/engine
        Task {
            await EngineVerification.runTests()
        }
    }
    
    var body: some View {
        ZStack {
            // Game View
            if let runtime {
                EngineView(runtime: runtime)
                    .edgesIgnoringSafeArea(.all)
                    .id(ObjectIdentifier(runtime.renderer as AnyObject)) // Force recreation when renderer changes
            } else {
                Text("Initializing Engine...")
            }
            
            // UI Overlay
            VStack {
                HStack {
                    Text("Hardcore Engine Demo")
                        .font(.headline)
                        .foregroundColor(.white)
                        .padding()
                        .background(Color.black.opacity(0.5))
                        .cornerRadius(8)
                    
                    Spacer()
                    
                    Toggle("Ray Tracing", isOn: $useRayTracing)
                        .toggleStyle(SwitchToggleStyle(tint: .blue))
                        .padding()
                        .background(Color.black.opacity(0.5))
                        .cornerRadius(8)
                        .onChange(of: useRayTracing) { _, _ in
                            setupRenderer()
                        }
                    
                    Picker("Demo", selection: $selectedDemo) {
                        ForEach(DemoType.allCases, id: \.self) { demo in
                            Text(demo.rawValue).tag(demo)
                        }
                    }
                    .pickerStyle(MenuPickerStyle())
                    .padding()
                    .background(Color.black.opacity(0.5))
                    .cornerRadius(8)
                    .onChange(of: selectedDemo) { _, _ in
                        setupScene()
                    }
                }
                .padding()
                
                Spacer()
                
                // Instructions
                Text(instructions)
                    .font(.caption)
                    .foregroundColor(.white)
                    .padding()
                    .background(Color.black.opacity(0.5))
                    .cornerRadius(8)
                    .padding()
            }
        }
        .onAppear {
            setupRenderer()
        }
    }
    
    private var instructions: String {
        switch selectedDemo {
        case .primitives:
            return "WASD to Move, Mouse to Look. Space to Move Up, Shift to Move Down."
        case .bspMap:
            return "WASD to Move, Mouse to Look. Space to Jump. Click to Shoot."
        case .terrain:
            return "WASD to Move, Mouse to Look. Space to Jump. Click to Shoot."
        case .space:
            return "WASD to Move, Mouse to Look. Explore the Solar System!"
        }
    }

    private static func startupDemo() -> DemoType {
        let environmentDemo = ProcessInfo.processInfo.environment["HC_DEMO"]
        let arguments = ProcessInfo.processInfo.arguments
        let argumentDemo = arguments.dropLast().enumerated().first { _, argument in
            argument == "--demo"
        }.map { index, _ in arguments[index + 1] }
        let rawValue = (argumentDemo ?? environmentDemo)?.lowercased()

        switch rawValue {
        case "bsp", "bspmap", "map":
            return .bspMap
        case "terrain":
            return .terrain
        case "space", "solar":
            return .space
        default:
            return .primitives
        }
    }
    
    private func setupRenderer() {
        do {
            let selectedRenderer: any Renderer
            if useRayTracing {
                if #available(macOS 13.0, *) {
                    selectedRenderer = try RayTracingRenderer()
                    print("Switched to RayTracingRenderer")
                } else {
                    print("Ray Tracing not supported on this OS version")
                    useRayTracing = false
                    selectedRenderer = try MetalRenderer()
                }
            } else {
                selectedRenderer = try MetalRenderer()
                print("Switched to MetalRenderer")
            }
            
            self.runtime = try EngineRuntime(renderer: selectedRenderer)
            setupScene()
            
        } catch {
            print("Failed to initialize renderer: \(error)")
            // Fallback?
            if useRayTracing {
                useRayTracing = false // Reset toggle
                setupRenderer() // Retry with default
            }
        }
    }
    
    private func setupScene() {
        guard let renderer = runtime?.renderer else { return }
        
        switch selectedDemo {
        case .primitives:
            setupBasicScene()
        case .bspMap:
            setupBSPScene()
        case .terrain:
            setupTerrainScene()
        case .space:
            setupSpaceScene()
        }
        // Apply wireframe setting to the new renderer
        renderer.isWireframeModeEnabled = enableWireframe
    }
    
    private func setupBasicScene() {
        guard let runtime else { return }
        let scene = Scene()
        
        let cameraNode = scene.addCamera(position: Vector3(0, 1.5, 5))
        cameraNode.addComponent(FlyCameraScript())

        scene.addLight(
            name: "Key Light",
            type: .directional,
            color: Vector3(1.0, 0.96, 0.9),
            intensity: 1.4,
            rotation: Vector3(-0.6, -0.7, 0)
        )
        scene.addLight(type: .ambient, color: Vector3(0.2, 0.25, 0.3), intensity: 0.35)

        let cubeNode = scene.addMesh(
            name: "Cube",
            mesh: Primitives.cube(),
            material: BasicMaterial(color: Vector3(1, 0.5, 0)),
            position: Vector3(0, 0.5, 0)
        )
        cubeNode.addComponent(RotationScript(speed: Vector3(0.5, 1.0, 0.0)))

        scene.addMesh(
            name: "Floor",
            mesh: Primitives.cube(),
            material: BasicMaterial(color: Vector3(0.45, 0.45, 0.42)),
            position: Vector3(0, -0.55, 0),
            scale: Vector3(8, 0.08, 8)
        )

        runtime.setScene(scene)
    }
    
    private func setupBSPScene() {
        guard let runtime else { return }
        let renderer = runtime.renderer
        // Camera
        let cameraNode = Node(name: "Camera")
        cameraNode.addComponent(CameraComponent())
        // Script added after map load
        
        // Load BSP
        Task {
            do {
                let bspMap = try await BSPLoader.loadMap(from: "dm1.bsp")
                
                // Scale down (Quake units are inches, 1 unit ~ 2.54cm. If 1 engine unit = 1m, scale should be ~0.0254)
                let scale: Float = 0.03
                
                await MainActor.run {
                    let textureLoader = TextureLoader(device: renderer.device)
                    let level = BSPLevel(map: bspMap, scale: scale, textureLoader: textureLoader)
                    
                    runtime.loadLevel(level)
                    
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
                            _ = angle // Suppress unused warning
                        }
                        
                        // Add camera to level scene
                        level.scene.root.addChild(cameraNode)
                        level.scene.activeCamera = cameraNode
                        
                        // Quake player start is the clip-hull origin; the camera is offset above it.
                        let fpsController = FPSController(collisionSystem: level.collisionSystem, device: renderer.device, eyeHeight: 1.0)
                        cameraNode.addComponent(fpsController)
                    } else {
                        // Fallback if no player start
                        level.scene.root.addChild(cameraNode)
                        level.scene.activeCamera = cameraNode
                    }
                }
            } catch {
                print("Error loading BSP: \(error)")
            }
        }
    }
    
    private func setupTerrainScene() {
        guard let runtime else { return }
        let renderer = runtime.renderer
        let root = Node(name: "Root")
        let scene = Scene(root: root)
        
        // Camera
        let cameraNode = Node(name: "Camera")
        cameraNode.position = Vector3(0, 20, 0) // Start high up
        cameraNode.addComponent(CameraComponent())
        // cameraNode.addComponent(FlyCameraScript(speed: 20.0)) // Replaced by FPSController
        root.addChild(cameraNode)
        scene.activeCamera = cameraNode
        
        // Terrain System
        let terrainNode = Node(name: "TerrainSystem")
        let terrainSystem = TerrainSystem(player: cameraNode)
        terrainNode.addComponent(terrainSystem)
        root.addChild(terrainNode)
        
        // FPS Controller
        let fpsController = FPSController(collisionSystem: terrainSystem, device: renderer.device)
        cameraNode.addComponent(fpsController)
        
        // Sun Light (Directional)
        // We don't have a light component yet, but our shader uses a fixed light direction.
        
        runtime.setScene(scene)
    }
    
    private func setupSpaceScene() {
        guard let runtime else { return }
        let renderer = runtime.renderer
        
        let level = SolarSystemLevel(device: renderer.device)
        runtime.loadLevel(level)
        
        // Camera
        let cameraNode = Node(name: "Camera")
        cameraNode.position = Vector3(0, 50, -50) // High up looking down-ish
        cameraNode.lookAt(target: Vector3(0, 0, 0))
        cameraNode.addComponent(CameraComponent())
        
        // Add Fly Camera
        let flyCam = FlyCameraScript(speed: 20.0)
        cameraNode.addComponent(flyCam)
        
        level.scene.root.addChild(cameraNode)
        level.scene.activeCamera = cameraNode
    }
    
    private func updateCameraPosition() {
        // No-op, handled by FlyCameraScript
    }
}

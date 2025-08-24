//
//  ContentView.swift
//  GameEngine
//
//  Created by Artem Shuba on 15/08/2025.
//

import SwiftUI
import AppKit
import HardcoreCore
import HardcoreRender
import HardcoreMetal
import HardcoreEngine
import HardcoreInput

struct ContentView: View {
    @State private var engine: Engine?
    
    var body: some View {
        Group {
            if let engine = engine {
                MetalView(engine: engine) {
                    // Load assets after engine is initialized
                    Task {
                        await loadAssets(with: engine)
                    }
                }
                .ignoresSafeArea()
            } else {
                // Show loading or error state
                VStack {
                    Text("Initializing Engine...")
                    ProgressView()
                }
                .onAppear {
                    initializeEngine()
                }
            }
        }
    }
    
    private func initializeEngine() {
        do {
            // Create Metal backend
            let metalBackend = try GraphicsBackendFactory.createMetalBackend()
            
            // Create scene with camera
            let camera = Camera(position: Vector3(224, 1100, -1140), rotation: Quaternion.identity)
            let cameraController = FirstPersonCameraController(camera: camera)
            let scene = Scene(/*camera: camera*/)
            let inputManager = InputManager()
            
            scene.addComponent(inputManager)
            scene.addComponent(camera)
            scene.addComponent(cameraController)
            
            // TODO: move to inside Engine or Renderer
            scene.setup()
            
            // Create engine
            let engine = Engine(renderer: metalBackend.renderer, scene: scene)
            
            // Set engine
            self.engine = engine
            
        } catch {
            print("Failed to initialize engine: \(error)")
        }
    }
    
    private func loadAssets(with engine: Engine) async {
        do {
            // Load BSP map using new SceneGeometry system
            let bspLoader = BSPLoader(graphicsDevice: engine.graphicsDevice)
            let sceneGeometry = try await bspLoader.loadBspMapAsGeometry(from: "dm1")
            print("Successfully loaded BSP map: \(sceneGeometry.count) geometry pieces")
            
            // Load geometry into scene (Scene creates SpatialIndex automatically)
            engine.currentScene.addGeometry(sceneGeometry)
            
            print("Successfully loaded geometry into scene with spatial indexing")
            
        } catch {
            print("Failed to load assets: \(error)")
        }
    }
}

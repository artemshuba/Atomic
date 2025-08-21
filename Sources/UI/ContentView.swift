//
//  ContentView.swift
//  GameEngine
//
//  Created by Artem Shuba on 15/08/2025.
//

import SwiftUI
import AppKit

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
            let camera = Camera(position: Vector3(224, 1100, 40), rotation: Quaternion.identity)
            let scene = Scene(camera: camera)
            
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
            // Load assets through AssetManager
            // For now, we need MTLDevice for AssetManager, so we'll get it from the renderer
            guard let metalRenderer = engine.currentRenderer as? MetalRenderer,
                  let metalDevice = metalRenderer.graphicsDevice as? MetalGraphicsDevice,
                  let mtlDevice = metalDevice.metalDevice else {
                print("Failed to get MTLDevice from renderer")
                return
            }
            
            let assetManager = AssetManager(device: mtlDevice)
            
            // Load BSP map as scene objects
            let sceneObjects = try await assetManager.loadBspMap(from: "dm1.bsp")
            print("Successfully loaded BSP map: \(sceneObjects.count) objects")
            
            // Add objects to scene
            for object in sceneObjects {
                engine.currentScene.addObject(object)
            }
        } catch {
            print("Failed to load assets: \(error)")
        }
    }
}

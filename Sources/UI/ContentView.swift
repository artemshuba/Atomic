//
//  ContentView.swift
//  GameEngine
//
//  Created by Artem Shuba on 15/08/2025.
//

import SwiftUI
import AppKit

struct ContentView: View {
    var body: some View {
        MetalView { engine in
            // Load models after engine is initialized
            Task {
                await loadModels(with: engine)
            }
        }
        .ignoresSafeArea()
    }
    
    private func loadModels(with engine: Engine) async {
        do {
            // Load assets through AssetManager
            let assetManager = AssetManager(device: engine.currentRenderer.device)
            
            // Load BSP map as scene objects
            let sceneObjects = try await assetManager.loadBspMap(from: "dm1.bsp")
            print("Successfully loaded BSP map: \(sceneObjects.count) objects")
            
            // BSP objects already have their own materials with textures from the BSP file
            // No need to override them with crate texture
            
            // Add objects to scene
            for object in sceneObjects {
                engine.currentScene.addObject(object)
            }
        } catch {
            print("Failed to load assets: \(error)")
        }
    }
}

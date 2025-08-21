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
        MetalView { renderer in
            // Load models after renderer is initialized
            Task {
                await loadModels(with: renderer)
            }
        }
        .ignoresSafeArea()
    }
    
    private func loadModels(with renderer: Renderer) async {
        do {
            // Load assets through AssetManager
            let assetManager = AssetManager(device: renderer.device)
            
            // Load texture
            let texture = try await assetManager.loadTexture(named: "crate")
            print("Successfully loaded texture")
            
            // Load BSP map as scene objects
            let sceneObjects = try await assetManager.loadBspMap(from: "dm1.bsp")
            print("Successfully loaded BSP map: \(sceneObjects.count) objects")
            
            // BSP objects already have their own materials with textures from the BSP file
            // No need to override them with crate texture
            
            // Add objects to scene
            for object in sceneObjects {
                renderer.scene.addObject(object)
            }
        } catch {
            print("Failed to load assets: \(error)")
        }
    }
}

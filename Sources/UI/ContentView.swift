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
            
            // Create material with texture
            let material = Material.textured(name: "crate_material", texture: texture)
            
            // Apply material to all scene objects
            for object in sceneObjects {
                object.materials = [material]
            }
            
            // Add objects to renderer
            for object in sceneObjects {
                renderer.addMesh(object.mesh!, at: object.transform.position, materials: object.materials)
            }
        } catch {
            print("Failed to load assets: \(error)")
        }
    }
}

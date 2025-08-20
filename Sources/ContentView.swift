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
            // Load BSP map at default position
            try await renderer.addModel(named: "dm1.bsp", at: SIMD3<Float>(0, 0, -10))
            print("Successfully loaded BSP map")
        } catch {
            print("Failed to load BSP map: \(error)")
        }
    }
}

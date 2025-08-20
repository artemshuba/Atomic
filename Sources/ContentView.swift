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
            // Load teapot at default position
            try await renderer.addModel(named: "teapot", at: SIMD3<Float>(0, 0, -3))
            print("Successfully loaded teapot model")
        } catch {
            print("Failed to load teapot model: \(error)")
        }
    }
}

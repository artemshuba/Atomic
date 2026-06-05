//
//  MainView.swift
//  DemoApp
//
//  Created by Artem Shuba on 24/08/2025.
//

import SwiftUI
import HardcoreEngine

struct MainView: View {
    @State private var runtime: EngineRuntime?
    @State private var initializationError: String?

    var body: some View {
        ZStack(alignment: .topLeading) {
            if let runtime {
                EngineView(runtime: runtime)
                    .ignoresSafeArea()
            } else {
                Color.black.ignoresSafeArea()
                Text(initializationError ?? "Initializing Engine...")
                    .foregroundColor(.white)
                    .padding()
            }

            Text("Hardcore Engine Foundation")
                .font(.headline)
                .foregroundColor(.white)
                .padding(.horizontal, 14)
                .padding(.vertical, 10)
                .background(Color.black.opacity(0.55))
                .cornerRadius(8)
                .padding()
        }
        .onAppear {
            setupRuntime()
        }
    }

    private func setupRuntime() {
        do {
            runtime = try EngineRuntime { _ in
                Self.makeScene()
            }
        } catch {
            initializationError = "Failed to initialize engine: \(error)"
            print(initializationError ?? "")
        }
    }

    @MainActor
    private static func makeScene() -> HardcoreEngine.Scene {
        let scene = HardcoreEngine.Scene()

        scene.addCamera(
            position: Vector3(0, 1.5, 5),
            lookAt: Vector3(0, 0.5, 0)
        )

        scene.addLight(
            name: "Key Light",
            type: .directional,
            color: Vector3(1.0, 0.96, 0.9),
            intensity: 1.4,
            rotation: Vector3(-0.6, -0.7, 0)
        )
        scene.addLight(type: .ambient, color: Vector3(0.2, 0.25, 0.3), intensity: 0.35)

        let cube = scene.addMesh(
            name: "Cube",
            mesh: Primitives.cube(),
            material: BasicMaterial(color: Vector3(1, 0.5, 0)),
            position: Vector3(0, 0.5, 0)
        )
        cube.addComponent(RotationComponent(speed: Vector3(0.5, 1.0, 0.0)))

        scene.addMesh(
            name: "Floor",
            mesh: Primitives.cube(),
            material: BasicMaterial(color: Vector3(0.45, 0.45, 0.42)),
            position: Vector3(0, -0.55, 0),
            scale: Vector3(8, 0.08, 8)
        )

        return scene
    }
}

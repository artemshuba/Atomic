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

            VStack(alignment: .leading, spacing: 10) {
                Text("Hardcore Engine Foundation")
                    .font(.headline)
                    .foregroundColor(.white)
                    .padding(.horizontal, 14)
                    .padding(.vertical, 10)
                    .background(Color.black.opacity(0.55))
                    .cornerRadius(8)

                if let runtime {
                    RendererStatsOverlay(runtime: runtime)
                }
            }
            .padding()
        }
        .onAppear {
            setupRuntime()
        }
    }

    private func setupRuntime() {
        do {
            let resources = AssetRegistry(loaders: [EngineMeshAssetLoader()])
            let runtime = try EngineRuntime(resources: resources) { _ in
                Self.makeScene(loadedTriangle: nil, loadedCube: nil)
            }
            self.runtime = runtime
            loadDemoAssets(into: runtime)
        } catch {
            initializationError = "Failed to initialize engine: \(error)"
            print(initializationError ?? "")
        }
    }

    @MainActor
    private func loadDemoAssets(into runtime: EngineRuntime) {
        Task { @MainActor in
            guard let triangleURL = Bundle.main.url(forResource: "demo_triangle", withExtension: "hmesh") else {
                initializationError = "Failed to find demo_triangle.hmesh in app bundle"
                print(initializationError ?? "")
                return
            }
            guard let cubeURL = Bundle.main.url(forResource: "demo_cube", withExtension: "hmesh") else {
                initializationError = "Failed to find demo_cube.hmesh in app bundle"
                print(initializationError ?? "")
                return
            }

            do {
                let cube = try await runtime.loadMeshAsset(at: cubeURL)
                let triangle = try await runtime.loadMeshAsset(at: triangleURL)
                runtime.setScene(Self.makeScene(loadedTriangle: triangle, loadedCube: cube))
            } catch {
                initializationError = "Failed to load demo assets: \(error)"
                print(initializationError ?? "")
            }
        }
    }

    @MainActor
    private static func makeScene(loadedTriangle: MeshAsset?, loadedCube: MeshAsset?) -> HardcoreEngine.Scene {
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

        if let loadedCube {
            let cube = scene.addMesh(
                name: "Loaded .hmesh Cube",
                meshAsset: loadedCube,
                material: .basic(BasicMaterialDescriptor(color: Vector3(1, 0.5, 0))),
                position: Vector3(0, 0.5, 0)
            )
            cube.addComponent(RotationComponent(speed: Vector3(0.5, 1.0, 0.0)))
        }

        if let loadedTriangle {
            scene.addMesh(
                name: "Loaded .hmesh Triangle",
                meshAsset: loadedTriangle,
                material: .basic(
                    BasicMaterialDescriptor(
                        color: Vector3(1, 1, 1),
                        lightingEnabled: false,
                        usesVertexColor: true
                    )
                ),
                position: Vector3(-1.6, 0.65, 0),
                scale: Vector3(0.75, 0.75, 0.75)
            )
        }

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

private struct RendererStatsOverlay: View {
    let runtime: EngineRuntime

    var body: some View {
        TimelineView(.periodic(from: .now, by: 0.25)) { _ in
            let stats = runtime.renderer.stats

            VStack(alignment: .leading, spacing: 4) {
                statRow("Frame", "\(stats.frameIndex)")
                statRow("Status", formatFrameStatus(stats.frameStatus))
                statRow("FPS", formatFramesPerSecond(stats.framesPerSecond))
                statRow("CPU", formatMilliseconds(stats.cpuFrameTimeSeconds))
                statRow("Draws", "\(stats.drawCallCount)")
                statRow("Nodes", "\(stats.visitedNodeCount)")
                statRow("Lights", "\(stats.lightCount)")
                statRow("Mesh Cache", "\(stats.meshBufferCacheCount)")
                statRow("Hits/Misses", "\(stats.meshCacheHitCount)/\(stats.meshCacheMissCount)")
                statRow("Uploads", "\(stats.meshUploadCount)")
                statRow("Tex Cache", "\(stats.textureResourceCacheCount)")
                statRow("Tex H/M", "\(stats.textureCacheHitCount)/\(stats.textureCacheMissCount)")
                statRow("Tex Uploads", "\(stats.textureUploadCount)")
            }
            .font(.system(size: 12, weight: .medium, design: .monospaced))
            .foregroundColor(.white)
            .padding(10)
            .background(Color.black.opacity(0.55))
            .cornerRadius(8)
            .accessibilityLabel("Renderer statistics")
        }
    }

    private func statRow(_ label: String, _ value: String) -> some View {
        HStack(spacing: 10) {
            Text(label)
                .foregroundColor(.white.opacity(0.72))
                .frame(width: 88, alignment: .leading)
            Text(value)
                .frame(minWidth: 54, alignment: .trailing)
        }
    }

    private func formatMilliseconds(_ seconds: Double) -> String {
        String(format: "%.2f ms", seconds * 1000)
    }

    private func formatFramesPerSecond(_ framesPerSecond: Double) -> String {
        framesPerSecond > 0 ? String(format: "%.1f", framesPerSecond) : "-"
    }

    private func formatFrameStatus(_ status: RendererFrameStatus) -> String {
        switch status {
        case .idle:
            return "idle"
        case .rendered:
            return "rendered"
        case .skippedNoActiveCamera:
            return "no camera"
        case .skippedDrawableUnavailable:
            return "no drawable"
        case .skippedRendererNotReady:
            return "not ready"
        }
    }
}

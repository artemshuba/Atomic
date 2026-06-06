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
                Text("Hardcore Interior Viewer")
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
            let resources = AssetRegistry(loaders: [
                EngineMeshAssetLoader(),
                EngineSceneAssetLoader()
            ])
            let runtime = try EngineRuntime(resources: resources) { _ in
                InteriorDemoScene.makeLoadingScene()
            }
            self.runtime = runtime
            loadDemoScene(into: runtime)
        } catch {
            initializationError = "Failed to initialize engine: \(error)"
            print(initializationError ?? "")
        }
    }

    @MainActor
    private func loadDemoScene(into runtime: EngineRuntime) {
        Task { @MainActor in
            guard let sceneURL = Bundle.main.url(forResource: "interior_demo", withExtension: "hscene") else {
                initializationError = "Failed to find interior_demo.hscene in app bundle"
                print(initializationError ?? "")
                return
            }

            do {
                try await runtime.loadAndSetScene(at: sceneURL) { scene, _ in
                    InteriorDemoScene.addViewerControls(to: scene)
                }
            } catch {
                initializationError = "Failed to load demo scene: \(error)"
                print(initializationError ?? "")
            }
        }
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
                statRow("Draw V/T", "\(stats.drawnVertexCount)/\(stats.drawnTriangleCount)")
                statRow("Scene V/T", "\(stats.sceneVertexCount)/\(stats.sceneTriangleCount)")
                statRow("Nodes", "\(stats.visitedNodeCount)")
                statRow("Lights", "\(stats.lightCount)")
                statRow("Mesh Cache", "\(stats.meshBufferCacheCount)")
                statRow("Mesh Mem", formatBytes(stats.meshBufferMemoryByteCount))
                statRow("Hits/Misses", "\(stats.meshCacheHitCount)/\(stats.meshCacheMissCount)")
                statRow("Uploads", "\(stats.meshUploadCount)")
                statRow("Tex Cache", "\(stats.textureResourceCacheCount)")
                statRow("Tex Mem", formatBytes(stats.textureResourceMemoryByteCount))
                statRow("Tex H/M", "\(stats.textureCacheHitCount)/\(stats.textureCacheMissCount)")
                statRow("Tex Uploads", "\(stats.textureUploadCount)")
                statRow("GPU Mem", formatBytes(stats.totalResourceMemoryByteCount))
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

    private func formatBytes(_ byteCount: Int) -> String {
        let kilobytes = Double(byteCount) / 1024
        guard kilobytes >= 1024 else {
            return String(format: "%.1f KB", kilobytes)
        }
        return String(format: "%.2f MB", kilobytes / 1024)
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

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
    @State private var viewerControls: InteriorViewerControls?
    @State private var isInspectorPresented = true
    @State private var showsRendererStats = true
    @State private var initializationError: String?

    var body: some View {
        ZStack {
            if let runtime {
                EngineView(runtime: runtime)
                    .ignoresSafeArea()
            } else {
                Color.black.ignoresSafeArea()
                Text(initializationError ?? "Initializing Engine...")
                    .foregroundColor(.white)
                    .padding()
            }

            if showsRendererStats, let runtime {
                VStack(alignment: .leading, spacing: 10) {
                    RendererStatsOverlay(runtime: runtime)
                }
                .padding()
                .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
            }
        }
        .toolbar {
            ToolbarItemGroup {
                Button {
                    showsRendererStats.toggle()
                } label: {
                    Label("Renderer Stats", systemImage: showsRendererStats ? "chart.bar.xaxis" : "chart.bar.xaxis.ascending")
                }
                .help(showsRendererStats ? "Hide renderer stats" : "Show renderer stats")

                Button {
                    isInspectorPresented.toggle()
                } label: {
                    Label("Inspector", systemImage: "sidebar.right")
                }
                .help(isInspectorPresented ? "Hide inspector" : "Show inspector")
            }
        }
        .inspector(isPresented: $isInspectorPresented) {
            if let viewerControls {
                SelectionTransformInspector(controls: viewerControls)
            } else {
                Text("Loading")
                    .foregroundStyle(.secondary)
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
            }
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
                viewerControls = nil
                try await runtime.loadAndSetScene(at: sceneURL) { scene, _ in
                    viewerControls = InteriorDemoScene.addViewerControls(to: scene)
                }
            } catch {
                initializationError = "Failed to load demo scene: \(error)"
                print(initializationError ?? "")
            }
        }
    }
}

private struct SelectionTransformInspector: View {
    let controls: InteriorViewerControls

    @State private var baselineTransforms: [ObjectIdentifier: TransformSnapshot] = [:]

    private let moveStep: Float = 0.25
    private let verticalStep: Float = 0.1
    private let rotationStep: Float = .pi / 12

    var body: some View {
        TimelineView(.periodic(from: .now, by: 0.15)) { _ in
            let selectedNode = controls.selection.selectedNode
            let selectedNodeID = selectedNode.map(ObjectIdentifier.init)

            Form {
                Section("Selection") {
                    LabeledContent("Object") {
                        Text(selectedNode?.name ?? "None")
                            .lineLimit(1)
                            .truncationMode(.middle)
                    }

                    if let selectedNode {
                        transformReadout(for: selectedNode)
                    }
                }

                Section("Transform") {
                    HStack {
                        Button {
                            resetSelectedNode()
                        } label: {
                            Label("Reset", systemImage: "arrow.uturn.backward")
                        }
                        .help("Reset selected transform")
                        .disabled(selectedNode == nil)

                        Spacer()
                    }

                    VStack(alignment: .leading, spacing: 8) {
                        Text("Move")
                            .font(.caption)
                            .foregroundStyle(.secondary)

                        movementPad
                    }
                    .disabled(selectedNode == nil)

                    VStack(alignment: .leading, spacing: 8) {
                        Text("Rotate")
                            .font(.caption)
                            .foregroundStyle(.secondary)

                        HStack(spacing: 8) {
                            iconButton(systemImage: "arrow.counterclockwise") {
                                rotateSelectedNodeY(by: -rotationStep)
                            }
                            iconButton(systemImage: "arrow.clockwise") {
                                rotateSelectedNodeY(by: rotationStep)
                            }
                        }
                    }
                    .disabled(selectedNode == nil)
                }
            }
            .formStyle(.grouped)
            .onAppear {
                captureBaselineIfNeeded(for: selectedNode)
            }
            .onChange(of: selectedNodeID) { _, _ in
                captureBaselineIfNeeded(for: selectedNode)
            }
        }
    }

    private var movementPad: some View {
        Grid(horizontalSpacing: 8, verticalSpacing: 8) {
            GridRow {
                Spacer()
                labeledButton("Z-") {
                    translateSelectedNode(by: Vector3(0, 0, -moveStep))
                }
                Spacer()
            }

            GridRow {
                labeledButton("X-") {
                    translateSelectedNode(by: Vector3(-moveStep, 0, 0))
                }
                labeledIconButton("Y+", systemImage: "arrow.up") {
                    translateSelectedNode(by: Vector3(0, verticalStep, 0))
                }
                labeledButton("X+") {
                    translateSelectedNode(by: Vector3(moveStep, 0, 0))
                }
            }

            GridRow {
                Spacer()
                labeledButton("Z+") {
                    translateSelectedNode(by: Vector3(0, 0, moveStep))
                }
                Spacer()
            }

            GridRow {
                Spacer()
                labeledIconButton("Y-", systemImage: "arrow.down") {
                    translateSelectedNode(by: Vector3(0, -verticalStep, 0))
                }
                Spacer()
            }
        }
    }

    private func transformReadout(for node: Node) -> some View {
        Group {
            LabeledContent("Position") {
                Text("\(format(node.position.x)), \(format(node.position.y)), \(format(node.position.z))")
                    .monospacedDigit()
            }
            LabeledContent("Rotation Y") {
                Text("\(format(radiansToDegrees(node.rotation.y)))°")
                    .monospacedDigit()
            }
        }
    }

    private func labeledButton(_ title: String, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            Text(title)
                .frame(width: 48)
        }
        .help(title)
    }

    private func labeledIconButton(_ title: String, systemImage: String, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            Label(title, systemImage: systemImage)
                .labelStyle(.titleAndIcon)
                .frame(width: 58)
        }
        .help(title)
    }

    private func iconButton(systemImage: String, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            Image(systemName: systemImage)
                .frame(width: 42)
        }
        .help(systemImage == "arrow.clockwise" ? "Rotate Y clockwise" : "Rotate Y counterclockwise")
    }

    private func translateSelectedNode(by delta: Vector3) {
        guard let node = controls.selection.selectedNode else { return }
        captureBaselineIfNeeded(for: node)
        node.position = node.position + delta
        controls.selection.refreshSelectionBounds(focusCamera: true)
    }

    private func rotateSelectedNodeY(by delta: Float) {
        guard let node = controls.selection.selectedNode else { return }
        captureBaselineIfNeeded(for: node)
        node.rotation = Vector3(node.rotation.x, node.rotation.y + delta, node.rotation.z)
        controls.selection.refreshSelectionBounds(focusCamera: true)
    }

    private func resetSelectedNode() {
        guard let node = controls.selection.selectedNode else { return }
        let nodeID = ObjectIdentifier(node)
        guard let baseline = baselineTransforms[nodeID] else { return }
        node.position = baseline.position
        node.rotation = baseline.rotation
        node.scale = baseline.scale
        controls.selection.refreshSelectionBounds(focusCamera: true)
    }

    private func captureBaselineIfNeeded(for node: Node?) {
        guard let node else { return }
        let nodeID = ObjectIdentifier(node)
        guard baselineTransforms[nodeID] == nil else { return }
        baselineTransforms[nodeID] = TransformSnapshot(node: node)
    }

    private func format(_ value: Float) -> String {
        String(format: "%.2f", value)
    }

    private func radiansToDegrees(_ value: Float) -> Float {
        value * 180 / .pi
    }
}

private struct TransformSnapshot {
    var position: Vector3
    var rotation: Vector3
    var scale: Vector3

    init(node: Node) {
        position = node.position
        rotation = node.rotation
        scale = node.scale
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

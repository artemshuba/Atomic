//
//  MainView.swift
//  AtomicDemoApp
//
//  Created by Artem Shuba on 24/08/2025.
//

import SwiftUI
import AtomicFoundation

struct MainView: View {
    @State private var runtime: EngineRuntime?
    @State private var viewerControls: InteriorViewerControls?
    @State private var selectedNode: Node?
    @State private var isInspectorPresented = false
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

            if let viewerControls {
                SelectionStateObserver(controls: viewerControls) { node in
                    let previousID = selectedNode.map(ObjectIdentifier.init)
                    let nextID = node.map(ObjectIdentifier.init)

                    selectedNode = node
                    if node == nil {
                        isInspectorPresented = false
                    } else if previousID != nextID {
                        isInspectorPresented = true
                    }
                }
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
                .disabled(selectedNode == nil)
            }
        }
        .inspector(isPresented: inspectorPresentationBinding) {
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
                selectedNode = nil
                isInspectorPresented = false
            } catch {
                initializationError = "Failed to load demo scene: \(error)"
                print(initializationError ?? "")
            }
        }
    }

    private var inspectorPresentationBinding: Binding<Bool> {
        Binding(
            get: {
                isInspectorPresented && selectedNode != nil
            },
            set: { newValue in
                isInspectorPresented = newValue
            }
        )
    }
}

private struct SelectionTransformInspector: View {
    let controls: InteriorViewerControls

    @State private var baselineTransforms: [ObjectIdentifier: TransformSnapshot] = [:]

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
                        LabeledContent("Bounds Center") {
                            Text(formatVector(controls.selection.selectedFocusPoint ?? selectedNode.worldPosition))
                                .monospacedDigit()
                        }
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

                    if selectedNode != nil {
                        TransformVectorFields(
                            title: "Position",
                            x: positionBinding(axis: \.x),
                            y: positionBinding(axis: \.y),
                            z: positionBinding(axis: \.z)
                        )

                        TransformVectorFields(
                            title: "Rotation",
                            x: rotationDegreesBinding(axis: \.x),
                            y: rotationDegreesBinding(axis: \.y),
                            z: rotationDegreesBinding(axis: \.z),
                            valueSuffix: "°"
                        )

                        TransformVectorFields(
                            title: "Scale",
                            x: scaleBinding(axis: \.x),
                            y: scaleBinding(axis: \.y),
                            z: scaleBinding(axis: \.z)
                        )
                    }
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

    private func positionBinding(axis: WritableKeyPath<Vector3, Float>) -> Binding<Float> {
        Binding(
            get: {
                controls.selection.selectedNode?.position[keyPath: axis] ?? 0
            },
            set: { value in
                guard let node = controls.selection.selectedNode else { return }
                captureBaselineIfNeeded(for: node)

                var position = node.position
                position[keyPath: axis] = value
                node.position = position
                controls.selection.refreshSelectionBounds(focusCamera: true)
            }
        )
    }

    private func rotationDegreesBinding(axis: WritableKeyPath<Vector3, Float>) -> Binding<Float> {
        Binding(
            get: {
                guard let rotation = controls.selection.selectedNode?.rotation else { return 0 }
                return radiansToDegrees(rotation[keyPath: axis])
            },
            set: { value in
                guard let node = controls.selection.selectedNode else { return }
                captureBaselineIfNeeded(for: node)

                var rotation = node.rotation
                rotation[keyPath: axis] = degreesToRadians(value)
                node.rotation = rotation
                controls.selection.refreshSelectionBounds(focusCamera: true)
            }
        )
    }

    private func scaleBinding(axis: WritableKeyPath<Vector3, Float>) -> Binding<Float> {
        Binding(
            get: {
                controls.selection.selectedNode?.scale[keyPath: axis] ?? 1
            },
            set: { value in
                guard let node = controls.selection.selectedNode else { return }
                captureBaselineIfNeeded(for: node)

                var scale = node.scale
                scale[keyPath: axis] = max(0.001, value)
                node.scale = scale
                controls.selection.refreshSelectionBounds(focusCamera: true)
            }
        )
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

    private func formatVector(_ value: Vector3) -> String {
        "\(format(value.x)), \(format(value.y)), \(format(value.z))"
    }

    private func format(_ value: Float) -> String {
        String(format: "%.2f", value)
    }

    private func radiansToDegrees(_ value: Float) -> Float {
        value * 180 / .pi
    }

    private func degreesToRadians(_ value: Float) -> Float {
        value * .pi / 180
    }
}

private struct SelectionStateObserver: View {
    let controls: InteriorViewerControls
    let onSelectionChange: (Node?) -> Void

    var body: some View {
        TimelineView(.periodic(from: .now, by: 0.15)) { _ in
            let selectedNode = controls.selection.selectedNode
            let selectedNodeID = selectedNode.map(ObjectIdentifier.init)

            Color.clear
                .frame(width: 0, height: 0)
                .allowsHitTesting(false)
                .accessibilityHidden(true)
                .onAppear {
                    onSelectionChange(selectedNode)
                }
                .onChange(of: selectedNodeID) { _, _ in
                    onSelectionChange(selectedNode)
                }
        }
    }
}

private struct TransformVectorFields: View {
    let title: String
    @Binding var x: Float
    @Binding var y: Float
    @Binding var z: Float
    var valueSuffix = ""

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text(title)
                .font(.caption)
                .foregroundStyle(.secondary)

            Grid(horizontalSpacing: 8, verticalSpacing: 8) {
                GridRow {
                    axisField("X", value: $x)
                    axisField("Y", value: $y)
                    axisField("Z", value: $z)
                }
            }
        }
    }

    private func axisField(_ label: String, value: Binding<Float>) -> some View {
        VStack(alignment: .leading, spacing: 3) {
            Text(label)
                .font(.caption2)
                .foregroundStyle(.secondary)

            HStack(spacing: 2) {
                TextField(
                    label,
                    value: value,
                    format: .number.precision(.fractionLength(2))
                )
                .textFieldStyle(.roundedBorder)
                .monospacedDigit()
                .frame(minWidth: 64)

                if !valueSuffix.isEmpty {
                    Text(valueSuffix)
                        .foregroundStyle(.secondary)
                }
            }
        }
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
                statRow("CPU Avg", formatMilliseconds(stats.cpuAverageFrameTimeSeconds))
                statRow("CPU Min", formatMilliseconds(stats.cpuMinimumFrameTimeSeconds))
                statRow("CPU Max", formatMilliseconds(stats.cpuMaximumFrameTimeSeconds))
                statRow("Draws", "\(stats.drawCallCount)")
                statRow("Culled", "\(stats.culledMeshCount)")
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

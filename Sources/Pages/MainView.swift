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
    @State private var showsSceneHierarchy = true
    @State private var showsRendererStats = true
    @State private var rendererDebugViewMode: RendererDebugViewMode = .shaded
    @State private var rendererQualityPreset: RendererQualityPreset? = .balanced
    @State private var rendererToneMappingMode: RendererToneMappingMode = .reinhard
    @State private var rendererExposure: Float = 0
    @State private var initializationError: String?

    var body: some View {
        ZStack {
            if let runtime {
                ZStack {
                    EngineView(runtime: runtime)
                    InputCaptureView()
                }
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
                .padding(.leading, showsSceneHierarchy && viewerControls != nil ? 280 : 0)
                .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
            }

            if showsSceneHierarchy, let viewerControls {
                HStack {
                    SceneHierarchySidebar(
                        scene: viewerControls.scene,
                        selectedNode: selectedNode,
                        onSelectScene: selectSceneFromHierarchy,
                        onSelectNode: selectNodeFromHierarchy
                    )
                    .frame(width: 260)

                    Spacer(minLength: 0)
                }
                .padding(12)
                .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
                .allowsHitTesting(true)
            }

            if let viewerControls {
                SelectionStateObserver(controls: viewerControls) { node in
                    let previousID = selectedNode.map(ObjectIdentifier.init)
                    let nextID = node.map(ObjectIdentifier.init)

                    selectedNode = node
                    if node != nil, previousID != nextID {
                        isInspectorPresented = true
                    }
                }
            }
        }
        .toolbar {
            ToolbarItemGroup {
                Button {
                    showsSceneHierarchy.toggle()
                } label: {
                    Label("Scene Hierarchy", systemImage: "sidebar.left")
                }
                .help(showsSceneHierarchy ? "Hide scene hierarchy" : "Show scene hierarchy")
                .disabled(viewerControls == nil)

                Picker(selection: rendererDebugViewModeBinding) {
                    ForEach(RendererDebugViewMode.allCases, id: \.self) { mode in
                        Text(mode.title).tag(mode)
                    }
                } label: {
                    Label(rendererDebugViewMode.title, systemImage: "eye")
                }
                .pickerStyle(.menu)
                .help("Renderer debug view")
                .disabled(runtime == nil)

                Menu {
                    ForEach(RendererQualityPreset.allCases, id: \.self) { preset in
                        Button {
                            applyRendererQualityPreset(preset)
                        } label: {
                            if rendererQualityPreset == preset {
                                Label(preset.title, systemImage: "checkmark")
                            } else {
                                Text(preset.title)
                            }
                        }
                    }

                    if rendererQualityPreset == nil {
                        Divider()
                        Label("Custom", systemImage: "slider.horizontal.3")
                    }
                } label: {
                    Label(rendererQualityPreset?.title ?? "Custom", systemImage: "speedometer")
                }
                .help("Viewport quality preset: \(rendererQualityPreset?.title ?? "Custom")")
                .disabled(runtime == nil)

                Menu {
                    Picker("Tone Mapping", selection: rendererToneMappingModeBinding) {
                        ForEach(RendererToneMappingMode.allCases, id: \.self) { mode in
                            Text(mode.title).tag(mode)
                        }
                    }

                    Divider()

                    Button {
                        setRendererExposure(rendererExposure - 0.25)
                    } label: {
                        Label("Decrease Exposure", systemImage: "minus.circle")
                    }

                    Button {
                        setRendererExposure(0)
                    } label: {
                        Label("Reset Exposure", systemImage: "arrow.counterclockwise")
                    }

                    Button {
                        setRendererExposure(rendererExposure + 0.25)
                    } label: {
                        Label("Increase Exposure", systemImage: "plus.circle")
                    }
                } label: {
                    Label(rendererToneMappingMode.title, systemImage: "camera.aperture")
                }
                .help("Tone mapping: \(rendererToneMappingMode.title), exposure \(formattedExposure)")
                .disabled(runtime == nil)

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
                .disabled(viewerControls == nil)
            }
        }
        .inspector(isPresented: inspectorPresentationBinding) {
            if let viewerControls {
                if selectedNode != nil {
                    SelectionTransformInspector(
                        controls: viewerControls,
                        renderer: runtime?.renderer,
                        onRendererSettingsChanged: markRendererQualityCustom,
                        selectedNode: selectedNode
                    )
                } else {
                    SceneEnvironmentInspector(controls: viewerControls)
                }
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
                MaterialXMaterialAssetLoader(),
                EngineSceneAssetLoader()
            ])
            let runtime = try EngineRuntime(resources: resources) { _ in
                InteriorDemoScene.makeLoadingScene()
            }
            runtime.renderer.debugViewMode = rendererDebugViewMode
            if let rendererQualityPreset {
                applyRendererQualityPreset(rendererQualityPreset, to: runtime.renderer)
            }
            runtime.renderer.toneMappingMode = rendererToneMappingMode
            runtime.renderer.exposure = rendererExposure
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
                isInspectorPresented && viewerControls != nil
            },
            set: { newValue in
                isInspectorPresented = newValue
            }
        )
    }

    private var rendererDebugViewModeBinding: Binding<RendererDebugViewMode> {
        Binding(
            get: {
                rendererDebugViewMode
            },
            set: { mode in
                rendererDebugViewMode = mode
                runtime?.renderer.debugViewMode = mode
            }
        )
    }

    private var rendererToneMappingModeBinding: Binding<RendererToneMappingMode> {
        Binding(
            get: {
                rendererToneMappingMode
            },
            set: { mode in
                rendererToneMappingMode = mode
                runtime?.renderer.toneMappingMode = mode
            }
        )
    }

    private var formattedExposure: String {
        String(format: "%+.2f EV", rendererExposure)
    }

    private func setRendererExposure(_ exposure: Float) {
        rendererExposure = max(-4, min(4, exposure))
        runtime?.renderer.exposure = rendererExposure
    }

    private func applyRendererQualityPreset(_ preset: RendererQualityPreset) {
        guard let renderer = runtime?.renderer else {
            rendererQualityPreset = preset
            return
        }

        applyRendererQualityPreset(preset, to: renderer)
    }

    private func applyRendererQualityPreset(_ preset: RendererQualityPreset, to renderer: any Renderer) {
        renderer.applyQualityPreset(preset)
        rendererQualityPreset = preset
    }

    private func markRendererQualityCustom() {
        rendererQualityPreset = nil
        runtime?.renderer.qualityPreset = nil
    }

    private func selectSceneFromHierarchy() {
        viewerControls?.selection.clearSelection()
        selectedNode = nil
        isInspectorPresented = true
    }

    private func selectNodeFromHierarchy(_ node: Node) {
        viewerControls?.selection.select(node: node)
        selectedNode = node
        isInspectorPresented = true
    }
}

private extension RendererDebugViewMode {
    var title: String {
        switch self {
        case .shaded:
            return "Shaded"
        case .albedo:
            return "Albedo"
        case .normals:
            return "Normals"
        case .uv:
            return "UV"
        case .lightingOnly:
            return "Lighting"
        case .shadows:
            return "Shadows"
        case .roughness:
            return "Roughness"
        case .metallic:
            return "Metallic"
        case .specular:
            return "Specular"
        case .ambientOcclusion:
            return "AO"
        }
    }
}

private extension RendererToneMappingMode {
    var title: String {
        switch self {
        case .none:
            return "No Tone Map"
        case .reinhard:
            return "Reinhard"
        case .acesApproximation:
            return "ACES"
        }
    }
}

private extension RendererQualityPreset {
    var title: String {
        switch self {
        case .performance:
            return "Performance"
        case .balanced:
            return "Balanced"
        case .quality:
            return "Quality"
        }
    }
}

private enum InspectorBackgroundMode: String, CaseIterable, Hashable {
    case rendererDefault
    case color

    var title: String {
        switch self {
        case .rendererDefault:
            return "Renderer"
        case .color:
            return "Color"
        }
    }
}

private struct SceneEnvironmentInspector: View {
    let controls: InteriorViewerControls

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 16) {
                InspectorPanel(title: "Scene") {
                    LabeledContent("Target") {
                        Text("Scene Environment")
                    }
                }

                InspectorPanel(title: "Environment") {
                    Picker("Background", selection: backgroundModeBinding) {
                        ForEach(InspectorBackgroundMode.allCases, id: \.self) { mode in
                            Text(mode.title).tag(mode)
                        }
                    }
                    .pickerStyle(.segmented)

                    if case .color = scene.environment.background {
                        Picker("Encoding", selection: backgroundEncodingBinding) {
                            Text("sRGB").tag(ColorEncoding.sRGB)
                            Text("Linear").tag(ColorEncoding.linear)
                        }
                        .pickerStyle(.segmented)

                        MaterialVectorFields(
                            title: "Background Color",
                            x: backgroundColorBinding(axis: \.x),
                            y: backgroundColorBinding(axis: \.y),
                            z: backgroundColorBinding(axis: \.z)
                        )
                    }

                    MaterialToggle("Ambient Override", isOn: ambientOverrideBinding)

                    if scene.environment.ambientLight != nil {
                        MaterialVectorFields(
                            title: "Ambient Light",
                            x: ambientLightBinding(axis: \.x),
                            y: ambientLightBinding(axis: \.y),
                            z: ambientLightBinding(axis: \.z)
                        )
                    }

                    MaterialToggle("Environment Lighting", isOn: environmentLightingBinding)

                    if scene.environment.lighting != nil {
                        Picker("Lighting Encoding", selection: environmentLightingEncodingBinding) {
                            Text("sRGB").tag(ColorEncoding.sRGB)
                            Text("Linear").tag(ColorEncoding.linear)
                        }
                        .pickerStyle(.segmented)

                        MaterialVectorFields(
                            title: "Lighting Color",
                            x: environmentLightingColorBinding(axis: \.x),
                            y: environmentLightingColorBinding(axis: \.y),
                            z: environmentLightingColorBinding(axis: \.z)
                        )

                        MaterialScalarField(
                            title: "Lighting Intensity",
                            value: environmentLightingIntensityBinding,
                            range: 0...2
                        )
                    }

                    Divider()

                    MaterialToggle("IBL Probe", isOn: imageBasedLightingBinding)

                    if scene.environment.imageBasedLighting != nil {
                        Picker("IBL Encoding", selection: imageBasedLightingEncodingBinding) {
                            Text("sRGB").tag(ColorEncoding.sRGB)
                            Text("Linear").tag(ColorEncoding.linear)
                        }
                        .pickerStyle(.segmented)

                        MaterialVectorFields(
                            title: "Diffuse",
                            x: imageBasedLightingDiffuseColorBinding(axis: \.x),
                            y: imageBasedLightingDiffuseColorBinding(axis: \.y),
                            z: imageBasedLightingDiffuseColorBinding(axis: \.z)
                        )

                        MaterialScalarField(
                            title: "Diffuse Intensity",
                            value: imageBasedLightingDiffuseIntensityBinding,
                            range: 0...2
                        )

                        MaterialVectorFields(
                            title: "Specular",
                            x: imageBasedLightingSpecularColorBinding(axis: \.x),
                            y: imageBasedLightingSpecularColorBinding(axis: \.y),
                            z: imageBasedLightingSpecularColorBinding(axis: \.z)
                        )

                        MaterialScalarField(
                            title: "Specular Intensity",
                            value: imageBasedLightingSpecularIntensityBinding,
                            range: 0...2
                        )
                    }
                }
            }
            .padding(16)
            .frame(maxWidth: .infinity, alignment: .topLeading)
        }
        .background(Color(nsColor: .windowBackgroundColor).ignoresSafeArea())
    }

    private var scene: AtomicFoundation.Scene {
        controls.scene
    }

    private var backgroundModeBinding: Binding<InspectorBackgroundMode> {
        Binding(
            get: {
                switch scene.environment.background {
                case .rendererDefault:
                    return .rendererDefault
                case .color:
                    return .color
                }
            },
            set: { mode in
                mutateEnvironment { environment in
                    switch mode {
                    case .rendererDefault:
                        environment.background = .rendererDefault
                    case .color:
                        environment.background = currentBackgroundColor()
                    }
                }
            }
        )
    }

    private var backgroundEncodingBinding: Binding<ColorEncoding> {
        Binding(
            get: {
                switch scene.environment.background {
                case .rendererDefault:
                    return .linear
                case .color(_, let colorEncoding):
                    return colorEncoding
                }
            },
            set: { colorEncoding in
                mutateEnvironment { environment in
                    let color = currentBackgroundVector()
                    environment.background = .color(color, colorEncoding: colorEncoding)
                }
            }
        )
    }

    private var ambientOverrideBinding: Binding<Bool> {
        Binding(
            get: {
                scene.environment.ambientLight != nil
            },
            set: { isEnabled in
                mutateEnvironment { environment in
                    environment.ambientLight = isEnabled ? currentAmbientLight() : nil
                }
            }
        )
    }

    private var environmentLightingBinding: Binding<Bool> {
        Binding(
            get: {
                scene.environment.lighting != nil
            },
            set: { isEnabled in
                mutateEnvironment { environment in
                    environment.lighting = isEnabled ? currentEnvironmentLighting() : nil
                }
            }
        )
    }

    private var imageBasedLightingBinding: Binding<Bool> {
        Binding(
            get: {
                scene.environment.imageBasedLighting != nil
            },
            set: { isEnabled in
                mutateEnvironment { environment in
                    environment.imageBasedLighting = isEnabled ? currentImageBasedLighting() : nil
                }
            }
        )
    }

    private var environmentLightingEncodingBinding: Binding<ColorEncoding> {
        Binding(
            get: {
                currentEnvironmentLighting().colorEncoding
            },
            set: { colorEncoding in
                mutateEnvironment { environment in
                    var lighting = currentEnvironmentLighting()
                    lighting.colorEncoding = colorEncoding
                    environment.lighting = lighting
                }
            }
        )
    }

    private var imageBasedLightingEncodingBinding: Binding<ColorEncoding> {
        Binding(
            get: {
                currentImageBasedLighting().colorEncoding
            },
            set: { colorEncoding in
                mutateEnvironment { environment in
                    var lighting = currentImageBasedLighting()
                    lighting.colorEncoding = colorEncoding
                    environment.imageBasedLighting = lighting
                }
            }
        )
    }

    private func backgroundColorBinding(axis: WritableKeyPath<Vector3, Float>) -> Binding<Float> {
        Binding(
            get: {
                currentBackgroundVector()[keyPath: axis]
            },
            set: { value in
                mutateEnvironment { environment in
                    var color = currentBackgroundVector()
                    color[keyPath: axis] = max(0, min(1, value))
                    environment.background = .color(color, colorEncoding: currentBackgroundEncoding())
                }
            }
        )
    }

    private func ambientLightBinding(axis: WritableKeyPath<Vector3, Float>) -> Binding<Float> {
        Binding(
            get: {
                currentAmbientLight()[keyPath: axis]
            },
            set: { value in
                mutateEnvironment { environment in
                    var ambient = currentAmbientLight()
                    ambient[keyPath: axis] = max(0, value)
                    environment.ambientLight = ambient
                }
            }
        )
    }

    private func environmentLightingColorBinding(axis: WritableKeyPath<Vector3, Float>) -> Binding<Float> {
        Binding(
            get: {
                currentEnvironmentLighting().color[keyPath: axis]
            },
            set: { value in
                mutateEnvironment { environment in
                    var lighting = currentEnvironmentLighting()
                    lighting.color[keyPath: axis] = max(0, min(1, value))
                    environment.lighting = lighting
                }
            }
        )
    }

    private func imageBasedLightingDiffuseColorBinding(axis: WritableKeyPath<Vector3, Float>) -> Binding<Float> {
        Binding(
            get: {
                currentImageBasedLighting().diffuseColor[keyPath: axis]
            },
            set: { value in
                mutateEnvironment { environment in
                    var lighting = currentImageBasedLighting()
                    lighting.diffuseColor[keyPath: axis] = max(0, min(1, value))
                    environment.imageBasedLighting = lighting
                }
            }
        )
    }

    private func imageBasedLightingSpecularColorBinding(axis: WritableKeyPath<Vector3, Float>) -> Binding<Float> {
        Binding(
            get: {
                currentImageBasedLighting().specularColor[keyPath: axis]
            },
            set: { value in
                mutateEnvironment { environment in
                    var lighting = currentImageBasedLighting()
                    lighting.specularColor[keyPath: axis] = max(0, min(1, value))
                    environment.imageBasedLighting = lighting
                }
            }
        )
    }

    private var environmentLightingIntensityBinding: Binding<Float> {
        Binding(
            get: {
                currentEnvironmentLighting().intensity
            },
            set: { value in
                mutateEnvironment { environment in
                    var lighting = currentEnvironmentLighting()
                    lighting.intensity = max(0, value)
                    environment.lighting = lighting
                }
            }
        )
    }

    private var imageBasedLightingDiffuseIntensityBinding: Binding<Float> {
        Binding(
            get: {
                currentImageBasedLighting().diffuseIntensity
            },
            set: { value in
                mutateEnvironment { environment in
                    var lighting = currentImageBasedLighting()
                    lighting.diffuseIntensity = max(0, value)
                    environment.imageBasedLighting = lighting
                }
            }
        )
    }

    private var imageBasedLightingSpecularIntensityBinding: Binding<Float> {
        Binding(
            get: {
                currentImageBasedLighting().specularIntensity
            },
            set: { value in
                mutateEnvironment { environment in
                    var lighting = currentImageBasedLighting()
                    lighting.specularIntensity = max(0, value)
                    environment.imageBasedLighting = lighting
                }
            }
        )
    }

    private func mutateEnvironment(_ update: (inout SceneEnvironment) -> Void) {
        var environment = scene.environment
        update(&environment)
        scene.environment = environment
    }

    private func currentBackgroundColor() -> SceneBackground {
        .color(currentBackgroundVector(), colorEncoding: currentBackgroundEncoding())
    }

    private func currentBackgroundVector() -> Vector3 {
        switch scene.environment.background {
        case .rendererDefault:
            return Vector3(0.02, 0.02, 0.025)
        case .color(let color, _):
            return color
        }
    }

    private func currentBackgroundEncoding() -> ColorEncoding {
        switch scene.environment.background {
        case .rendererDefault:
            return .linear
        case .color(_, let colorEncoding):
            return colorEncoding
        }
    }

    private func currentAmbientLight() -> Vector3 {
        scene.environment.ambientLight ?? Vector3(0.08, 0.09, 0.1)
    }

    private func currentEnvironmentLighting() -> SceneEnvironmentLighting {
        scene.environment.lighting ?? SceneEnvironmentLighting(
            color: Vector3(0.8, 0.9, 1.0),
            colorEncoding: .sRGB,
            intensity: 0.15
        )
    }

    private func currentImageBasedLighting() -> SceneImageBasedLighting {
        scene.environment.imageBasedLighting ?? SceneImageBasedLighting(
            diffuseColor: Vector3(0.72, 0.82, 1.0),
            specularColor: Vector3(1.0, 0.95, 0.86),
            colorEncoding: .sRGB,
            diffuseIntensity: 0.1,
            specularIntensity: 0.35
        )
    }
}

private struct SelectionTransformInspector: View {
    let controls: InteriorViewerControls
    let renderer: (any Renderer)?
    let onRendererSettingsChanged: () -> Void
    let selectedNode: Node?

    @State private var baselineTransforms: [ObjectIdentifier: TransformSnapshot] = [:]

    var body: some View {
        let selectedNodeID = selectedNode.map(ObjectIdentifier.init)

        ScrollView {
            VStack(alignment: .leading, spacing: 16) {
                InspectorPanel(title: "Selection") {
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

                InspectorPanel(title: "Transform") {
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

            if let selectedNode {
                NodeDetailsInspectorSection(node: selectedNode)

                if let light = selectedNode.getComponent(LightComponent.self) {
                    LightInspectorSection(
                        light: light,
                        renderer: renderer,
                        onRendererSettingsChanged: onRendererSettingsChanged
                    )
                }

                if let camera = selectedNode.getComponent(CameraComponent.self) {
                    CameraInspectorSection(camera: camera)
                }

                if selectedMaterial != nil {
                    MaterialInspectorSection(material: selectedMaterial)
                }
            }
            }
            .padding(16)
            .frame(maxWidth: .infinity, alignment: .topLeading)
        }
        .background(Color(nsColor: .windowBackgroundColor).ignoresSafeArea())
        .id(selectedNodeID)
        .onAppear {
            captureBaselineIfNeeded(for: selectedNode)
        }
        .onChange(of: selectedNodeID) { _, _ in
            captureBaselineIfNeeded(for: selectedNode)
        }
    }

    private var selectedMaterial: (any AtomicFoundation.Material)? {
        selectedNode?.getComponent(MeshComponent.self)?.material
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

private struct MaterialPreviewView: View {
    let material: any AtomicFoundation.Material

    @State private var runtime: EngineRuntime?
    @State private var errorMessage: String?

    private var materialIdentity: ObjectIdentifier {
        ObjectIdentifier(material as AnyObject)
    }

    var body: some View {
        ZStack {
            Color.black

            if let runtime {
                EngineView(runtime: runtime)
                    .allowsHitTesting(false)
            } else if let errorMessage {
                Text(errorMessage)
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    .multilineTextAlignment(.center)
                    .padding(8)
            } else {
                ProgressView()
                    .controlSize(.small)
            }
        }
        .task(id: materialIdentity) {
            configureRuntime()
        }
    }

    @MainActor
    private func configureRuntime() {
        do {
            runtime = try makeRuntime()
            errorMessage = nil
        } catch {
            runtime = nil
            errorMessage = "Preview unavailable"
        }
    }

    @MainActor
    private func makeRuntime() throws -> EngineRuntime {
        let runtime = try EngineRuntime()
        runtime.renderer.toneMappingMode = .acesApproximation
        runtime.renderer.exposure = -0.1
        runtime.renderer.applyQualityPreset(.performance)

        let scene = Scene(environment: SceneEnvironment(
            background: .color(Vector3(0.015, 0.015, 0.018), colorEncoding: .linear),
            ambientLight: Vector3(0.015, 0.016, 0.018),
            lighting: SceneEnvironmentLighting(
                color: Vector3(0.05, 0.06, 0.07),
                colorEncoding: .linear,
                intensity: 0.4
            ),
            imageBasedLighting: SceneImageBasedLighting(
                diffuseColor: Vector3(0.55, 0.62, 0.72),
                specularColor: Vector3(1.0, 0.94, 0.84),
                colorEncoding: .sRGB,
                diffuseIntensity: 0.18,
                specularIntensity: 0.9
            )
        ))
        scene.addCamera(
            name: "Preview Camera",
            position: Vector3(0, 0.05, 3.1),
            lookAt: Vector3(0, 0, 0),
            fov: 32,
            near: 0.05,
            far: 20
        )
        scene.addLight(
            name: "Preview Key Light",
            type: .directional,
            color: Vector3(1, 0.95, 0.85),
            intensity: 2.6,
            rotation: Vector3(-0.75, -0.65, 0)
        )
        scene.addLight(
            name: "Preview Fill Light",
            type: .point,
            color: Vector3(0.42, 0.55, 1),
            intensity: 0.55,
            range: 5,
            position: Vector3(-1.8, 1.5, 2.2)
        )
        scene.addMesh(
            name: "Material Preview Sphere",
            mesh: Primitives.sphere(radius: 1, latitudeSegments: 48, longitudeSegments: 96),
            material: material,
            isSelectable: false
        )
        runtime.setScene(scene)
        return runtime
    }
}

private struct MaterialInspectorSection: View {
    let material: (any AtomicFoundation.Material)?

    var body: some View {
        InspectorPanel(title: "Material") {
            if let material {
                LabeledContent("Type") {
                    Text(materialTypeName(material))
                }

                MaterialPreviewView(material: material)
                    .frame(height: 180)
                    .clipShape(RoundedRectangle(cornerRadius: 6))
                    .overlay {
                        RoundedRectangle(cornerRadius: 6)
                            .stroke(.secondary.opacity(0.25), lineWidth: 1)
                    }

                MaterialVectorFields(
                    title: "Base Color",
                    x: materialColorBinding(axis: \.x),
                    y: materialColorBinding(axis: \.y),
                    z: materialColorBinding(axis: \.z)
                )

                MaterialScalarField(
                    title: "Roughness",
                    value: materialScalarBinding(
                        get: { $0.roughness },
                        set: { $0.roughness = $1 }
                    ),
                    range: SurfaceProperties.minimumRoughness...1
                )

                MaterialScalarField(
                    title: "Metallic",
                    value: materialScalarBinding(
                        get: { $0.metallic },
                        set: { $0.metallic = $1 }
                    ),
                    range: 0...1
                )

                MaterialScalarField(
                    title: "Specular",
                    value: materialScalarBinding(
                        get: { $0.specularStrength },
                        set: { $0.specularStrength = $1 }
                    ),
                    range: 0...2
                )

                Picker("Cull Mode", selection: cullModeBinding) {
                    Text("Back").tag(MaterialCullMode.back)
                    Text("Front").tag(MaterialCullMode.front)
                    Text("None").tag(MaterialCullMode.none)
                }
                .pickerStyle(.segmented)

                materialToggles(for: material)

                if let textureMaterial = material as? TextureMaterial {
                    textureRows(for: textureMaterial)
                    MaterialScalarField(
                        title: "Roughness Factor",
                        value: textureFactorBinding(
                            textureMaterial,
                            get: { $0.roughness },
                            set: { $0.roughness = $1 }
                        ),
                        range: 0...2
                    )
                    MaterialScalarField(
                        title: "Metallic Factor",
                        value: textureFactorBinding(
                            textureMaterial,
                            get: { $0.metallic },
                            set: { $0.metallic = $1 }
                        ),
                        range: 0...2
                    )
                    MaterialScalarField(
                        title: "AO Strength",
                        value: textureFactorBinding(
                            textureMaterial,
                            get: { $0.ambientOcclusionStrength },
                            set: { $0.ambientOcclusionStrength = $1 }
                        ),
                        range: 0...1
                    )
                    MaterialVector2Fields(
                        title: "UV Scale",
                        x: textureUVScaleBinding(textureMaterial, axis: \.x),
                        y: textureUVScaleBinding(textureMaterial, axis: \.y)
                    )
                    MaterialVector2Fields(
                        title: "UV Offset",
                        x: textureUVOffsetBinding(textureMaterial, axis: \.x),
                        y: textureUVOffsetBinding(textureMaterial, axis: \.y)
                    )
                }
            } else {
                Text("No material")
                    .foregroundStyle(.secondary)
            }
        }
    }

    private var cullModeBinding: Binding<MaterialCullMode> {
        Binding(
            get: {
                switch material {
                case let basic as BasicMaterial:
                    return basic.cullMode
                case let textured as TextureMaterial:
                    return textured.cullMode
                default:
                    return .back
                }
            },
            set: { value in
                switch material {
                case let basic as BasicMaterial:
                    basic.cullMode = value
                case let textured as TextureMaterial:
                    textured.cullMode = value
                default:
                    break
                }
            }
        )
    }

    private func materialColorBinding(axis: WritableKeyPath<Vector3, Float>) -> Binding<Float> {
        Binding(
            get: {
                materialSurface?.baseColor[keyPath: axis] ?? 0
            },
            set: { value in
                guard var surface = materialSurface else { return }
                surface.baseColor[keyPath: axis] = max(0, min(1, value))
                setMaterialSurface(surface)
            }
        )
    }

    private func materialScalarBinding(
        get: @escaping (SurfaceProperties) -> Float,
        set: @escaping (inout SurfaceProperties, Float) -> Void
    ) -> Binding<Float> {
        Binding(
            get: {
                guard let surface = materialSurface else { return 0 }
                return get(surface)
            },
            set: { value in
                guard var surface = materialSurface else { return }
                set(&surface, value)
                setMaterialSurface(surface)
            }
        )
    }

    private var materialSurface: SurfaceProperties? {
        switch material {
        case let basic as BasicMaterial:
            return basic.surface
        case let textured as TextureMaterial:
            return textured.surface
        default:
            return nil
        }
    }

    private func setMaterialSurface(_ surface: SurfaceProperties) {
        switch material {
        case let basic as BasicMaterial:
            basic.surface = surface
        case let textured as TextureMaterial:
            textured.surface = surface
        default:
            break
        }
    }

    @ViewBuilder
    private func materialToggles(for material: any AtomicFoundation.Material) -> some View {
        switch material {
        case let basic as BasicMaterial:
            MaterialToggle("Lighting", isOn: Binding(
                get: { basic.lightingEnabled },
                set: { basic.lightingEnabled = $0 }
            ))
            MaterialToggle("Emissive", isOn: Binding(
                get: { basic.isEmissive },
                set: { basic.isEmissive = $0 }
            ))
            MaterialToggle("Vertex Color", isOn: Binding(
                get: { basic.usesVertexColor },
                set: { basic.usesVertexColor = $0 }
            ))
        case let textured as TextureMaterial:
            MaterialToggle("Lighting", isOn: Binding(
                get: { textured.lightingEnabled },
                set: { textured.lightingEnabled = $0 }
            ))
        default:
            EmptyView()
        }
    }

    @ViewBuilder
    private func textureRows(for material: TextureMaterial) -> some View {
        LabeledContent("Diffuse") {
            Text(textureName(material.diffuseTexture))
                .lineLimit(1)
                .truncationMode(.middle)
        }
        LabeledContent("Specular") {
            Text(textureName(material.specularTexture))
                .lineLimit(1)
                .truncationMode(.middle)
        }
        LabeledContent("Normal") {
            Text(textureName(material.normalTexture))
                .lineLimit(1)
                .truncationMode(.middle)
        }
        LabeledContent("Roughness") {
            Text(textureName(material.roughnessTexture))
                .lineLimit(1)
                .truncationMode(.middle)
        }
        LabeledContent("Metallic") {
            Text(textureName(material.metallicTexture))
                .lineLimit(1)
                .truncationMode(.middle)
        }
        LabeledContent("AO") {
            Text(textureName(material.ambientOcclusionTexture))
                .lineLimit(1)
                .truncationMode(.middle)
        }
        LabeledContent("ORM") {
            Text(textureName(material.occlusionRoughnessMetallicTexture))
                .lineLimit(1)
                .truncationMode(.middle)
        }
    }

    private func textureFactorBinding(
        _ material: TextureMaterial,
        get: @escaping (MaterialTextureFactors) -> Float,
        set: @escaping (inout MaterialTextureFactors, Float) -> Void
    ) -> Binding<Float> {
        Binding(
            get: { get(material.textureFactors) },
            set: { value in
                var factors = material.textureFactors
                set(&factors, value)
                material.textureFactors = factors
            }
        )
    }

    private func textureUVScaleBinding(_ material: TextureMaterial, axis: WritableKeyPath<Vector2, Float>) -> Binding<Float> {
        Binding(
            get: { material.uvTransform.scale[keyPath: axis] },
            set: { value in
                material.uvTransform.scale[keyPath: axis] = max(0.001, value)
            }
        )
    }

    private func textureUVOffsetBinding(_ material: TextureMaterial, axis: WritableKeyPath<Vector2, Float>) -> Binding<Float> {
        Binding(
            get: { material.uvTransform.offset[keyPath: axis] },
            set: { value in
                material.uvTransform.offset[keyPath: axis] = value
            }
        )
    }

    private func materialTypeName(_ material: any AtomicFoundation.Material) -> String {
        switch material {
        case is BasicMaterial:
            return "Basic"
        case is TextureMaterial:
            return "Textured"
        default:
            return "Custom"
        }
    }

    private func textureName(_ reference: TextureReference?) -> String {
        reference?.url.lastPathComponent ?? "None"
    }
}

private struct NodeDetailsInspectorSection: View {
    let node: Node

    var body: some View {
        InspectorPanel(title: "Node") {
            LabeledContent("Children") {
                Text("\(node.children.count)")
                    .monospacedDigit()
            }

            LabeledContent("Components") {
                Text(componentSummary)
                    .lineLimit(1)
                    .truncationMode(.middle)
            }
        }
    }

    private var componentSummary: String {
        var names: [String] = []
        if node.getComponent(CameraComponent.self) != nil {
            names.append("Camera")
        }
        if node.getComponent(LightComponent.self) != nil {
            names.append("Light")
        }
        if node.getComponent(MeshComponent.self) != nil {
            names.append("Mesh")
        }
        return names.isEmpty ? "None" : names.joined(separator: ", ")
    }
}

private struct LightInspectorSection: View {
    let light: LightComponent
    let renderer: (any Renderer)?
    let onRendererSettingsChanged: () -> Void

    var body: some View {
        InspectorPanel(title: "Light") {
            Picker("Type", selection: typeBinding) {
                Text("Point").tag(LightType.point)
                Text("Directional").tag(LightType.directional)
                Text("Ambient").tag(LightType.ambient)
            }
            .pickerStyle(.segmented)

            MaterialVectorFields(
                title: "Color",
                x: colorBinding(axis: \.x),
                y: colorBinding(axis: \.y),
                z: colorBinding(axis: \.z)
            )

            MaterialScalarField(
                title: "Intensity",
                value: intensityBinding,
                range: 0...8
            )

            if light.type == .point {
                MaterialScalarField(
                    title: "Range",
                    value: rangeBinding,
                    range: 0.1...50
                )
            }

            if light.type == .directional, renderer != nil {
                Divider()

                MaterialToggle("Shadows", isOn: shadowEnabledBinding)

                MaterialScalarField(
                    title: "Strength",
                    value: shadowStrengthBinding,
                    range: 0...1
                )

                MaterialScalarField(
                    title: "Bias",
                    value: shadowBiasBinding,
                    range: 0...0.02,
                    fractionLength: 4
                )

                MaterialScalarField(
                    title: "Slope Bias",
                    value: shadowSlopeBiasBinding,
                    range: 0...0.02,
                    fractionLength: 4
                )

                Picker("Map Size", selection: shadowMapSizeBinding) {
                    Text("1024").tag(1024)
                    Text("2048").tag(2048)
                    Text("4096").tag(4096)
                }
                .pickerStyle(.segmented)
            }
        }
    }

    private var typeBinding: Binding<LightType> {
        Binding(
            get: { light.type },
            set: { light.type = $0 }
        )
    }

    private func colorBinding(axis: WritableKeyPath<Vector3, Float>) -> Binding<Float> {
        Binding(
            get: {
                light.color[keyPath: axis]
            },
            set: { value in
                var color = light.color
                color[keyPath: axis] = max(0, min(1, value))
                light.color = color
            }
        )
    }

    private var intensityBinding: Binding<Float> {
        Binding(
            get: { light.intensity },
            set: { light.intensity = max(0, $0) }
        )
    }

    private var rangeBinding: Binding<Float> {
        Binding(
            get: { light.range },
            set: { light.range = max(0.1, $0) }
        )
    }

    private var shadowEnabledBinding: Binding<Bool> {
        Binding(
            get: {
                renderer?.shadowSettings.isEnabled ?? false
            },
            set: { value in
                guard let renderer else { return }
                onRendererSettingsChanged()
                var settings = renderer.shadowSettings
                settings.isEnabled = value
                renderer.shadowSettings = settings
            }
        )
    }

    private var shadowStrengthBinding: Binding<Float> {
        Binding(
            get: {
                renderer?.shadowSettings.strength ?? 0
            },
            set: { value in
                guard let renderer else { return }
                onRendererSettingsChanged()
                var settings = renderer.shadowSettings
                settings.strength = value
                renderer.shadowSettings = settings
            }
        )
    }

    private var shadowBiasBinding: Binding<Float> {
        Binding(
            get: {
                renderer?.shadowSettings.bias ?? 0
            },
            set: { value in
                guard let renderer else { return }
                onRendererSettingsChanged()
                var settings = renderer.shadowSettings
                settings.bias = value
                renderer.shadowSettings = settings
            }
        )
    }

    private var shadowSlopeBiasBinding: Binding<Float> {
        Binding(
            get: {
                renderer?.shadowSettings.slopeBias ?? 0
            },
            set: { value in
                guard let renderer else { return }
                onRendererSettingsChanged()
                var settings = renderer.shadowSettings
                settings.slopeBias = value
                renderer.shadowSettings = settings
            }
        )
    }

    private var shadowMapSizeBinding: Binding<Int> {
        Binding(
            get: {
                renderer?.shadowSettings.mapSize ?? 2048
            },
            set: { value in
                guard let renderer else { return }
                onRendererSettingsChanged()
                var settings = renderer.shadowSettings
                settings.mapSize = value
                renderer.shadowSettings = settings
            }
        )
    }
}

private struct CameraInspectorSection: View {
    let camera: CameraComponent

    var body: some View {
        InspectorPanel(title: "Camera") {
            MaterialScalarField(
                title: "FOV",
                value: fovBinding,
                range: 1...140
            )

            MaterialScalarField(
                title: "Near",
                value: nearBinding,
                range: 0.01...10
            )

            MaterialScalarField(
                title: "Far",
                value: farBinding,
                range: 1...5000
            )
        }
    }

    private var fovBinding: Binding<Float> {
        Binding(
            get: { camera.fieldOfViewYDegrees },
            set: { camera.fieldOfViewYDegrees = $0 }
        )
    }

    private var nearBinding: Binding<Float> {
        Binding(
            get: { camera.near },
            set: { camera.near = $0 }
        )
    }

    private var farBinding: Binding<Float> {
        Binding(
            get: { camera.far },
            set: { camera.far = $0 }
        )
    }
}

private struct InspectorPanel<Content: View>: View {
    let title: String
    @ViewBuilder var content: Content

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            Text(title)
                .font(.headline)
                .foregroundStyle(.secondary)

            VStack(alignment: .leading, spacing: 12) {
                content
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            .padding(12)
            .background(Color(nsColor: .controlBackgroundColor))
            .clipShape(RoundedRectangle(cornerRadius: 8))
        }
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

private struct MaterialVectorFields: View {
    let title: String
    @Binding var x: Float
    @Binding var y: Float
    @Binding var z: Float

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text(title)
                .font(.caption)
                .foregroundStyle(.secondary)

            Grid(horizontalSpacing: 8, verticalSpacing: 8) {
                GridRow {
                    channelField("R", value: $x)
                    channelField("G", value: $y)
                    channelField("B", value: $z)
                }
            }
        }
    }

    private func channelField(_ label: String, value: Binding<Float>) -> some View {
        VStack(alignment: .leading, spacing: 3) {
            Text(label)
                .font(.caption2)
                .foregroundStyle(.secondary)

            TextField(
                label,
                value: value,
                format: .number.precision(.fractionLength(2))
            )
            .textFieldStyle(.roundedBorder)
            .monospacedDigit()
            .frame(minWidth: 64)
        }
    }
}

private struct MaterialScalarField: View {
    let title: String
    @Binding var value: Float
    let range: ClosedRange<Float>
    var fractionLength = 2
    @State private var displayedValue: Float?

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack {
                Text(title)
                    .font(.caption)
                    .foregroundStyle(.secondary)
                Spacer()
                TextField(
                    title,
                    value: fieldValueBinding,
                    format: .number.precision(.fractionLength(fractionLength))
                )
                .textFieldStyle(.roundedBorder)
                .monospacedDigit()
                .frame(width: 72)
            }

            Slider(value: fieldValueBinding, in: range)
        }
        .onAppear {
            displayedValue = clamped(value)
        }
        .onChange(of: value) { _, newValue in
            displayedValue = clamped(newValue)
        }
    }

    private var fieldValueBinding: Binding<Float> {
        Binding(
            get: {
                displayedValue ?? value
            },
            set: { newValue in
                let safeValue = clamped(newValue)
                displayedValue = safeValue
                value = safeValue
            }
        )
    }

    private func clamped(_ value: Float) -> Float {
        max(range.lowerBound, min(range.upperBound, value))
    }
}

private struct MaterialToggle: View {
    let title: String
    @Binding var isOn: Bool
    @State private var displayedValue: Bool?

    init(_ title: String, isOn: Binding<Bool>) {
        self.title = title
        self._isOn = isOn
    }

    var body: some View {
        Toggle(title, isOn: toggleBinding)
            .onAppear {
                displayedValue = isOn
            }
            .onChange(of: isOn) { _, newValue in
                displayedValue = newValue
            }
    }

    private var toggleBinding: Binding<Bool> {
        Binding(
            get: {
                displayedValue ?? isOn
            },
            set: { newValue in
                displayedValue = newValue
                isOn = newValue
            }
        )
    }
}

private struct MaterialVector2Fields: View {
    let title: String
    @Binding var x: Float
    @Binding var y: Float

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text(title)
                .font(.caption)
                .foregroundStyle(.secondary)

            Grid(horizontalSpacing: 8, verticalSpacing: 8) {
                GridRow {
                    axisField("U", value: $x)
                    axisField("V", value: $y)
                }
            }
        }
    }

    private func axisField(_ label: String, value: Binding<Float>) -> some View {
        VStack(alignment: .leading, spacing: 3) {
            Text(label)
                .font(.caption2)
                .foregroundStyle(.secondary)

            TextField(
                label,
                value: value,
                format: .number.precision(.fractionLength(2))
            )
            .textFieldStyle(.roundedBorder)
            .monospacedDigit()
            .frame(minWidth: 64)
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
                statRow("GPU Lights", "\(stats.lightCount)")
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

//
//  MainView.swift
//  DemoApp
//
//  Created by Artem Shuba on 24/08/2025.
//

import SwiftUI
import HardcoreEngine

struct MainView: View {
    private enum Demos: CaseIterable, CustomStringConvertible {
        case primitives
        case bsp
        
        var description: String {
            switch self {
            case .primitives:
                "Primitives"
            case .bsp:
                "BSP Map"
            }
        }
    }
    
    private let renderer: MetalRenderer
    private let engine: Engine
    
    @State
    private var cameraX: Float = 0
    
    @State
    private var cameraY: Float = 0
    
    @State
    private var cameraZ: Float = -3
    
    @State
    private var selectedDemo: Demos = .primitives
    
    @State
    private var showInspector: Bool = true
    
    @State
    private var enableWireframe: Bool = false
    
    init() {
        renderer = try! MetalRenderer()
        engine = Engine(renderer: renderer)
    }
    
    var body: some View {
        EngineHostView(engine: engine, renderer: renderer)
            .inspector(isPresented: $showInspector) {
                List {
                    Section("Demo") {
                        Picker("Selected demo", selection: $selectedDemo) {
                            ForEach(Demos.allCases, id: \.self) { demo in
                                Text(demo.description)
                            }
                        }
                    }
                    
                    Section("Camera position") {
                        HStack {
                            TextField("X", value: $cameraX, format: .number)
                                .onSubmit {
                                    updateCameraPosition()
                                }
                            TextField("Y", value: $cameraY, format: .number)
                                .onSubmit {
                                    updateCameraPosition()
                                }
                            TextField("Z", value: $cameraZ, format: .number)
                                .onSubmit {
                                    updateCameraPosition()
                                }
                        }
                    }
                    
                    Section("Wireframe") {
                        Toggle(isOn: $enableWireframe) {
                            Text("Enable Wireframe Mode")
                        }
                        .onChange(of: enableWireframe) { _, _ in
                            renderer.isWireframeModeEnabled = enableWireframe
                        }
                    }
                }
                .listStyle(.sidebar)
            }
            .onAppear {
                setupBasicScene()
            }
            .onChange(of: selectedDemo) {
                
            }
    }
    
    private func setupBasicScene() {
        let cam = Camera()
        cam.position = Vector3(cameraX, cameraY, cameraZ)
        cam.target   = Vector3(0, 0, 0)

        let scene = Scene(camera: cam)
        scene.items = [
            RenderItem(mesh: Primitives.cube(), transform: Transform())
        ]
        
        engine.setScene(scene)
    }
    
    private func updateCameraPosition() {
        engine.scene?.camera.position = Vector3(cameraX, cameraY, cameraZ)
    }
}

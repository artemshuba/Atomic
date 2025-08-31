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
    private var selectedDemo: Demos = .primitives
    
    init() {
        renderer = try! MetalRenderer()
        engine = Engine(renderer: renderer)
    }
    
    var body: some View {
        NavigationSplitView {
            List(Demos.allCases, id: \.self, selection: $selectedDemo) { demo in
                Text(demo.description)
            }
        } detail: {
            EngineHostView(engine: engine, renderer: renderer)
        }
        .navigationSplitViewStyle(.prominentDetail)
        .onAppear {
            setupBasicScene()
        }
        .onChange(of: selectedDemo) {
            
        }
    }
    
    private func setupBasicScene() {
        let cam = Camera()
        cam.position = Vector3(0, 0, -3)   // камеру чуть назад
        cam.target   = Vector3(0, 0, 0)

        let scene = Scene(camera: cam)
        let triangle = RenderItem(mesh: makeTriangle(), transform: Transform())
        scene.items = [triangle]
        
        engine.setScene(scene)
    }
    
    private func makeTriangle() -> Mesh {
        let v: [Vertex] = [
            Vertex(position: Vector3(0,  1, 0), color: Vector3(1, 0, 0)), // красный верх
            Vertex(position: Vector3(-1, -1, 0), color: Vector3(0, 1, 0)), // зелёный низ слева
            Vertex(position: Vector3(1, -1, 0), color: Vector3(0, 0, 1)), // синий низ справа
        ]
        let i: [UInt16] = [0, 1, 2] // один треугольник
        return Mesh(vertices: v, indices: i)
    }
}

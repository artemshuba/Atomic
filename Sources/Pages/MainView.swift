//
//  MainView.swift
//  DemoApp
//
//  Created by Artem Shuba on 24/08/2025.
//

import SwiftUI
import HardcoreCore
import HardcoreEngine
import HardcoreMetal
import HardcoreRender
import HardcoreInput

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
    
    @State
    private var engine: Engine = {
        let metalBackend = try! GraphicsBackendFactory.createMetalBackend()
        return Engine(renderer: metalBackend.renderer)
    }()
    
    @State
    private var selectedDemo: Demos = .primitives
    
    var body: some View {
        NavigationSplitView {
            List(Demos.allCases, id: \.self, selection: $selectedDemo) { demo in
                Text(demo.description)
            }
        } detail: {
            MetalView(engine: engine)
        }
        .navigationSplitViewStyle(.prominentDetail)
        .onAppear {
            updateScene()
        }
        .onChange(of: selectedDemo) {
            updateScene()
        }
    }
    
    private func updateScene() {
        switch selectedDemo {
        case .primitives:
            Task { @MainActor in await makePrimitivesScene() }
        case .bsp:
            Task { @MainActor in await makeBspScene() }
        }
    }
    
    private func makePrimitivesScene() async {
        let mesh = createCubeMesh(size: 10)
        let cubeGeometry = SceneGeometry(mesh: mesh, material: Material(name: ""), transform: Transform(), bounds: AABB())
        
        let camera = Camera(position: Vector3(0, 0, -25),
                            rotation: Quaternion.identity)
        let cameraController = FirstPersonCameraController(camera: camera)
        let inputManager = InputManager()
        
        let scene = Scene(with: camera, cameraController, inputManager)
        
        // Load geometry into scene
        scene.addGeometry([cubeGeometry])

        self.engine.setScene(scene)
    }
    
    private func makeBspScene() async {
        let bspLoader = BSPLoader(graphicsDevice: engine.graphicsDevice)
        let sceneGeometry = try! await bspLoader.loadBspMapAsGeometry(from: "dm1")
        
        let camera = Camera(position: Vector3(224, 1100, -1140), rotation: Quaternion.identity)
        let cameraController = FirstPersonCameraController(camera: camera)
        let inputManager = InputManager()
        
        let scene = Scene(with: camera, cameraController, inputManager)
        
        print("Successfully loaded BSP map: \(sceneGeometry.count) geometry pieces")
        
        // Load geometry into scene
        scene.addGeometry(sceneGeometry)

        self.engine.setScene(scene)
    }
    
    private func createCubeMesh(name: String = "Cube", size: Float = 1.0) -> Mesh {
        let halfSize = size * 0.5
        
        // Определяем 8 вершин куба
        let vertices: [Vertex] = [
            // Front face (Z = +halfSize)
            Vertex(position: Vector3(-halfSize, -halfSize, +halfSize), normal: Vector3(0, 0, 1), uv: Vector2(0, 0)),
            Vertex(position: Vector3(+halfSize, -halfSize, +halfSize), normal: Vector3(0, 0, 1), uv: Vector2(1, 0)),
            Vertex(position: Vector3(+halfSize, +halfSize, +halfSize), normal: Vector3(0, 0, 1), uv: Vector2(1, 1)),
            Vertex(position: Vector3(-halfSize, +halfSize, +halfSize), normal: Vector3(0, 0, 1), uv: Vector2(0, 1)),
            
            // Back face (Z = -halfSize)
            Vertex(position: Vector3(-halfSize, -halfSize, -halfSize), normal: Vector3(0, 0, -1), uv: Vector2(1, 0)),
            Vertex(position: Vector3(+halfSize, -halfSize, -halfSize), normal: Vector3(0, 0, -1), uv: Vector2(0, 0)),
            Vertex(position: Vector3(+halfSize, +halfSize, -halfSize), normal: Vector3(0, 0, -1), uv: Vector2(0, 1)),
            Vertex(position: Vector3(-halfSize, +halfSize, -halfSize), normal: Vector3(0, 0, -1), uv: Vector2(1, 1)),
            
            // Left face (X = -halfSize)
            Vertex(position: Vector3(-halfSize, -halfSize, -halfSize), normal: Vector3(-1, 0, 0), uv: Vector2(0, 0)),
            Vertex(position: Vector3(-halfSize, -halfSize, +halfSize), normal: Vector3(-1, 0, 0), uv: Vector2(1, 0)),
            Vertex(position: Vector3(-halfSize, +halfSize, +halfSize), normal: Vector3(-1, 0, 0), uv: Vector2(1, 1)),
            Vertex(position: Vector3(-halfSize, +halfSize, -halfSize), normal: Vector3(-1, 0, 0), uv: Vector2(0, 1)),
            
            // Right face (X = +halfSize)
            Vertex(position: Vector3(+halfSize, -halfSize, -halfSize), normal: Vector3(1, 0, 0), uv: Vector2(1, 0)),
            Vertex(position: Vector3(+halfSize, -halfSize, +halfSize), normal: Vector3(1, 0, 0), uv: Vector2(0, 0)),
            Vertex(position: Vector3(+halfSize, +halfSize, +halfSize), normal: Vector3(1, 0, 0), uv: Vector2(0, 1)),
            Vertex(position: Vector3(+halfSize, +halfSize, -halfSize), normal: Vector3(1, 0, 0), uv: Vector2(1, 1)),
            
            // Bottom face (Y = -halfSize)
            Vertex(position: Vector3(-halfSize, -halfSize, -halfSize), normal: Vector3(0, -1, 0), uv: Vector2(0, 1)),
            Vertex(position: Vector3(+halfSize, -halfSize, -halfSize), normal: Vector3(0, -1, 0), uv: Vector2(1, 1)),
            Vertex(position: Vector3(+halfSize, -halfSize, +halfSize), normal: Vector3(0, -1, 0), uv: Vector2(1, 0)),
            Vertex(position: Vector3(-halfSize, -halfSize, +halfSize), normal: Vector3(0, -1, 0), uv: Vector2(0, 0)),
            
            // Top face (Y = +halfSize)
            Vertex(position: Vector3(-halfSize, +halfSize, -halfSize), normal: Vector3(0, 1, 0), uv: Vector2(0, 0)),
            Vertex(position: Vector3(+halfSize, +halfSize, -halfSize), normal: Vector3(0, 1, 0), uv: Vector2(1, 0)),
            Vertex(position: Vector3(+halfSize, +halfSize, +halfSize), normal: Vector3(0, 1, 0), uv: Vector2(1, 1)),
            Vertex(position: Vector3(-halfSize, +halfSize, +halfSize), normal: Vector3(0, 1, 0), uv: Vector2(0, 1))
        ]
        
        // Индексы для 6 граней (каждая грань - 2 треугольника)
        let indices: [UInt32] = [
            // Front face
            0, 1, 2,  0, 2, 3,
            // Back face
            4, 5, 6,  4, 6, 7,
            // Left face
            8, 9, 10, 8, 10, 11,
            // Right face
            12, 13, 14, 12, 14, 15,
            // Bottom face
            16, 17, 18, 16, 18, 19,
            // Top face
            20, 21, 22, 20, 22, 23
        ]
        
        return Mesh(name: name, vertices: vertices, indices: indices)
    }
}

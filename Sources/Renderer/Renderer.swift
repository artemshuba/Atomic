//
//  Renderer.swift
//  DemoApp
//
//  Created by Artem Shuba on 19/08/2025.
//


import MetalKit
import simd

// MARK: - Errors

enum RendererError: Error {
    case noDevice
    case makeQueueFailed
    case makeLibraryFailed
    case makePipelineFailed(String)
    case makeBufferFailed(String)
    case makeDepthStateFailed
    case assetNotFound(String)
    case vertexDescriptorFailed
    case meshLoadFailed(String)
}

// MARK: - Renderer (tiny, safe)

final class Renderer {
    private let device: MTLDevice
    private let commandQueue: MTLCommandQueue
    private let pipelineState: MTLRenderPipelineState
    private let depthStencilState: MTLDepthStencilState
    private let uniformBuffer: MTLBuffer
    private let texture: MTLTexture!
    
    // Scene and model management
    private let scene: World
    private let modelManager: ModelManager
    
    // Camera properties
    private var cameraPosition: SIMD3<Float> = SIMD3<Float>(0, 0, 2) // Closer to the map
    private var cameraTarget: SIMD3<Float> = SIMD3<Float>(0, 0, 0)   // Look at origin
    private var cameraUp: SIMD3<Float> = SIMD3<Float>(0, 1, 0)
    
    // Camera movement
    private var cameraSpeed: Float = 0.05  // Reduced from 0.1 to 0.05
    private var mouseSensitivity: Float = 0.0005  // Much lower sensitivity
    private var lastMousePosition: CGPoint = .zero
    private var cameraYaw: Float = 0
    private var cameraPitch: Float = 0
    
    // View and projection matrices
    private var viewMatrix: float4x4 = matrix_identity_float4x4
    private var projectionMatrix: float4x4 = matrix_identity_float4x4
    
    // Debug options
    private var wireframeMode: Bool = false  // Disable wireframe to see lighting

    init(device: MTLDevice, backbufferFormat: MTLPixelFormat) throws {
        self.device = device
        guard let q = device.makeCommandQueue() else { throw RendererError.makeQueueFailed }
        self.commandQueue = q

        guard let lib = try? device.makeDefaultLibrary(bundle: .main) else { throw RendererError.makeLibraryFailed }

        let desc = MTLRenderPipelineDescriptor()
        desc.vertexFunction   = lib.makeFunction(name: "vertex_main")
        desc.fragmentFunction = lib.makeFunction(name: "fragment_main")
        desc.colorAttachments[0].pixelFormat = backbufferFormat
        
        // Enable depth testing for 3D rendering
        desc.depthAttachmentPixelFormat = .depth32Float

        do {
            self.pipelineState = try device.makeRenderPipelineState(descriptor: desc)
        } catch {
            throw RendererError.makePipelineFailed("BasicPipeline")
        }
        
        // Create depth stencil state for proper 3D rendering
        let depthDesc = MTLDepthStencilDescriptor()
        depthDesc.depthCompareFunction = .less  // Closer objects win
        depthDesc.isDepthWriteEnabled = true    // Write to depth buffer
        
        guard let depthState = device.makeDepthStencilState(descriptor: depthDesc)
        else { throw RendererError.makeDepthStateFailed }
        self.depthStencilState = depthState

        // Create uniform buffer for transformation matrices
        let uniformLen = MemoryLayout<Uniforms>.stride
        guard let ub = device.makeBuffer(length: uniformLen, options: .storageModeShared)
        else { throw RendererError.makeBufferFailed("UniformBuffer") }
        ub.label = "UniformBuffer"
        self.uniformBuffer = ub
        
        // Initialize scene and model manager
        self.scene = World()
        self.modelManager = ModelManager(device: device)
        
        // Load crate texture from Assets
        guard let tex = Self.loadTexture(named: "crate", device: device) else {
            throw RendererError.makeBufferFailed("Texture")
        }
        tex.label = "CrateTexture"
        self.texture = tex
        
        // Initialize camera angles based on initial direction (looking towards origin)
        let initialDirection = normalize(cameraTarget - cameraPosition)
        self.cameraYaw = atan2(initialDirection.x, initialDirection.z)
        self.cameraPitch = asin(initialDirection.y)
        
        // Initialize view and projection matrices
        self.viewMatrix = float4x4.lookAt(eye: cameraPosition, center: cameraTarget, up: cameraUp)
        self.projectionMatrix = float4x4.perspective(fovY: 65 * .pi / 180, aspect: 16.0/9.0, near: 0.1, far: 100)
    }
    

    
    /// Add a model to the scene
    func addModel(named fileName: String, at position: SIMD3<Float> = SIMD3<Float>(0, 0, 0)) async throws {
        let model = try await modelManager.loadModel(named: fileName)
        let sceneObject = SceneObject(transform: Transform(position: position), model: model)
        
        await MainActor.run {
            scene.addObject(sceneObject)
        }
    }
    
    /// Remove an object from the scene
    func removeObject(withId id: UUID) {
        scene.removeObject(withId: id)
    }
    
    // MARK: - Camera Control
    
    func handleKeyPress(_ key: String) {
        // Calculate forward direction from yaw and pitch (same as in mouse movement)
        let forward = SIMD3<Float>(
            sin(cameraYaw) * cos(cameraPitch),
            sin(cameraPitch),
            cos(cameraYaw) * cos(cameraPitch)
        )
        let right = normalize(cross(forward, cameraUp))
        let up = cameraUp
        
        switch key.lowercased() {
        case "w":
            cameraPosition += forward * cameraSpeed
        case "s":
            cameraPosition -= forward * cameraSpeed
        case "a":
            cameraPosition -= right * cameraSpeed
        case "d":
            cameraPosition += right * cameraSpeed
        case "q":
            cameraPosition += up * cameraSpeed
        case "e":
            cameraPosition -= up * cameraSpeed
        default:
            break
        }
        
        // Update camera target based on new position and current yaw/pitch
        cameraTarget = cameraPosition + forward
        
        // Update view matrix after camera movement
        viewMatrix = float4x4.lookAt(eye: cameraPosition, center: cameraTarget, up: cameraUp)
    }
    
    func handleMouseMovement(deltaX: Float, deltaY: Float) {
        cameraYaw += deltaX * mouseSensitivity
        cameraPitch -= deltaY * mouseSensitivity  // Invert Y for natural mouse look
        
        // Clamp pitch to avoid gimbal lock (more restrictive)
        cameraPitch = max(-Float.pi/3, min(Float.pi/3, cameraPitch))  // Limit to ±60 degrees
        
        // Normalize yaw to keep it in reasonable range
        while cameraYaw > Float.pi {
            cameraYaw -= 2 * Float.pi
        }
        while cameraYaw < -Float.pi {
            cameraYaw += 2 * Float.pi
        }
        
        // Calculate forward direction from yaw and pitch
        let forward = SIMD3<Float>(
            sin(cameraYaw) * cos(cameraPitch),
            sin(cameraPitch),
            cos(cameraYaw) * cos(cameraPitch)
        )
        
        // Update camera target to be 1 unit away in the forward direction
        cameraTarget = cameraPosition + forward
        
        // Update view matrix after mouse movement
        viewMatrix = float4x4.lookAt(eye: cameraPosition, center: cameraTarget, up: cameraUp)
    }
    
    /// Load texture from Assets
    private static func loadTexture(named name: String, device: MTLDevice) -> MTLTexture? {
        // Use MTKTextureLoader to load from Assets catalog
        let textureLoader = MTKTextureLoader(device: device)
        let options: [MTKTextureLoader.Option: Any] = [
            .textureUsage: MTLTextureUsage.shaderRead.rawValue,
            .generateMipmaps: true
        ]
        
        do {
            let texture = try textureLoader.newTexture(name: name, scaleFactor: 1.0, bundle: Bundle.main, options: options)
            return texture
        } catch {
            print("Failed to create texture from \(name): \(error)")
            return nil
        }
    }

    func draw(in view: MTKView) {
        guard let drawable = view.currentDrawable,
              let renderPassDescriptor = view.currentRenderPassDescriptor else { return }
        
        let commandBuffer = commandQueue.makeCommandBuffer()!
        let renderEncoder = commandBuffer.makeRenderCommandEncoder(descriptor: renderPassDescriptor)!
        
        renderEncoder.setRenderPipelineState(pipelineState)
        renderEncoder.setDepthStencilState(depthStencilState)
        renderEncoder.setCullMode(MTLCullMode.back)
        
        // Set texture
        renderEncoder.setFragmentTexture(texture, index: 0)
        
        // Render all objects in the scene
        let objectCount = scene.allObjects.count
        print("Rendering \(objectCount) objects")
        
        for (i, object) in scene.allObjects.enumerated() {
            guard let model = object.model else { 
                print("  Object \(i): no model")
                continue 
            }
            
            print("  Object \(i): model '\(model.name)', indices: \(model.indexCount)")
            
            // Calculate MVP matrix
            let mvp = projectionMatrix * viewMatrix * object.worldMatrix
            let normalMatrix = object.worldNormalMatrix
            
            // Debug: print transformation matrices
            if i == 0 { // Only print for first object to avoid spam
                print("  Camera position: \(cameraPosition)")
                print("  Camera target: \(cameraTarget)")
                print("  Object position: \(object.transform.position)")
                print("  Object scale: \(object.transform.scale)")
                print("  View matrix: \(viewMatrix)")
                print("  Projection matrix: \(projectionMatrix)")
                print("  Object world matrix: \(object.worldMatrix)")
                print("  MVP matrix: \(mvp)")
            }
            
            // Update uniform buffer
            var uniforms = Uniforms(
                mvp: mvp,
                normalMatrix: normalMatrix,
                lightDir: normalize(SIMD3<Float>(1, 1, 1)),  // Light from diagonal direction
                baseColor: SIMD3<Float>(1, 1, 1),
                pad: 0
            )
            uniformBuffer.contents().copyMemory(from: &uniforms, byteCount: MemoryLayout<Uniforms>.size)
            
            // Set buffers
            renderEncoder.setVertexBuffer(model.vertexBuffer, offset: 0, index: 0)
            renderEncoder.setVertexBuffer(uniformBuffer, offset: 0, index: 1)
            renderEncoder.setFragmentBuffer(uniformBuffer, offset: 0, index: 1)
            
            // Draw
            if wireframeMode {
                // Wireframe mode - draw lines instead of triangles
                renderEncoder.drawIndexedPrimitives(
                    type: MTLPrimitiveType.line,
                    indexCount: model.indexCount,
                    indexType: MTLIndexType.uint32,
                    indexBuffer: model.indexBuffer,
                    indexBufferOffset: 0
                )
            } else {
                // Normal triangle mode
                renderEncoder.drawIndexedPrimitives(
                    type: MTLPrimitiveType.triangle,
                    indexCount: model.indexCount,
                    indexType: MTLIndexType.uint32,
                    indexBuffer: model.indexBuffer,
                    indexBufferOffset: 0
                )
            }
        }
        
        renderEncoder.endEncoding()
        commandBuffer.present(drawable)
        commandBuffer.commit()
    }
    

}

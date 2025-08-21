import Foundation
import Metal
import MetalKit

/// Metal-specific implementation of GraphicsDevice
class MetalGraphicsDevice: GraphicsDevice {
    private let device: MTLDevice
    private let commandQueue: MTLCommandQueue
    private var currentCommandBuffer: MTLCommandBuffer?
    private var currentRenderPassDescriptor: MTLRenderPassDescriptor?
    
    // Expose the Metal device for Metal-specific operations
    var metalDevice: MTLDevice? { return device }
    
    init(device: MTLDevice) throws {
        self.device = device
        guard let commandQueue = device.makeCommandQueue() else {
            throw MetalGraphicsDeviceError.failedToCreateCommandQueue
        }
        self.commandQueue = commandQueue
    }
    
    // MARK: - GraphicsDevice Implementation
    
    func createTexture(from data: Data, width: Int, height: Int) -> Texture {
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .rgba8Unorm,
            width: width,
            height: height,
            mipmapped: false
        )
        
        guard let texture = device.makeTexture(descriptor: descriptor) else {
            return MetalTexture.invalid
        }
        
        let region = MTLRegionMake2D(0, 0, width, height)
        data.withUnsafeBytes { bytes in
            texture.replace(region: region, mipmapLevel: 0, withBytes: bytes.baseAddress!, bytesPerRow: width * 4)
        }
        
        return MetalTexture(texture: texture)
    }
    
    func createShader(from source: String, type: ShaderType) -> Shader {
        let metalType: MTLFunctionType
        switch type {
        case .vertex:
            metalType = .vertex
        case .fragment:
            metalType = .fragment
        case .compute:
            metalType = .kernel
        }
        
        do {
            guard let library = try device.makeDefaultLibrary() else {
                return MetalShader.invalid
            }
            guard let function = library.makeFunction(name: source) else {
                return MetalShader.invalid
            }
            return MetalShader(function: function, type: type)
        } catch {
            return MetalShader.invalid
        }
    }
    
    func createVertexBuffer<T>(from data: [T]) -> Buffer {
        let size = data.count * MemoryLayout<T>.stride
        guard let buffer = device.makeBuffer(bytes: data, length: size, options: []) else {
            return MetalBuffer.invalid
        }
        return MetalBuffer(buffer: buffer)
    }
    
    func createIndexBuffer(from indices: [UInt32]) -> Buffer {
        let size = indices.count * MemoryLayout<UInt32>.stride
        guard let buffer = device.makeBuffer(bytes: indices, length: size, options: []) else {
            return MetalBuffer.invalid
        }
        return MetalBuffer(buffer: buffer)
    }
    
    func beginFrame() {
        currentCommandBuffer = commandQueue.makeCommandBuffer()
        currentRenderPassDescriptor = MTLRenderPassDescriptor()
    }
    
    func endFrame() {
        currentCommandBuffer?.commit()
        currentCommandBuffer = nil
        currentRenderPassDescriptor = nil
    }
    
    func clear(color: Vector4) {
        // Metal handles clearing through render pass descriptor
        // This will be implemented when we add render target support
    }
    
    func submit(_ commands: [RenderCommand]) {
        // Execute all render commands
        for command in commands {
            command.execute(device: self)
        }
    }
}

// MARK: - Metal-Specific Implementations

/// Metal texture implementation
class MetalTexture: Texture {
    let texture: MTLTexture?
    
    var width: Int { return texture?.width ?? 0 }
    var height: Int { return texture?.height ?? 0 }
    var isLoaded: Bool { return texture != nil }
    var metalTexture: MTLTexture? { return texture }
    
    init(texture: MTLTexture?) {
        self.texture = texture
    }
    
    static let invalid = MetalTexture(texture: nil)
}

/// Metal shader implementation
class MetalShader: Shader {
    let function: MTLFunction?
    let type: ShaderType
    
    var isCompiled: Bool { return function != nil }
    
    init(function: MTLFunction?, type: ShaderType) {
        self.function = function
        self.type = type
    }
    
    func bind() {
        // Metal handles shader binding through render pipeline state
        // This will be implemented when we add pipeline state support
    }
    
    func setUniform(_ name: String, value: Any) {
        // Metal handles uniforms through argument buffers or direct binding
        // This will be implemented when we add uniform support
    }
    
    static let invalid = MetalShader(function: nil, type: .vertex)
}

/// Metal buffer implementation
class MetalBuffer: Buffer {
    let buffer: MTLBuffer?
    
    var size: Int { return buffer?.length ?? 0 }
    var isCreated: Bool { return buffer != nil }
    
    init(buffer: MTLBuffer?) {
        self.buffer = buffer
    }
    
    func bind() {
        // Metal handles buffer binding through render command encoder
        // This will be implemented when we add render command encoding
    }
    
    func update<T>(with data: [T]) {
        guard let buffer = buffer else { return }
        let size = data.count * MemoryLayout<T>.stride
        buffer.contents().copyMemory(from: data, byteCount: size)
    }
    
    static let invalid = MetalBuffer(buffer: nil)
}

// MARK: - Errors

enum MetalGraphicsDeviceError: Error {
    case failedToCreateCommandQueue
}

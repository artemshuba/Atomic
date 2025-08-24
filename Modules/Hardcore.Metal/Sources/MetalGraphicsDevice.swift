import Foundation
@preconcurrency import Metal
import MetalKit
import simd
import HardcoreCore
import HardcoreRender

/// Metal-specific implementation of GraphicsDevice
public class MetalGraphicsDevice: GraphicsDevice {
    private let device: MTLDevice
    private let commandQueue: MTLCommandQueue
    private var currentCommandBuffer: MTLCommandBuffer?
    private var currentRenderPassDescriptor: MTLRenderPassDescriptor?
    
    // Expose the Metal device for Metal-specific operations
    public var metalDevice: MTLDevice? { device }
    
    init(device: MTLDevice) throws {
        self.device = device
        guard let commandQueue = device.makeCommandQueue() else {
            throw MetalGraphicsDeviceError.failedToCreateCommandQueue
        }
        self.commandQueue = commandQueue
    }
    
    // MARK: - GraphicsDevice Implementation
    
    public func createTexture(from data: Data, width: Int, height: Int) -> Texture {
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
    
    public func createShader(from source: String, type: ShaderType) -> Shader {
        guard let library = device.makeDefaultLibrary() else {
            return MetalShader.invalid
        }
        guard let function = library.makeFunction(name: source) else {
            return MetalShader.invalid
        }
        return MetalShader(function: function, type: type)
    }
    
    // MARK: - Private Buffer Creation Methods
    
    private func createVertexBuffer<T>(from data: [T]) -> MTLBuffer? {
        data.withUnsafeBytes { bufferPtr in
            guard let base = bufferPtr.baseAddress else { return nil }
            return device.makeBuffer(bytes: base, length: bufferPtr.count, options: [])
        }
    }
    
    private func createIndexBuffer(from indices: [UInt32]) -> MTLBuffer? {
        let size = indices.count * MemoryLayout<UInt32>.stride
        return device.makeBuffer(bytes: indices, length: size, options: [])
    }
    
    func createMeshBuffers(from mesh: Mesh) -> (vertexBuffer: MTLBuffer, indexBuffer: MTLBuffer)? {
        // Convert Core types to SIMD for Metal
        let metalVertices = mesh.vertices.map { vertex in
            MetalVertex(
                pos: SIMD3<Float>(vertex.position.x, vertex.position.y, vertex.position.z),
                color: SIMD4<Float>(vertex.color.x, vertex.color.y, vertex.color.z, vertex.color.w),
                normal: SIMD3<Float>(vertex.normal.x, vertex.normal.y, vertex.normal.z),
                uv: SIMD2<Float>(vertex.uv.x, vertex.uv.y)
            )
        }
        
        guard let vertexBuffer = createVertexBuffer(from: metalVertices),
              let indexBuffer = createIndexBuffer(from: mesh.indices) else {
            return nil
        }
        
        return (vertexBuffer: vertexBuffer, indexBuffer: indexBuffer)
    }
    
    public func beginFrame() {
        currentCommandBuffer = commandQueue.makeCommandBuffer()
        currentRenderPassDescriptor = MTLRenderPassDescriptor()
    }
    
    public func endFrame() {
        currentCommandBuffer?.commit()
        currentCommandBuffer = nil
        currentRenderPassDescriptor = nil
    }
    
    public func clear(color: Vector4) {
        // Metal handles clearing through render pass descriptor
        // This will be implemented when we add render target support
    }
    
    public func submit(_ commands: [RenderCommand]) {
        // Execute all render commands
        for command in commands {
            command.execute(device: self)
        }
    }
    
    // MARK: - Type Conversion
    
    /// Convert Vector3 to SIMD3<Float> for Metal
    func convert(_ vector: Vector3) -> SIMD3<Float> {
        SIMD3<Float>(vector.x, vector.y, vector.z)
    }
    
    /// Convert Vector4 to SIMD4<Float> for Metal
    func convert(_ vector: Vector4) -> SIMD4<Float> {
        SIMD4<Float>(vector.x, vector.y, vector.z, vector.w)
    }
    
    /// Convert Matrix4 to simd_float4x4 for Metal
    func convert(_ matrix: Matrix4) -> simd_float4x4 {
        simd_float4x4(
            SIMD4<Float>(matrix.elements[0], matrix.elements[1], matrix.elements[2], matrix.elements[3]),    // column 0
            SIMD4<Float>(matrix.elements[4], matrix.elements[5], matrix.elements[6], matrix.elements[7]),    // column 1
            SIMD4<Float>(matrix.elements[8], matrix.elements[9], matrix.elements[10], matrix.elements[11]),  // column 2
            SIMD4<Float>(matrix.elements[12], matrix.elements[13], matrix.elements[14], matrix.elements[15]) // column 3
        )
    }
    
    /// Convert Quaternion to simd_quatf for Metal
    func convert(_ quaternion: Quaternion) -> simd_quatf {
        simd_quatf(ix: quaternion.x, iy: quaternion.y, iz: quaternion.z, r: quaternion.w)
    }
    
    /// Convert Matrix3 to simd_float3x3 for Metal
    func convert(_ matrix: Matrix3) -> simd_float3x3 {
        simd_float3x3(
            SIMD3<Float>(matrix.elements[0], matrix.elements[1], matrix.elements[2]),
            SIMD3<Float>(matrix.elements[3], matrix.elements[4], matrix.elements[5]),
            SIMD3<Float>(matrix.elements[6], matrix.elements[7], matrix.elements[8])
        )
    }
    
    /// Convert Vector3 to SIMD3<Float> for Vertex creation
    func convertToVertex(_ vector: Vector3) -> SIMD3<Float> {
        SIMD3<Float>(vector.x, vector.y, vector.z)
    }
}

// MARK: - Metal-Specific Implementations

/// Metal texture implementation
final class MetalTexture: Texture {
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
final class MetalShader: Shader, Sendable {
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



// MARK: - Errors

enum MetalGraphicsDeviceError: Error {
    case failedToCreateCommandQueue
}

// MARK: - Metal Vertex Structure

/// Metal-specific vertex structure for GPU buffers
/// This is the SIMD version that gets sent to Metal
struct MetalVertex {
    var pos: SIMD3<Float>      // 3D position
    var color: SIMD4<Float>    // Color (RGBA)
    var normal: SIMD3<Float>   // Surface normal
    var uv: SIMD2<Float>       // Texture coordinates (UV)
}


//
//  Material.swift
//  Hardcore.Engine
//
//  Created by Artem Shuba on 25/11/2025.
//

import Foundation
import MetalKit

public protocol Material {
    var pipelineState: MTLRenderPipelineState? { get set }
    func bind(encoder: MTLRenderCommandEncoder)
}

public class BasicMaterial: Material {
    public var pipelineState: MTLRenderPipelineState?
    public var color: Vector3
    public var isEmissive: Bool
    public var lightingEnabled: Bool
    public var usesVertexColor: Bool
    
    public init(
        color: Vector3 = Vector3(1, 1, 1),
        isEmissive: Bool = false,
        lightingEnabled: Bool = true,
        usesVertexColor: Bool = false
    ) {
        self.color = color
        self.isEmissive = isEmissive
        self.lightingEnabled = lightingEnabled
        self.usesVertexColor = usesVertexColor
    }
    
    public func bind(encoder: MTLRenderCommandEncoder) {
        var uniforms = MaterialUniforms(
            color: SIMD4<Float>(color.x, color.y, color.z, 1.0),
            flags: SIMD4<Float>(
                0.0, // hasDiffuse
                0.0, // hasSpecular
                0.0, // hasNormal
                lightingEnabled ? 1.0 : 0.0
            ),
            extra: SIMD4<Float>(
                isEmissive ? 1.0 : 0.0,
                0.0, // isSky
                0.0,
                usesVertexColor ? 1.0 : 0.0
            )
        )
        encoder.setFragmentBytes(&uniforms, length: MemoryLayout<MaterialUniforms>.stride, index: 0)
    }
}

struct MaterialUniforms {
    var color: SIMD4<Float>
    var flags: SIMD4<Float> // x=hasDiffuse, y=hasSpecular, z=hasNormal, w=lightingEnabled
    var extra: SIMD4<Float> // x=isEmissive, y=isSky, z=isAtmosphereEnabled, w=usesVertexColor
}

public class TextureMaterial: Material {
    public var pipelineState: MTLRenderPipelineState?
    public var diffuseTexture: MTLTexture?
    public var specularTexture: MTLTexture?
    public var normalTexture: MTLTexture?
    public var isAtmosphereEnabled: Bool
    public var lightingEnabled: Bool
    
    public init(
        diffuse: MTLTexture?,
        specular: MTLTexture? = nil,
        normal: MTLTexture? = nil,
        isAtmosphereEnabled: Bool = false,
        lightingEnabled: Bool = true
    ) {
        self.diffuseTexture = diffuse
        self.specularTexture = specular
        self.normalTexture = normal
        self.isAtmosphereEnabled = isAtmosphereEnabled
        self.lightingEnabled = lightingEnabled
    }
    
    public func bind(encoder: MTLRenderCommandEncoder) {
        if let texture = diffuseTexture {
            encoder.setFragmentTexture(texture, index: 0)
        }
        if let texture = specularTexture {
            encoder.setFragmentTexture(texture, index: 1)
        }
        if let texture = normalTexture {
            encoder.setFragmentTexture(texture, index: 2)
        }
        
        var uniforms = MaterialUniforms(
            color: SIMD4<Float>(1, 1, 1, 1),
            flags: SIMD4<Float>(
                diffuseTexture != nil ? 1.0 : 0.0,
                specularTexture != nil ? 1.0 : 0.0,
                normalTexture != nil ? 1.0 : 0.0,
                lightingEnabled ? 1.0 : 0.0
            ),
            extra: SIMD4<Float>(
                0.0, // isEmissive
                0.0, // isSky
                isAtmosphereEnabled ? 1.0 : 0.0,
                0.0
            )
        )
        encoder.setFragmentBytes(&uniforms, length: MemoryLayout<MaterialUniforms>.stride, index: 0)
    }
}

public class ProceduralSkyMaterial: Material {
    public var pipelineState: MTLRenderPipelineState?
    
    public init() {}
    
    public func bind(encoder: MTLRenderCommandEncoder) {
        var uniforms = MaterialUniforms(
            color: SIMD4<Float>(1, 1, 1, 1),
            flags: SIMD4<Float>(
                0.0, // hasDiffuse
                0.0, // hasSpecular
                0.0, // hasNormal
                0.0  // lightingEnabled
            ),
            extra: SIMD4<Float>(
                1.0, // isEmissive
                1.0, // isSky
                0.0,
                0.0
            )
        )
        encoder.setFragmentBytes(&uniforms, length: MemoryLayout<MaterialUniforms>.stride, index: 0)
    }
}

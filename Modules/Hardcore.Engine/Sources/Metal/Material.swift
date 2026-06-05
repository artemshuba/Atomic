//
//  Material.swift
//  Hardcore.Engine
//
//  Created by Artem Shuba on 25/11/2025.
//

import Foundation
import MetalKit

public protocol Material {
    func bind(encoder: MTLRenderCommandEncoder)
}

public class BasicMaterial: Material {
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
        var uniforms = MaterialUniforms.surface(
            color: color,
            lightingEnabled: lightingEnabled,
            isEmissive: isEmissive,
            usesVertexColor: usesVertexColor
        )
        encoder.setFragmentBytes(&uniforms, length: MemoryLayout<MaterialUniforms>.stride, index: 0)
    }
}

struct MaterialUniforms {
    var color: SIMD4<Float>
    var flags: SIMD4<Float> // x=hasDiffuse, y=hasSpecular, z=hasNormal, w=lightingEnabled
    var extra: SIMD4<Float> // x=isEmissive, y=usesVertexColor, z/w=reserved

    static func surface(
        color: Vector3 = Vector3(1, 1, 1),
        hasDiffuseTexture: Bool = false,
        hasSpecularTexture: Bool = false,
        hasNormalTexture: Bool = false,
        lightingEnabled: Bool = true,
        isEmissive: Bool = false,
        usesVertexColor: Bool = false
    ) -> MaterialUniforms {
        MaterialUniforms(
            color: SIMD4<Float>(color.x, color.y, color.z, 1.0),
            flags: SIMD4<Float>(
                hasDiffuseTexture ? 1.0 : 0.0,
                hasSpecularTexture ? 1.0 : 0.0,
                hasNormalTexture ? 1.0 : 0.0,
                lightingEnabled ? 1.0 : 0.0
            ),
            extra: SIMD4<Float>(
                isEmissive ? 1.0 : 0.0,
                usesVertexColor ? 1.0 : 0.0,
                0.0,
                0.0
            )
        )
    }
}

public class TextureMaterial: Material {
    public var diffuseTexture: MTLTexture?
    public var specularTexture: MTLTexture?
    public var normalTexture: MTLTexture?
    public var lightingEnabled: Bool
    
    public init(
        diffuse: MTLTexture?,
        specular: MTLTexture? = nil,
        normal: MTLTexture? = nil,
        lightingEnabled: Bool = true
    ) {
        self.diffuseTexture = diffuse
        self.specularTexture = specular
        self.normalTexture = normal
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
        
        var uniforms = MaterialUniforms.surface(
            hasDiffuseTexture: diffuseTexture != nil,
            hasSpecularTexture: specularTexture != nil,
            hasNormalTexture: normalTexture != nil,
            lightingEnabled: lightingEnabled
        )
        encoder.setFragmentBytes(&uniforms, length: MemoryLayout<MaterialUniforms>.stride, index: 0)
    }
}

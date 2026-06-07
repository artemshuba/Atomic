//
//  Material.swift
//  AtomicFoundation
//
//  Created by Artem Shuba on 25/11/2025.
//

import Foundation

public enum MaterialCullMode: String, Sendable, Equatable {
    case none
    case front
    case back
}

public protocol Material {
    var cullMode: MaterialCullMode { get }
}

public extension Material {
    var cullMode: MaterialCullMode { .back }
}

public class BasicMaterial: Material {
    public var color: Vector3
    public var isEmissive: Bool
    public var lightingEnabled: Bool
    public var usesVertexColor: Bool
    public var specularStrength: Float
    public var shininess: Float
    public var cullMode: MaterialCullMode
    
    public init(
        color: Vector3 = Vector3(1, 1, 1),
        isEmissive: Bool = false,
        lightingEnabled: Bool = true,
        usesVertexColor: Bool = false,
        specularStrength: Float = 0,
        shininess: Float = 32,
        cullMode: MaterialCullMode = .back
    ) {
        self.color = color
        self.isEmissive = isEmissive
        self.lightingEnabled = lightingEnabled
        self.usesVertexColor = usesVertexColor
        self.specularStrength = max(0, specularStrength)
        self.shininess = max(1, shininess)
        self.cullMode = cullMode
    }
}

public struct TextureReference: Hashable, Sendable {
    public var url: URL

    public init(url: URL) {
        self.url = url
    }

    public static func file(_ url: URL) -> TextureReference {
        TextureReference(url: url)
    }
}

struct MaterialUniforms {
    var color: SIMD4<Float>
    var flags: SIMD4<Float> // x=hasDiffuse, y=hasSpecular, z=hasNormal, w=lightingEnabled
    var extra: SIMD4<Float> // x=isEmissive, y=usesVertexColor, z=specularStrength, w=shininess

    static func surface(
        color: Vector3 = Vector3(1, 1, 1),
        hasDiffuseTexture: Bool = false,
        hasSpecularTexture: Bool = false,
        hasNormalTexture: Bool = false,
        lightingEnabled: Bool = true,
        isEmissive: Bool = false,
        usesVertexColor: Bool = false,
        specularStrength: Float = 0,
        shininess: Float = 32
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
                max(0, specularStrength),
                max(1, shininess)
            )
        )
    }
}

public class TextureMaterial: Material {
    public var color: Vector3
    public var diffuseTexture: TextureReference?
    public var specularTexture: TextureReference?
    public var normalTexture: TextureReference?
    public var lightingEnabled: Bool
    public var specularStrength: Float
    public var shininess: Float
    public var cullMode: MaterialCullMode
    
    public init(
        color: Vector3 = Vector3(1, 1, 1),
        diffuse: TextureReference? = nil,
        specular: TextureReference? = nil,
        normal: TextureReference? = nil,
        lightingEnabled: Bool = true,
        specularStrength: Float = 0,
        shininess: Float = 32,
        cullMode: MaterialCullMode = .back
    ) {
        self.color = color
        self.diffuseTexture = diffuse
        self.specularTexture = specular
        self.normalTexture = normal
        self.lightingEnabled = lightingEnabled
        self.specularStrength = max(0, specularStrength)
        self.shininess = max(1, shininess)
        self.cullMode = cullMode
    }
}

//
//  Material.swift
//  AtomicFoundation
//
//  Created by Artem Shuba on 25/11/2025.
//

import Foundation

public enum ColorEncoding: String, Sendable, Equatable {
    case linear
    case sRGB

    public func decodeToLinear(_ value: Float) -> Float {
        let clamped = max(0, min(1, value))
        switch self {
        case .linear:
            return clamped
        case .sRGB:
            if clamped <= 0.04045 {
                return clamped / 12.92
            }
            return pow((clamped + 0.055) / 1.055, 2.4)
        }
    }

    public func decodeToLinear(_ color: Vector3) -> Vector3 {
        Vector3(
            decodeToLinear(color.x),
            decodeToLinear(color.y),
            decodeToLinear(color.z)
        )
    }
}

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
    public var colorEncoding: ColorEncoding
    public var isEmissive: Bool
    public var lightingEnabled: Bool
    public var usesVertexColor: Bool
    public var specularStrength: Float
    public var shininess: Float
    public var cullMode: MaterialCullMode
    
    public init(
        color: Vector3 = Vector3(1, 1, 1),
        colorEncoding: ColorEncoding = .sRGB,
        isEmissive: Bool = false,
        lightingEnabled: Bool = true,
        usesVertexColor: Bool = false,
        specularStrength: Float = 0,
        shininess: Float = 32,
        cullMode: MaterialCullMode = .back
    ) {
        self.color = color
        self.colorEncoding = colorEncoding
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
    public var colorEncoding: ColorEncoding

    public init(url: URL, colorEncoding: ColorEncoding = .sRGB) {
        self.url = url
        self.colorEncoding = colorEncoding
    }

    public static func file(_ url: URL, colorEncoding: ColorEncoding = .sRGB) -> TextureReference {
        TextureReference(url: url, colorEncoding: colorEncoding)
    }
}

struct MaterialUniforms {
    var color: SIMD4<Float>
    var flags: SIMD4<Float> // x=hasDiffuse, y=hasSpecular, z=hasNormal, w=lightingEnabled
    var extra: SIMD4<Float> // x=isEmissive, y=usesVertexColor, z=specularStrength, w=shininess

    static func surface(
        color: Vector3 = Vector3(1, 1, 1),
        colorEncoding: ColorEncoding = .sRGB,
        hasDiffuseTexture: Bool = false,
        hasSpecularTexture: Bool = false,
        hasNormalTexture: Bool = false,
        lightingEnabled: Bool = true,
        isEmissive: Bool = false,
        usesVertexColor: Bool = false,
        specularStrength: Float = 0,
        shininess: Float = 32
    ) -> MaterialUniforms {
        let linearColor = colorEncoding.decodeToLinear(color)
        return MaterialUniforms(
            color: SIMD4<Float>(linearColor.x, linearColor.y, linearColor.z, 1.0),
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
    public var colorEncoding: ColorEncoding
    public var diffuseTexture: TextureReference?
    public var specularTexture: TextureReference?
    public var normalTexture: TextureReference?
    public var lightingEnabled: Bool
    public var specularStrength: Float
    public var shininess: Float
    public var cullMode: MaterialCullMode
    
    public init(
        color: Vector3 = Vector3(1, 1, 1),
        colorEncoding: ColorEncoding = .sRGB,
        diffuse: TextureReference? = nil,
        specular: TextureReference? = nil,
        normal: TextureReference? = nil,
        lightingEnabled: Bool = true,
        specularStrength: Float = 0,
        shininess: Float = 32,
        cullMode: MaterialCullMode = .back
    ) {
        self.color = color
        self.colorEncoding = colorEncoding
        self.diffuseTexture = diffuse
        self.specularTexture = specular
        self.normalTexture = normal
        self.lightingEnabled = lightingEnabled
        self.specularStrength = max(0, specularStrength)
        self.shininess = max(1, shininess)
        self.cullMode = cullMode
    }
}

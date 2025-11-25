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
    
    public init(color: Vector3 = Vector3(1, 1, 1)) {
        self.color = color
    }
    
    public func bind(encoder: MTLRenderCommandEncoder) {
        // Basic material might just set a uniform color if the shader supports it
        // For now, our vertex colors handle the color, so this might be unused or additive
    }
}

public class TextureMaterial: Material {
    public var pipelineState: MTLRenderPipelineState?
    public var texture: MTLTexture?
    
    public init(texture: MTLTexture?) {
        self.texture = texture
    }
    
    public func bind(encoder: MTLRenderCommandEncoder) {
        if let texture = texture {
            encoder.setFragmentTexture(texture, index: 0)
        }
    }
}

//
//  Renderer.swift
//  Hardcore.Engine
//
//  Created by Artem Shuba on 31/08/2025.
//

import Metal
import MetalKit
 
public protocol Renderer: AnyObject {
    var device: MTLDevice { get }
    var isWireframeModeEnabled: Bool { get set }
    
    func attachTo(view: MTKView) throws
    func updateDrawableSize(to size: CGSize)
    func render(scene: Scene)
}

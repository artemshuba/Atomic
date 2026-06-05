//
//  Renderer.swift
//  Hardcore.Engine
//
//  Created by Artem Shuba on 31/08/2025.
//

import Metal
import MetalKit

public struct RenderConfiguration {
    public var clearColor: MTLClearColor

    public init(clearColor: MTLClearColor = MTLClearColor(red: 0.07, green: 0.07, blue: 0.09, alpha: 1)) {
        self.clearColor = clearColor
    }
}
 
@MainActor
public protocol Renderer: AnyObject {
    var device: MTLDevice { get }
    var isWireframeModeEnabled: Bool { get set }
    
    func attachTo(view: MTKView) throws
    func updateDrawableSize(to size: CGSize)
    func clearResourceCache()
    func render(scene: Scene)
}

public extension Renderer {
    func clearResourceCache() {}
}

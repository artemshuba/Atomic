//
//  Renderer.swift
//  Hardcore.Engine
//
//  Created by Artem Shuba on 31/08/2025.
//

import Foundation

public protocol Renderer {
    var isWireframeModeEnabled: Bool { get set }
    
    func render(scene: Scene)
}

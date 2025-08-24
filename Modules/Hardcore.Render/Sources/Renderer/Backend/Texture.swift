//
//  Texture.swift
//  Hardcore.Render
//
//  Created by Artem Shuba on 22/08/2025.
//


/// Abstract texture interface
protocol Texture {
    var width: Int { get }
    var height: Int { get }
    var isLoaded: Bool { get }
    
    /// Get the underlying Metal texture (for Metal-specific code)
    var metalTexture: MTLTexture? { get }
}
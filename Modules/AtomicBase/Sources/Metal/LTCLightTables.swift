//
//  LTCLightTables.swift
//  AtomicBase
//
// Baked Linearly Transformed Cosines (LTC) fit tables for analytic area lights.
//

import Foundation
import Metal

/// Loads the baked Heitz LTC (Linearly Transformed Cosines) fit tables and uploads them to two
/// GPU textures the forward pass binds for analytic rect area-light shading.
///
/// The tables are the offline BRDF fit from Eric Heitz et al., *Real-Time Polygonal-Light Shading
/// with Linearly Transformed Cosines* (SIGGRAPH 2016), committed as small binary assets
/// (`Metal/Resources/ltc_matrix.f32`, `Metal/Resources/ltc_magnitude.f32`). Each is a 64×64 RGBA
/// float32 image parameterised by `x = perceptual roughness in [0, 1]`, `y = view angle
/// sqrt(1 - NdotV)` (the Heitz fit's native indexing; sample with a half-texel offset):
///
/// - **matrix LUT** (`matrixTexture`): the per-cell inverse transform `Minv` packed as
///   `(m00, m20, m11, m02)`. The shader reconstructs the sparse 3×3
///   `[[m00, 0, m02], [0, m11, 0], [m20, 0, 1]]` and transforms the clamped-cosine domain into the
///   GGX specular lobe.
/// - **magnitude LUT** (`magnitudeTexture`): `.r` = the fitted BRDF norm/magnitude term; other
///   channels reserved for a later Fresnel-split term (the shader applies its own Schlick Fresnel
///   today, so the reserved channels do not change output).
///
/// - Important: Generated deterministically from committed assets — no runtime fitting. Loaded once
///   per device and reused for the renderer's lifetime; do not rebuild per frame.
struct LTCLightTables {
    private static let logger = AtomicLog.logger("LTCLightTables")

    /// LTC size along each axis (roughness × sqrt(1 - NdotV)). Matches the baked asset dimensions.
    static let size = 64

    /// Inverse-transform matrix LUT (`Minv` components), `rgba32Float`, 64×64. Bound at fragment
    /// texture slot 24 in the forward pass.
    let matrixTexture: MTLTexture
    /// Magnitude/Fresnel LUT, `rgba32Float`, 64×64. Bound at fragment texture slot 25.
    let magnitudeTexture: MTLTexture

    /// Loads and uploads both tables. Returns `nil` if either asset is missing or a texture cannot
    /// be created, in which case the renderer falls back to no area-light contribution (byte-identical
    /// to a scene without `.area` lights).
    init?(device: MTLDevice) {
        guard let matrix = LTCLightTables.makeTexture(device: device, resource: "ltc_matrix"),
              let magnitude = LTCLightTables.makeTexture(device: device, resource: "ltc_magnitude") else {
            return nil
        }
        self.matrixTexture = matrix
        self.magnitudeTexture = magnitude
    }

    private static func makeTexture(device: MTLDevice, resource: String) -> MTLTexture? {
        guard let url = Bundle.module.url(forResource: resource, withExtension: "f32"),
              let data = try? Data(contentsOf: url) else {
            LTCLightTables.logger.error("LTC: missing baked table resource \(resource).f32")
            return nil
        }
        let bytesPerRow = size * MemoryLayout<Float>.size * 4
        let expected = bytesPerRow * size
        guard data.count == expected else {
            LTCLightTables.logger.error("LTC: table \(resource).f32 is \(data.count) bytes, expected \(expected)")
            return nil
        }
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .rgba32Float, width: size, height: size, mipmapped: false)
        descriptor.usage = .shaderRead
        descriptor.storageMode = .shared
        guard let texture = device.makeTexture(descriptor: descriptor) else {
            LTCLightTables.logger.error("LTC: could not create texture for \(resource)")
            return nil
        }
        data.withUnsafeBytes { raw in
            texture.replace(
                region: MTLRegionMake2D(0, 0, size, size),
                mipmapLevel: 0,
                withBytes: raw.baseAddress!,
                bytesPerRow: bytesPerRow)
        }
        return texture
    }
}

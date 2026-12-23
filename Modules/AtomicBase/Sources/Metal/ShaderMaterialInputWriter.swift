import Foundation
import Metal

/// Fills the ``ShaderMaterialInputs`` struct of a fragment function: a handle for every texture member and the
/// numbers of every value member.
///
/// A handle must always name a texture of the declared type, since sampling a zero or mismatched one is undefined
/// and Metal validation does not report it. A member without a usable texture gets an opaque white placeholder.
final class ShaderMaterialInputWriter: @unchecked Sendable {
    /// Why a member or a name was not used as the host may expect.
    enum Problem: Hashable {
        /// The shader declares a texture the material never set.
        case textureNotSet
        /// The texture's type or pixel format is not what the shader declares.
        case textureMismatch
        /// The material sets a texture the shader does not declare.
        case textureNotDeclared
        /// The material sets a value the shader does not declare.
        case valueNotDeclared
    }

    /// One problem of one shader, logged once.
    struct Report: Hashable {
        let shaderID: String
        let name: String
        let problem: Problem
    }

    private static let logger = AtomicLog.logger("ShaderMaterialInputs")

    private let placeholders: [MTLTextureType: MTLTexture]
    private let lock = NSLock()
    private var reports: Set<Report> = []

    /// The problems reported so far.
    var reported: Set<Report> { lock.withLock { reports } }

    init(device: MTLDevice) {
        var placeholders: [MTLTextureType: MTLTexture] = [:]
        for type in [MTLTextureType.type2D, .type2DArray] {
            placeholders[type] = Self.makePlaceholder(type: type, device: device)
        }
        self.placeholders = placeholders
    }

    /// The block of `inputs` for a function with `layout`.
    ///
    /// - Parameter resolve: the loaded texture of a reference, or nil while it loads or after it failed.
    func block(
        for inputs: ShaderMaterialInputs,
        layout: ShaderMaterialInputLayout,
        shaderID: String,
        resolve: (TextureReference) -> MTLTexture?
    ) -> ShaderMaterialInputBlock {
        reportUndeclaredNames(in: inputs, layout: layout, shaderID: shaderID)

        var bytes = [UInt8](repeating: 0, count: layout.byteCount)
        var textures: [any MTLResource] = []
        bytes.withUnsafeMutableBytes { block in
            for member in layout.members {
                switch member.kind {
                case let .value(componentCount):
                    guard let value = inputs.values[member.name] else { continue }
                    for component in 0..<componentCount {
                        let offset = member.offset + component * MemoryLayout<Float>.stride
                        block.storeBytes(of: value[component], toByteOffset: offset, as: Float.self)
                    }

                case let .texture(type):
                    let texture = texture(for: member.name, type: type, inputs: inputs, shaderID: shaderID,
                                          resolve: resolve)
                    guard let texture else { continue }
                    block.storeBytes(of: texture.gpuResourceID, toByteOffset: member.offset, as: MTLResourceID.self)
                    textures.append(texture)
                }
            }
        }
        return ShaderMaterialInputBlock(layout: layout, bytes: bytes, textures: textures)
    }

    /// The texture of member `name`, or the placeholder. A texture that is loading or failed to load is not
    /// reported here: the first is no problem, and the resource cache has logged the second.
    private func texture(
        for name: String,
        type: MTLTextureType,
        inputs: ShaderMaterialInputs,
        shaderID: String,
        resolve: (TextureReference) -> MTLTexture?
    ) -> MTLTexture? {
        guard let reference = inputs.textures[name] else {
            report(.textureNotSet, name: name, shaderID: shaderID)
            return placeholders[type]
        }
        guard let texture = resolve(reference) else { return placeholders[type] }

        guard texture.textureType == type, !texture.pixelFormat.isInteger else {
            report(.textureMismatch, name: name, shaderID: shaderID)
            return placeholders[type]
        }
        return texture
    }

    private func reportUndeclaredNames(
        in inputs: ShaderMaterialInputs,
        layout: ShaderMaterialInputLayout,
        shaderID: String
    ) {
        for name in inputs.textures.keys where !layout.declaresTexture(name) {
            report(.textureNotDeclared, name: name, shaderID: shaderID)
        }
        for name in inputs.values.keys where !layout.declaresValue(name) {
            report(.valueNotDeclared, name: name, shaderID: shaderID)
        }
    }

    private func report(_ problem: Problem, name: String, shaderID: String) {
        let report = Report(shaderID: shaderID, name: name, problem: problem)
        guard lock.withLock({ reports.insert(report).inserted }) else { return }

        let explanation = switch problem {
        case .textureNotSet: "is declared by the shader but the material sets no texture for it"
        case .textureMismatch: "has a texture of another type or an integer format; the shader declares a float one"
        case .textureNotDeclared: "is set by the material but the shader declares no such texture"
        case .valueNotDeclared: "is set by the material but the shader declares no such value"
        }
        Self.logger.warning("Shader material \(shaderID): input '\(name)' \(explanation)")
    }

    private static func makePlaceholder(type: MTLTextureType, device: MTLDevice) -> MTLTexture? {
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba8Unorm, width: 1, height: 1,
                                                                  mipmapped: false)
        descriptor.textureType = type
        descriptor.usage = .shaderRead
        descriptor.storageMode = .shared
        guard let texture = device.makeTexture(descriptor: descriptor) else { return nil }

        let white: [UInt8] = [255, 255, 255, 255]
        texture.replace(region: MTLRegionMake2D(0, 0, 1, 1), mipmapLevel: 0, slice: 0, withBytes: white,
                        bytesPerRow: white.count, bytesPerImage: white.count)
        texture.label = "Shader Input Placeholder"
        return texture
    }
}

private extension ShaderMaterialInputLayout {
    func declaresTexture(_ name: String) -> Bool {
        members.contains { member in
            guard member.name == name, case .texture = member.kind else { return false }
            return true
        }
    }

    func declaresValue(_ name: String) -> Bool {
        members.contains { member in
            guard member.name == name, case .value = member.kind else { return false }
            return true
        }
    }
}

private extension MTLPixelFormat {
    /// Whether a shader reads the format as integers, which a `texture2d<float>` cannot.
    var isInteger: Bool {
        switch self {
        case .r8Uint, .r8Sint, .r16Uint, .r16Sint, .r32Uint, .r32Sint,
             .rg8Uint, .rg8Sint, .rg16Uint, .rg16Sint, .rg32Uint, .rg32Sint,
             .rgba8Uint, .rgba8Sint, .rgba16Uint, .rgba16Sint, .rgba32Uint, .rgba32Sint,
             .rgb10a2Uint, .stencil8, .x32_stencil8, .x24_stencil8:
            true
        default:
            false
        }
    }
}

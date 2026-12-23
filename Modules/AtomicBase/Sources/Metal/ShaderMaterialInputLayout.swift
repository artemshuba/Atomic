
import Metal

/// Where each member of a fragment's ``ShaderMaterialInputs`` struct lies, read from the compiled function.
///
/// The struct is a Metal argument buffer in its tier 2 form: a plain struct whose texture members are 8-byte
/// handles. A registered function has one layout object, shared by all of its pipelines, so a draw compares
/// layouts by identity.
final class ShaderMaterialInputLayout: Sendable {
    /// What a member holds.
    enum Kind: Sendable, Equatable {
        /// The handle of a float texture of this type.
        case texture(MTLTextureType)
        /// This many `float`s.
        case value(componentCount: Int)
    }

    struct Member: Sendable, Equatable {
        let name: String
        /// Bytes from the start of the struct.
        let offset: Int
        let kind: Kind
    }

    /// The fragment buffer slot of the struct.
    static let bufferIndex = 6
    /// The most bytes `setFragmentBytes` takes.
    static let maximumByteCount = 4096

    let members: [Member]
    /// Size of the struct, padding included.
    let byteCount: Int

    init(members: [Member], byteCount: Int) {
        self.members = members
        self.byteCount = byteCount
    }

    /// The layout of the struct `functionName` declares at ``bufferIndex``, or nil when it declares nothing there.
    ///
    /// - Parameter supportsTextureHandles: whether the device has tier 2 argument buffers, which the struct needs.
    /// - Throws: ``MetalRendererError/invalidShaderMaterialDefinition(_:)`` for a declaration the engine cannot fill.
    static func make(
        functionName: String,
        library: MTLLibrary,
        supportsTextureHandles: Bool
    ) throws -> ShaderMaterialInputLayout? {
        guard let bindings = library.reflection(functionName: functionName)?.bindings,
              let binding = bindings.first(where: { $0.type == .buffer && $0.index == bufferIndex })
        else { return nil }

        func invalid(_ reason: String) -> MetalRendererError {
            .invalidShaderMaterialDefinition("\(functionName): \(reason)")
        }
        guard supportsTextureHandles else {
            throw invalid("inputs at buffer(\(bufferIndex)) need a device with tier 2 argument buffers")
        }
        guard let buffer = binding as? any MTLBufferBinding, let structType = buffer.bufferStructType else {
            throw invalid("buffer(\(bufferIndex)) is reserved for a struct of inputs, and '\(binding.name)' is not one")
        }
        guard buffer.bufferDataSize <= maximumByteCount else {
            throw invalid("'\(binding.name)' is \(buffer.bufferDataSize) bytes, over the limit of \(maximumByteCount)")
        }

        let members = try structType.members.map { member in
            guard let kind = kind(of: member) else {
                throw invalid("the type of input '\(member.name)' is not supported")
            }
            return Member(name: member.name, offset: member.offset, kind: kind)
        }
        return ShaderMaterialInputLayout(members: members, byteCount: buffer.bufferDataSize)
    }

    private static func kind(of member: MTLStructMember) -> Kind? {
        switch member.dataType {
        case .float: return .value(componentCount: 1)
        case .float2: return .value(componentCount: 2)
        case .float3: return .value(componentCount: 3)
        case .float4: return .value(componentCount: 4)
        case .texture:
            guard let texture = member.textureReferenceType(), !texture.isDepthTexture, texture.access == .readOnly,
                  [.float, .half].contains(texture.textureDataType),
                  [.type2D, .type2DArray].contains(texture.textureType)
            else { return nil }

            return .texture(texture.textureType)
        default: return nil
        }
    }
}

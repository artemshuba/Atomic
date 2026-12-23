import Metal

/// The bytes of a fragment's ``ShaderMaterialInputs`` struct, ready to bind, with the textures its handles name.
///
/// Immutable, so an encoder that already holds a block recognizes it by identity.
final class ShaderMaterialInputBlock: @unchecked Sendable {
    /// The layout the bytes were written for. They mean nothing to a function with another one.
    let layout: ShaderMaterialInputLayout
    let bytes: [UInt8]
    /// Every texture a handle in ``bytes`` names. A handle does not keep its texture alive.
    let textures: [any MTLResource]

    init(layout: ShaderMaterialInputLayout, bytes: [UInt8], textures: [any MTLResource]) {
        self.layout = layout
        self.bytes = bytes
        self.textures = textures
    }
}

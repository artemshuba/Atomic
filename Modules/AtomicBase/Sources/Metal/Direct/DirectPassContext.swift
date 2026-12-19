import Metal

/// What a ``DirectFramePass`` draws with, for as long as its encode closure runs. It cannot be kept.
public struct DirectPassContext: ~Copyable {
    /// The encoder, with the pass's writes as its colour attachments. The engine ends it.
    public let encoder: any MTLRenderCommandEncoder
    /// The frame being drawn.
    public let frame: DirectRenderFrame
    /// The width in pixels of what the pass draws into.
    public let width: Int
    /// The height in pixels of what the pass draws into.
    public let height: Int

    private let pass: DirectFramePass
    private let textures: [DirectPassResource: any MTLTexture]

    init(encoder: any MTLRenderCommandEncoder, frame: DirectRenderFrame, width: Int, height: Int,
         pass: DirectFramePass, textures: [DirectPassResource: any MTLTexture]) {
        self.encoder = encoder
        self.frame = frame
        self.width = width
        self.height = height
        self.pass = pass
        self.textures = textures
    }

    /// The texture that holds `resource`, to sample from.
    ///
    /// - Throws: ``DirectPassError/undeclaredRead(pass:resource:)`` unless the pass declares that it reads it.
    public func texture(_ resource: DirectPassResource) throws(DirectPassError) -> any MTLTexture {
        guard pass.reads.contains(resource), let texture = textures[resource] else {
            throw .undeclaredRead(pass: pass.name, resource: "\(resource)")
        }

        return texture
    }
}

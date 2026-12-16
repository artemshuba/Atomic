import Metal

/// The two textures a temporal pass accumulates in: each frame reads the one the last frame wrote and writes the other.
///
/// The shaders read the history by its share of the screen, so it carries on where only the resolution of the frame
/// changes: starting over would show a view's edges unsmoothed each time its scale changes. A frame of another shape
/// starts over.
struct TemporalHistoryTextures {
    private let format: MTLPixelFormat
    private let usage: MTLTextureUsage
    private let label: String
    private var read: MTLTexture?
    private var write: MTLTexture?
    /// Whether the last frame's history is of use to the next.
    private(set) var isValid = false

    /// What the last frame accumulated; nil where the next starts over.
    var accumulated: MTLTexture? { isValid ? read : nil }

    init(format: MTLPixelFormat, usage: MTLTextureUsage, label: String) {
        self.format = format
        self.usage = usage
        self.label = label
    }

    /// The textures for a frame of `width` × `height`; nil where they cannot be made.
    mutating func textures(width: Int, height: Int, device: MTLDevice) -> (read: MTLTexture, write: MTLTexture)? {
        if write?.width != width || write?.height != height {
            write = makeTexture(width: width, height: height, device: device)
        }
        if let read, !Self.haveSameShape(read, width: width, height: height) {
            self.read = nil
        }
        if read == nil {
            isValid = false
            read = makeTexture(width: width, height: height, device: device)
        }

        guard let read, let write else { return nil }
        return (read, write)
    }

    /// Takes the texture just written as the history of the next frame.
    mutating func advance() {
        swap(&read, &write)
        isValid = true
    }

    /// Has the next frame start over.
    mutating func invalidate() {
        isValid = false
    }

    /// Lets the textures go.
    mutating func reset() {
        read = nil
        write = nil
        isValid = false
    }

    /// Whether `texture` is a frame of `width` × `height` at another scale, its sides rounded to pixels.
    private static func haveSameShape(_ texture: MTLTexture, width: Int, height: Int) -> Bool {
        abs(texture.width * height - width * texture.height) * 2 <= texture.width + texture.height + width + height
    }

    private func makeTexture(width: Int, height: Int, device: MTLDevice) -> MTLTexture? {
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: format, width: width, height: height, mipmapped: false)
        descriptor.usage = usage
        descriptor.storageMode = .private

        let texture = device.makeTexture(descriptor: descriptor)
        texture?.label = label
        return texture
    }
}

import Metal

/// A host-owned Metal texture that a material samples directly, without any CPU pixels or upload.
///
/// This is the Metal backend's ``ExternalTexture``: wrap a GPU-resident texture — typically a
/// ``RenderViewSurface/colorTexture`` — and bind it through ``TextureReference/external(_:colorEncoding:)``
/// on any `TextureMaterial` slot or `ShaderMaterial.textures` entry. The renderer samples the texture
/// object itself each frame, so content written by earlier GPU work on the renderer's command queue
/// (a `renderView` submission, a blit, a compute pass) is visible to the next frame that samples it.
///
/// Ownership and lifetime: the handle retains `texture`; the renderer never caches, copies, uploads, or
/// releases it, and never accounts for its bytes. The host keeps the texture valid while any material
/// references the handle. Replacing the texture means creating a new handle — identity is the handle
/// object, so two handles wrapping the same texture are two different texture references, and the
/// same handle bound in several materials is one reference.
///
/// Sampling contract: the texture must have `.shaderRead` usage, and it is only ordered against frames
/// encoded on the same `MTLCommandQueue` — the renderer guarantees this for its own render-view
/// surfaces; a texture written from another queue needs host-side synchronization.
///
/// - Important: Raster-only and runtime-only. The path tracer's material atlas skips external
///   textures (the slot falls back to the material's scalar factor), and `.amaterial` / `.ascene`
///   serialization drops the reference like every other non-file source. The reference's
///   `colorEncoding` is informational for this source: the sampler decodes according to the
///   texture's own pixel format (`_srgb` formats decode to linear, plain formats are read as-is).
public final class ExternalTextureHandle: ExternalTexture, Hashable, @unchecked Sendable {
    /// The GPU texture materials sample. Owned by the host; never mutated by the renderer.
    public let texture: any MTLTexture
    /// Optional diagnostic name used in renderer logs (falls back to `texture.label`).
    public let sourceLabel: String?

    /// Wraps a shader-readable Metal texture for material sampling.
    public init(texture: any MTLTexture, sourceLabel: String? = nil) {
        self.texture = texture
        self.sourceLabel = sourceLabel
    }

    /// Identity equality: the same handle object, not the same underlying texture.
    public static func == (lhs: ExternalTextureHandle, rhs: ExternalTextureHandle) -> Bool {
        lhs === rhs
    }

    /// Hashes the handle's object identity.
    public func hash(into hasher: inout Hasher) {
        hasher.combine(ObjectIdentifier(self))
    }
}

extension ExternalTextureHandle: CustomStringConvertible {
    public var description: String {
        "external texture \(sourceLabel ?? texture.label ?? "unlabeled")"
    }
}

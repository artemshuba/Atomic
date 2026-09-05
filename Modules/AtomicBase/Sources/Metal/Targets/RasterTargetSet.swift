import Metal

/// Renderer-owned live-raster attachment allocation, extracted from the `MetalRenderer` god-object.
///
/// Owns the color/depth/MSAA/reduced-resolution attachments the live raster path renders into and
/// caches them across frames, re-allocating only when the drawable size or sample count changes. Pure
/// allocation state keyed on `device`, the drawable color format, and the current `sampleCount`
/// (kept in sync by the renderer). No frame logic and no drawable dependency — the drawable-tied slot
/// is bound late by the caller. `MetalRenderer` keeps the exact public/internal read sites via
/// sanitizing-free forwarders (`renderer.forwardDepthTexture` → `rasterTargets.forwardDepthTexture`).
///
/// Most targets allocate on MainActor during preparation. RT-shadow scratch may allocate in the
/// admitted worker encoding interval, which excludes host mutation/other CPU encoders throughout that
/// interval; committed GPU commands retain old textures and shared scratch writes follow queue order.
@MainActor
final class RasterTargetSet {
    private let device: MTLDevice
    /// Drawable color format resolved from `configuration.colorFormat`; the MSAA/reduced color attachments
    /// match it so their resolve target (the drawable) is format-compatible.
    private let colorPixelFormat: MTLPixelFormat
    /// Active realtime-raster MSAA sample count. Runtime-mutable: the renderer assigns it from
    /// `setRasterSampleCount` so the depth/native allocators see the current value.
    var sampleCount: Int

    init(device: MTLDevice, colorPixelFormat: MTLPixelFormat, sampleCount: Int) {
        self.device = device
        self.colorPixelFormat = colorPixelFormat
        self.sampleCount = sampleCount
    }

    /// Shared RT-shadow depth scratch; GPU command order and the exclusive CPU encoder govern reuse.
    var rtShadowDepthTexture: MTLTexture?

    func updateRTShadowDepthTexture(width: Int, height: Int) -> MTLTexture? {
        if let existing = rtShadowDepthTexture, existing.width == width, existing.height == height {
            return existing
        }
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .depth32Float, width: width, height: height, mipmapped: false
        )
        descriptor.usage = [.renderTarget, .shaderRead]
        descriptor.storageMode = .private
        let texture = device.makeTexture(descriptor: descriptor)
        texture?.label = "RT Shadow Depth Prepass"
        rtShadowDepthTexture = texture
        return texture
    }

    // MARK: - Cached attachments

    /// Single-sample depth resolved from the MSAA forward pass, so the post-resolve passes
    /// (selection mask/outline, wire, overlays) keep their single-sample pipelines and depth.
    var resolvedDepthTexture: MTLTexture?
    /// Renderer-owned full-drawable-size forward colour attachment for the native (full-scale) live
    /// raster path: the MSAA colour target the forward pass renders into (its resolve target is the
    /// drawable), or `nil` at single-sample (the drawable is the colour attachment directly).
    var forwardColorTexture: MTLTexture?
    /// Renderer-owned full-drawable-size forward depth attachment for the native live raster path
    /// (paired with ``forwardColorTexture``). Re-allocated when the drawable size or sample count changes.
    var forwardDepthTexture: MTLTexture?
    /// MSAA colour attachment used by the forward pass when the realtime render scale is `< 1`. `nil` at
    /// full scale (the view's drawable-tied MSAA colour attachment is used).
    var scaledForwardColorTexture: MTLTexture?
    /// Reduced-size MSAA depth attachment for the render-scale path (paired with
    /// ``scaledForwardColorTexture``). `nil` at full scale.
    var scaledForwardDepthTexture: MTLTexture?
    /// Reduced-size single-sample depth the render-scale MSAA forward pass resolves into (the analog of
    /// ``resolvedDepthTexture`` at the reduced size). `nil` at full scale or single-sample.
    var scaledResolvedDepthTexture: MTLTexture?
    /// Full-drawable-size single-sample depth used only by the render-scale path so editor chrome
    /// depth-tests at full resolution over the upscaled scene. `nil` at full scale.
    var scaledChromeDepthTexture: MTLTexture?
    /// Single-sample depth used only by the foreground layer after the world image is composed.
    var foregroundDepthTexture: MTLTexture?
    /// Shader-readable forward depth target used as the conservative Hi-Z source. Under MSAA this keeps
    /// all samples so `MetalHiZPyramidPass` can max-resolve them instead of relying on sample0 depth.
    var hiZForwardDepthTexture: MTLTexture?

    // MARK: - Attachment descriptors

    /// The renderer-owned forward-pass attachments the realtime render-scale path (`rasterResolutionScale
    /// < 1`) renders into: a reduced-size colour attachment, its paired depth attachment, and (under
    /// MSAA) the reduced single-sample resolved depth the post-resolve passes read.
    struct ScaledForwardTargets {
        var color: MTLTexture
        var depth: MTLTexture
        /// The single-sample depth the post/chrome passes consume: the reduced resolved depth under MSAA,
        /// else the reduced depth attachment itself.
        var resolvedDepth: MTLTexture
    }

    /// The renderer-owned forward attachments for the native (full-scale) live raster path.
    struct NativeForwardTargets {
        /// The MSAA colour attachment the forward pass renders into (its resolve target is the drawable);
        /// `nil` for the single-sample path, where the drawable is the colour attachment itself.
        var color: MTLTexture?
        /// The forward depth attachment (MSAA under MSAA, single-sample otherwise).
        var depth: MTLTexture
    }

    // MARK: - Allocation

    /// Allocates the single-sample depth target that the MSAA forward pass resolves into,
    /// so the post-resolve passes can depth-test against a matching single-sample texture.
    func updateResolvedDepthTexture(to size: CGSize) {
        guard sampleCount > 1, size.width > 0, size.height > 0 else {
            resolvedDepthTexture = nil
            return
        }

        let width = Int(size.width.rounded())
        let height = Int(size.height.rounded())
        guard width > 0, height > 0,
              resolvedDepthTexture?.width != width || resolvedDepthTexture?.height != height else {
            return
        }

        let descriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .depth32Float,
            width: width,
            height: height,
            mipmapped: false
        )
        descriptor.storageMode = .private
        descriptor.usage = [.renderTarget, .shaderRead]
        resolvedDepthTexture = device.makeTexture(descriptor: descriptor)
    }

    @discardableResult
    func updateForegroundDepthTexture(to size: CGSize) -> MTLTexture? {
        guard size.width > 0, size.height > 0 else {
            foregroundDepthTexture = nil
            return nil
        }

        let width = Int(size.width.rounded())
        let height = Int(size.height.rounded())
        guard width > 0, height > 0,
              foregroundDepthTexture?.width != width || foregroundDepthTexture?.height != height else {
            return foregroundDepthTexture
        }

        let descriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .depth32Float,
            width: width,
            height: height,
            mipmapped: false
        )
        descriptor.storageMode = .private
        descriptor.usage = [.renderTarget]
        foregroundDepthTexture = device.makeTexture(descriptor: descriptor)
        foregroundDepthTexture?.label = "Foreground Layer Depth"
        return foregroundDepthTexture
    }

    /// Allocates (and caches) the reduced-size forward-pass attachments for the render-scale path at the
    /// given `width`/`height` and `sampleCount`, matching the drawable colour format. Reuses the cached
    /// textures when the size/sample count/colour format is unchanged; returns `nil` if allocation fails.
    ///
    /// `colorFormat` overrides the drawable format for the HDR-ordering path
    /// (``RendererHDROrderingMode/always``), where the forward colour attachment is a multisampled
    /// `rgba16Float` that resolves into the HDR scene-colour transient. `nil` (every pre-existing
    /// caller) keeps the configured drawable format. The format is part of the reuse check, so toggling
    /// HDR ordering reallocates instead of handing back a mismatched attachment.
    func scaledForwardTargets(
        width: Int,
        height: Int,
        sampleCount: Int,
        colorFormat: MTLPixelFormat? = nil
    ) -> ScaledForwardTargets? {
        guard width > 0, height > 0 else { return nil }
        let isMSAA = sampleCount > 1
        let textureType: MTLTextureType = isMSAA ? .type2DMultisample : .type2D
        let resolvedColorFormat = colorFormat ?? colorPixelFormat

        if scaledForwardColorTexture?.width != width
            || scaledForwardColorTexture?.height != height
            || scaledForwardColorTexture?.sampleCount != sampleCount
            || scaledForwardColorTexture?.pixelFormat != resolvedColorFormat {
            let colorDescriptor = MTLTextureDescriptor.texture2DDescriptor(
                pixelFormat: resolvedColorFormat, width: width, height: height, mipmapped: false)
            colorDescriptor.textureType = textureType
            colorDescriptor.sampleCount = sampleCount
            colorDescriptor.storageMode = .private
            colorDescriptor.usage = [.renderTarget]
            scaledForwardColorTexture = device.makeTexture(descriptor: colorDescriptor)
            scaledForwardColorTexture?.label = "Scaled Forward Color"

            let depthDescriptor = MTLTextureDescriptor.texture2DDescriptor(
                pixelFormat: .depth32Float, width: width, height: height, mipmapped: false)
            depthDescriptor.textureType = textureType
            depthDescriptor.sampleCount = sampleCount
            depthDescriptor.storageMode = .private
            // `.shaderRead` so the depth-aware volumetric/reduced composites and SSAO can sample it at the
            // reduced size (single-sample only; MSAA depth resolves into `scaledResolvedDepthTexture`).
            depthDescriptor.usage = isMSAA ? [.renderTarget] : [.renderTarget, .shaderRead]
            scaledForwardDepthTexture = device.makeTexture(descriptor: depthDescriptor)
            scaledForwardDepthTexture?.label = "Scaled Forward Depth"

            if isMSAA {
                let resolvedDescriptor = MTLTextureDescriptor.texture2DDescriptor(
                    pixelFormat: .depth32Float, width: width, height: height, mipmapped: false)
                resolvedDescriptor.storageMode = .private
                resolvedDescriptor.usage = [.renderTarget, .shaderRead]
                scaledResolvedDepthTexture = device.makeTexture(descriptor: resolvedDescriptor)
                scaledResolvedDepthTexture?.label = "Scaled Forward Resolved Depth"
            } else {
                scaledResolvedDepthTexture = nil
            }
        }

        guard let color = scaledForwardColorTexture, let depth = scaledForwardDepthTexture else { return nil }
        let resolvedDepth = isMSAA ? scaledResolvedDepthTexture : depth
        guard let resolvedDepth else { return nil }
        return ScaledForwardTargets(color: color, depth: depth, resolvedDepth: resolvedDepth)
    }

    /// Allocates (and caches) the renderer-owned forward colour + depth attachments for the native
    /// (full-scale) live raster path at the given full-drawable `width`/`height` and `sampleCount`. The
    /// colour attachment is allocated only under MSAA (its resolve target is the drawable, bound late); at
    /// single-sample the drawable is the colour attachment directly, so `color` is `nil`. Depth is always
    /// renderer-owned. Reuses the cached textures when size/sample count/colour format are unchanged;
    /// `nil` on failure.
    ///
    /// `colorFormat` overrides the drawable format for the HDR-ordering path
    /// (``RendererHDROrderingMode/always``): the multisampled colour attachment then carries
    /// scene-referred `rgba16Float` and resolves into the HDR scene-colour transient rather than into
    /// the drawable. `nil` (every pre-existing caller) keeps the configured drawable format, whose
    /// resolve target is the drawable itself.
    func nativeForwardTargets(
        width: Int,
        height: Int,
        sampleCount forwardSampleCount: Int,
        colorFormat: MTLPixelFormat? = nil
    ) -> NativeForwardTargets? {
        guard width > 0, height > 0 else { return nil }
        let isMSAA = forwardSampleCount > 1
        let resolvedColorFormat = colorFormat ?? colorPixelFormat

        // MSAA colour attachment (nil at single-sample: the drawable is the attachment directly).
        if isMSAA {
            if forwardColorTexture?.width != width
                || forwardColorTexture?.height != height
                || forwardColorTexture?.sampleCount != forwardSampleCount
                || forwardColorTexture?.pixelFormat != resolvedColorFormat {
                let colorDescriptor = MTLTextureDescriptor.texture2DDescriptor(
                    pixelFormat: resolvedColorFormat, width: width, height: height, mipmapped: false)
                colorDescriptor.textureType = .type2DMultisample
                colorDescriptor.sampleCount = forwardSampleCount
                colorDescriptor.storageMode = .private
                colorDescriptor.usage = [.renderTarget]
                forwardColorTexture = device.makeTexture(descriptor: colorDescriptor)
                forwardColorTexture?.label = "Forward Color (MSAA)"
            }
        } else {
            forwardColorTexture = nil
        }

        let textureType: MTLTextureType = isMSAA ? .type2DMultisample : .type2D
        if forwardDepthTexture?.width != width
            || forwardDepthTexture?.height != height
            || forwardDepthTexture?.sampleCount != forwardSampleCount {
            let depthDescriptor = MTLTextureDescriptor.texture2DDescriptor(
                pixelFormat: .depth32Float, width: width, height: height, mipmapped: false)
            depthDescriptor.textureType = textureType
            depthDescriptor.sampleCount = forwardSampleCount
            depthDescriptor.storageMode = .private
            depthDescriptor.usage = [.renderTarget, .shaderRead]
            forwardDepthTexture = device.makeTexture(descriptor: depthDescriptor)
            forwardDepthTexture?.label = "Forward Depth"
        }

        if isMSAA, forwardColorTexture == nil { return nil }
        guard let depth = forwardDepthTexture else { return nil }
        return NativeForwardTargets(color: isMSAA ? forwardColorTexture : nil, depth: depth)
    }

    /// Builds the live raster path's forward render-pass descriptor from renderer-owned attachments,
    /// with the drawable-tied slot left unbound. The MSAA colour `resolveTexture` (MSAA) or the colour
    /// `texture` (single-sample) stays `nil` and is bound just before execution once the drawable is
    /// acquired. `clearColor` is the resolved background clear the caller computed.
    func makeLiveForwardRenderPassDescriptor(
        targets: NativeForwardTargets,
        useMSAA: Bool,
        clearColor: MTLClearColor
    ) -> MTLRenderPassDescriptor {
        let descriptor = MTLRenderPassDescriptor()
        descriptor.colorAttachments[0].loadAction = .clear
        descriptor.colorAttachments[0].clearColor = clearColor
        if useMSAA, let color = targets.color {
            descriptor.colorAttachments[0].texture = color
            // Resolve target (the drawable) bound late.
            descriptor.colorAttachments[0].storeAction = .multisampleResolve
        } else {
            // Colour attachment texture (the drawable) bound late.
            descriptor.colorAttachments[0].storeAction = .store
        }
        descriptor.depthAttachment.texture = targets.depth
        descriptor.depthAttachment.loadAction = .clear
        descriptor.depthAttachment.clearDepth = 1.0
        descriptor.depthAttachment.storeAction = .store
        return descriptor
    }

    /// Allocates (and caches) the full-drawable-size single-sample depth target the render-scale path
    /// uses for editor chrome + the foreground layer, so they depth-test at full resolution over the
    /// upscaled scene. Single-sample. Returns `nil` on failure.
    func scaledChromeDepthTexture(width: Int, height: Int) -> MTLTexture? {
        guard width > 0, height > 0 else { return nil }
        if scaledChromeDepthTexture?.width != width || scaledChromeDepthTexture?.height != height {
            let descriptor = MTLTextureDescriptor.texture2DDescriptor(
                pixelFormat: .depth32Float, width: width, height: height, mipmapped: false)
            descriptor.storageMode = .private
            descriptor.usage = [.renderTarget]
            scaledChromeDepthTexture = device.makeTexture(descriptor: descriptor)
            scaledChromeDepthTexture?.label = "Scaled Chrome Depth"
        }
        return scaledChromeDepthTexture
    }

    /// Allocates a depth target that the forward pass can render into and the Hi-Z builder can read.
    /// Separate from `resolvedDepthTexture`: post/chrome consume the sample0-resolved single-sample
    /// depth, while Hi-Z consumes this conservative source (MSAA max over samples).
    func updateHiZForwardDepthTexture(matching source: MTLTexture?, sampleCount depthSampleCount: Int) -> MTLTexture? {
        guard let source, source.width > 0, source.height > 0 else {
            hiZForwardDepthTexture = nil
            return nil
        }

        let depthSampleCount = max(1, depthSampleCount)
        let textureType: MTLTextureType = depthSampleCount > 1 ? .type2DMultisample : .type2D
        if let texture = hiZForwardDepthTexture,
           texture.width == source.width,
           texture.height == source.height,
           texture.pixelFormat == source.pixelFormat,
           texture.sampleCount == depthSampleCount,
           texture.textureType == textureType {
            return texture
        }

        let descriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: source.pixelFormat,
            width: source.width,
            height: source.height,
            mipmapped: false
        )
        descriptor.textureType = textureType
        descriptor.sampleCount = depthSampleCount
        descriptor.storageMode = .private
        descriptor.usage = [.renderTarget, .shaderRead]
        guard let texture = device.makeTexture(descriptor: descriptor) else {
            hiZForwardDepthTexture = nil
            return nil
        }
        texture.label = depthSampleCount > 1 ? "Hi-Z Forward MSAA Depth" : "Hi-Z Forward Depth"
        hiZForwardDepthTexture = texture
        return texture
    }
}

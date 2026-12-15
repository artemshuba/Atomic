import Metal

/// The encoder slots a render pipeline's compiled functions actually read, taken from pipeline
/// reflection (`MTLPipelineOption.bindingInfo`) when the pipeline is built.
///
/// Metal's debug layer reports every slot that is bound but never read by a draw as an unused-binding
/// validation warning, and the engine gates on zero of them — so a draw must bind only what its
/// pipeline consumes. The stock forward pipelines read the whole forward binding set and use ``all``.
/// Host ``ShaderMaterial`` pipelines carry their reflected usage instead: a surface shader
/// (`ATOMIC_SURFACE_LIGHTING_BINDINGS`) reads the same set as `f_main`, while a procedural fragment
/// that reads only its parameter block must not be handed the frame resources, the fallback
/// `MaterialUniforms`, or the placeholder material textures a shading pipeline needs.
///
/// Slots are bitmasks over indices `0..<64` per stage and argument kind (the forward path uses fewer
/// than 32). Reflection reports the `[[stage_in]]` vertex fetch as vertex buffer 0, so a stock
/// `v_main` pipeline reads vertex buffers 0 (mesh), 1 (frame uniforms), and 2 (draw uniforms).
struct RenderPipelineBindingUsage: Sendable, Equatable {
    /// Vertex-stage buffer slots the vertex function reads.
    var vertexBuffers: UInt64
    /// Fragment-stage buffer slots the fragment function reads.
    var fragmentBuffers: UInt64
    /// Fragment-stage texture slots the fragment function reads.
    var fragmentTextures: UInt64
    /// Fragment-stage sampler slots the fragment function reads.
    var fragmentSamplers: UInt64

    /// Conservative "reads every slot" usage — the stock forward pipelines, and the fallback for a
    /// shader material without a registered pipeline for the requested mode (which then draws with
    /// the stock pipeline).
    static let all = RenderPipelineBindingUsage(
        vertexBuffers: .max, fragmentBuffers: .max, fragmentTextures: .max, fragmentSamplers: .max)

    /// Reads nothing — the identity for ``formUnion(_:)``.
    static let none = RenderPipelineBindingUsage(
        vertexBuffers: 0, fragmentBuffers: 0, fragmentTextures: 0, fragmentSamplers: 0)

    /// This usage without the parameter block of a ``ShaderMaterial`` (buffer 5), which only host functions read:
    /// what a stock pipeline reads when it draws the material's fallback surface.
    var withoutShaderMaterialParameters: RenderPipelineBindingUsage {
        var usage = self
        usage.vertexBuffers &= ~(1 << Self.shaderMaterialParametersIndex)
        usage.fragmentBuffers &= ~(1 << Self.shaderMaterialParametersIndex)
        return usage
    }

    /// The buffer slot of `ShaderMaterialParameters`, in both stages.
    private static let shaderMaterialParametersIndex = 5

    init(vertexBuffers: UInt64, fragmentBuffers: UInt64, fragmentTextures: UInt64, fragmentSamplers: UInt64) {
        self.vertexBuffers = vertexBuffers
        self.fragmentBuffers = fragmentBuffers
        self.fragmentTextures = fragmentTextures
        self.fragmentSamplers = fragmentSamplers
    }

    /// Collects the used bindings of a built render pipeline. Only bindings the compiler kept
    /// (`isUsed`) count: an argument the function declares but never reads is exactly the kind of
    /// slot the debug layer flags when bound. Indices at or above 64 are ignored (none exist in the
    /// forward ABI).
    init(reflection: MTLRenderPipelineReflection) {
        self = .none
        for binding in reflection.vertexBindings where binding.isUsed {
            if binding.type == .buffer { vertexBuffers |= Self.bit(binding.index) }
        }
        for binding in reflection.fragmentBindings where binding.isUsed {
            switch binding.type {
            case .buffer: fragmentBuffers |= Self.bit(binding.index)
            case .texture: fragmentTextures |= Self.bit(binding.index)
            case .sampler: fragmentSamplers |= Self.bit(binding.index)
            default: break
            }
        }
    }

    func readsVertexBuffer(_ index: Int) -> Bool { vertexBuffers & Self.bit(index) != 0 }
    func readsFragmentBuffer(_ index: Int) -> Bool { fragmentBuffers & Self.bit(index) != 0 }
    func readsFragmentTexture(_ index: Int) -> Bool { fragmentTextures & Self.bit(index) != 0 }
    func readsFragmentSampler(_ index: Int) -> Bool { fragmentSamplers & Self.bit(index) != 0 }

    /// The slots this usage reads that `other` does not cover — what a pass still has to bind before
    /// a draw with this usage when `other` is what it has bound so far.
    func subtracting(_ other: RenderPipelineBindingUsage) -> RenderPipelineBindingUsage {
        RenderPipelineBindingUsage(
            vertexBuffers: vertexBuffers & ~other.vertexBuffers,
            fragmentBuffers: fragmentBuffers & ~other.fragmentBuffers,
            fragmentTextures: fragmentTextures & ~other.fragmentTextures,
            fragmentSamplers: fragmentSamplers & ~other.fragmentSamplers)
    }

    mutating func formUnion(_ other: RenderPipelineBindingUsage) {
        vertexBuffers |= other.vertexBuffers
        fragmentBuffers |= other.fragmentBuffers
        fragmentTextures |= other.fragmentTextures
        fragmentSamplers |= other.fragmentSamplers
    }

    private static func bit(_ index: Int) -> UInt64 {
        guard index >= 0, index < 64 else { return 0 }
        return 1 << UInt64(index)
    }
}


/// The textures and numbers a ``ShaderMaterial`` hands to its fragment function by name.
///
/// The fragment declares them as one struct at `buffer(6)`, and each entry reaches the member of the same
/// name. There is no slot to agree on, so parts of a surface written apart do not collide, and the number of
/// textures is limited only by the size of the struct (4096 bytes, about 500 textures).
///
/// ```metal
/// struct SurfaceInputs {
///     texture2d<float> wear;
///     texture2d_array<float> decals;
///     float wearDepth;
/// };
///
/// fragment float4 surface(ShaderMaterialVertex in [[stage_in]],
///                         constant SurfaceInputs& inputs [[buffer(6)]]) { … }
/// ```
///
/// ```swift
/// material.inputs[texture: "wear"] = wearMap
/// material.inputs[value: "wearDepth"] = SIMD4(0.02, 0, 0, 0)
/// ```
///
/// Members may be `texture2d` and `texture2d_array` of `float` or `half`, `float`, `float2`, `float3` and
/// `float4`. Registering a shader with any other member throws.
///
/// - Important: Declare only what the fragment reads. Metal does not report which members of the struct are
///   read, so every declared texture is loaded and uploaded.
public struct ShaderMaterialInputs: Sendable, Equatable {
    /// The textures by member name.
    private(set) var textures: [String: TextureReference] = [:]
    /// The numbers by member name, every component finite.
    private(set) var values: [String: SIMD4<Float>] = [:]

    /// Whether nothing is set.
    public var isEmpty: Bool { textures.isEmpty && values.isEmpty }

    /// Creates inputs with nothing set.
    public init() {}

    /// The texture for the member `name`. Nil removes it.
    ///
    /// A member whose texture is missing, still loading, or of another type than the shader declares samples
    /// opaque white.
    public subscript(texture name: String) -> TextureReference? {
        get { textures[name] }
        set { textures[name] = newValue }
    }

    /// The number for the member `name`. Nil removes it, and the shader then reads zero.
    ///
    /// A member narrower than `float4` takes the leading components. A component that is not finite is stored
    /// as zero.
    public subscript(value name: String) -> SIMD4<Float>? {
        get { values[name] }
        set { values[name] = newValue.map(Self.finite) }
    }

    /// These inputs with their frame-varying textures pinned to what the frame being captured shows.
    func pinned(with texturePins: inout DynamicTextureFramePinRegistry) -> ShaderMaterialInputs {
        guard !textures.isEmpty else { return self }

        var pinned = self
        for (name, reference) in textures {
            pinned.textures[name] = texturePins.pin(reference)
        }
        return pinned
    }

    private static func finite(_ value: SIMD4<Float>) -> SIMD4<Float> {
        var finite = value
        for lane in value.indices where !value[lane].isFinite {
            finite[lane] = 0
        }
        return finite
    }
}

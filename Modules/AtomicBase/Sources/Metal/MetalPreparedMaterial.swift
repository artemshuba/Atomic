import Metal

/// A material's binding with its maps resolved and its uniforms decoded: made by
/// ``MetalMaterialBinder`` the first time an encoder draws the material, and replayed for each later
/// draw of it, so a frame resolves a material's maps and decodes its colours once per pass rather
/// than once per draw.
struct MetalPreparedMaterial {
    /// A resolved map and the fragment texture slot it binds to.
    struct Map {
        let index: Int
        let texture: MTLTexture
    }

    /// Which binding the draw replays.
    enum Kind {
        /// A basic material: its uniforms alone.
        case basic
        /// A texture material: its maps on the standard slots, then its uniforms.
        case texture
        /// A shader material: its fallback uniforms, its parameter block and its maps on the custom
        /// slots. `resolvedSlots` holds a bit for each custom slot whose map was resolved: only the
        /// slots the pipeline read when it was prepared, so a map nothing samples is never uploaded.
        /// `inputs` is the block of named inputs, for a pipeline that reads one.
        case shader(parameters: ShaderMaterialParameters, resolvedSlots: UInt32, inputs: ShaderMaterialInputBlock?)
    }

    let kind: Kind
    /// The decoded fragment `MaterialUniforms`, before the draw's lighting channels go in.
    let uniforms: MaterialUniforms
    let maps: [Map]
}

/// A prepared material kept with its capture (``RasterMaterialBox/preparedBinding(for:at:)``) for later
/// frames.
final class MetalPreparedMaterialBinding {
    let prepared: MetalPreparedMaterial

    init(_ prepared: MetalPreparedMaterial) {
        self.prepared = prepared
    }
}

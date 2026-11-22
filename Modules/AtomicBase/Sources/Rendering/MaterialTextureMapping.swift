/// How a material's texture maps are laid onto a surface.
public enum MaterialTextureMapping: Int, Sendable, Equatable, CaseIterable {
    /// Through the mesh's UVs and the material's UV transform.
    case uv = 0
    /// On the three world axis planes, blended by the geometric normal to the fourth power: x-facing
    /// faces through world (z, y), y-facing through (x, z), z-facing through (x, y), each in the material's
    /// UV transform. Needs no UVs, shows no seams, and matches a procedural surface shader that maps itself
    /// the same way, so a bake of one draws where it did. Raster only: the path tracer keeps UVs.
    case worldTriplanar = 1
}

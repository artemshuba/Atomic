/// How a material's texture maps are laid onto a surface.
public enum MaterialTextureMapping: Int, Sendable, Equatable, CaseIterable {
    /// Through the mesh's UVs and the material's UV transform.
    case uv = 0
    /// On the three world axis planes, blended by the geometric normal to the fourth power: x-facing
    /// faces through world (z, y), y-facing through (x, z), z-facing through (x, y), each in the material's
    /// UV transform. Needs no UVs, shows no seams, and matches a procedural surface shader that maps itself
    /// the same way, so a bake of one draws where it did. The path tracer takes one plane a sample, as likely
    /// as its weight, and the samples blend them.
    case worldTriplanar = 1
    /// Through the mesh's UVs, each part shifted across the (tiling) maps by a hash of the seed in the
    /// fraction of its `uv1.x`: parts that carry their own frame and seed (furniture boards, laid on along
    /// their grain) each show their own stretch of the texture instead of the same one. Across a part's
    /// edges the maps go on through its thickness (`uv1.y`), so a board's edge is not smeared from one row
    /// of texels.
    case partUV = 2
}

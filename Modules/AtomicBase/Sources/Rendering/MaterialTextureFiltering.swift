/// How a material's texture maps are filtered when the raster path samples them.
public enum MaterialTextureFiltering: Sendable, Equatable {
    /// Trilinear filtering with mipmaps and 8× anisotropy: the default for photographic and
    /// authored PBR maps.
    case linear
    /// Point sampling of the full-resolution image, no mipmaps: hard texel edges at any distance,
    /// for pixel art and deliberately low-resolution looks. Distant surfaces alias and shimmer, as
    /// unfiltered texels do.
    case nearest
    /// Bilinear sampling of the full-resolution image, no mipmaps: for textures authored with a
    /// single level, such as packed atlases whose generated mips would blend neighbouring tiles and
    /// thin an alpha-tested mask below its threshold. Distant surfaces alias, as unmipmapped textures
    /// do; texel edges stay smooth up close.
    case bilinear
}

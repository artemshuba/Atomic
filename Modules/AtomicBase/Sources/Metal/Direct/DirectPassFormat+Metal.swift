import Metal

extension DirectPassFormat {
    /// The Metal format to build a host pipeline with, for a view or still whose output is in `output`.
    public func metalPixelFormat(output: MTLPixelFormat) -> MTLPixelFormat {
        switch self {
        case .output: output
        case .rgba16Float: .rgba16Float
        case .rg16Float: .rg16Float
        case .r16Float: .r16Float
        case .rgba8Unorm: .rgba8Unorm
        case .r8Unorm: .r8Unorm
        }
    }
}

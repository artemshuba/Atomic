import Metal

extension LinearRGBA {
    var metalClearColor: MTLClearColor {
        MTLClearColor(
            red: Double(red),
            green: Double(green),
            blue: Double(blue),
            alpha: Double(alpha)
        )
    }
}

extension RendererColorFormat {
    var metalPixelFormat: MTLPixelFormat {
        switch self {
        case .automatic, .sdr:
            return .bgra8Unorm_srgb
        case .sdrLinear:
            return .bgra8Unorm
        case .extendedLinear:
            return .rgba16Float
        }
    }
}

extension RendererDepthStencilFormat {
    var metalPixelFormat: MTLPixelFormat {
        switch self {
        case .depth32Float:
            return .depth32Float
        case .depth32FloatStencil8:
            return .depth32Float_stencil8
        case .stencil8:
            return .stencil8
        }
    }
}

extension RenderConfiguration {
    var metalClearColor: MTLClearColor { clearColor.metalClearColor }
    var metalColorPixelFormat: MTLPixelFormat { colorFormat.metalPixelFormat }
}

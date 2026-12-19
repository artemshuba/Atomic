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

extension MeshDepthBias {
    /// Encodes this bias on `encoder`. The engine's depth test is `less`, so pulling toward the camera
    /// is a negative hardware offset; the clamp takes the sign of the net offset so it bounds the
    /// magnitude either way.
    func encode(on encoder: MTLRenderCommandEncoder) {
        let pullsTowardCamera = constant + slopeScale >= 0
        encoder.setDepthBias(-constant, slopeScale: -slopeScale, clamp: pullsTowardCamera ? -clamp : clamp)
    }
}

extension SceneBackground {
    /// What the colour target is cleared to under this background.
    func metalClearColor(rendererDefault: MTLClearColor) -> MTLClearColor {
        switch self {
        case .rendererDefault:
            return rendererDefault
        case .color(let color, let colorEncoding):
            return Self.opaqueClearColor(colorEncoding.decodeToLinear(color))
        case .proceduralSky(let sky):
            // The sky fullscreen pass overwrites every pixel, so this clear is only a fallback;
            // use the horizon tone so any uncovered pixel blends in.
            return Self.opaqueClearColor(sky.colorEncoding.decodeToLinear(sky.horizonColor))
        case .cubemap:
            // The skybox samples the environment cubemap over every pixel; this clear is only a fallback.
            return MTLClearColor(red: 0, green: 0, blue: 0, alpha: 1)
        }
    }

    private static func opaqueClearColor(_ linear: Vector3) -> MTLClearColor {
        MTLClearColor(red: Double(linear.x), green: Double(linear.y), blue: Double(linear.z), alpha: 1)
    }
}

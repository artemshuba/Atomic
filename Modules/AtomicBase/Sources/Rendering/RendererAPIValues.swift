import Foundation

/// Linear RGBA colour used by backend-neutral renderer contracts.
public struct LinearRGBA: Hashable, Sendable, Codable {
    public var red: Float
    public var green: Float
    public var blue: Float
    public var alpha: Float

    public init(red: Float, green: Float, blue: Float, alpha: Float = 1) {
        self.red = red
        self.green = green
        self.blue = blue
        self.alpha = alpha
    }
}

/// Presentation-oriented colour format preference.
///
/// Backends map these semantic choices to their native texture/swapchain formats. The portable API
/// deliberately does not expose channel ordering or a GPU API's format enum.
public enum RendererColorFormat: String, Hashable, Sendable, Codable, CaseIterable {
    /// Let the active backend and surface choose their normal display format.
    case automatic
    /// Standard-dynamic-range output with sRGB transfer semantics.
    case sdr
    /// Standard-dynamic-range output stored without an sRGB transfer function.
    case sdrLinear
    /// Extended-range linear floating-point output.
    case extendedLinear
}

/// Backend-neutral depth/stencil attachment format.
public enum RendererDepthStencilFormat: String, Hashable, Sendable, Codable, CaseIterable {
    case depth32Float
    case depth32FloatStencil8
    case stencil8
}

/// Stable identifier for one renderer backend implementation.
public struct RenderBackendID: RawRepresentable, Hashable, Sendable, Codable {
    public var rawValue: String

    public init(rawValue: String) {
        self.rawValue = rawValue
    }
}

/// Capabilities advertised once by a renderer backend.
public struct RendererCapabilities: Equatable, Sendable {
    public var supportedSampleCounts: Set<Int>
    public var supportsRayTracing: Bool
    public var supportsBindlessResources: Bool
    public var supportsMemorylessAttachments: Bool
    public var supportsAsyncCompute: Bool
    public var maximumTextureDimension2D: Int

    public init(
        supportedSampleCounts: Set<Int> = [1],
        supportsRayTracing: Bool = false,
        supportsBindlessResources: Bool = false,
        supportsMemorylessAttachments: Bool = false,
        supportsAsyncCompute: Bool = false,
        maximumTextureDimension2D: Int = 1
    ) {
        let sanitizedSampleCounts = Set(supportedSampleCounts.filter { $0 > 0 })
        self.supportedSampleCounts = sanitizedSampleCounts.isEmpty ? [1] : sanitizedSampleCounts
        self.supportsRayTracing = supportsRayTracing
        self.supportsBindlessResources = supportsBindlessResources
        self.supportsMemorylessAttachments = supportsMemorylessAttachments
        self.supportsAsyncCompute = supportsAsyncCompute
        self.maximumTextureDimension2D = max(1, maximumTextureDimension2D)
    }
}

/// Layout of a file-backed renderer environment.
///
/// The value is semantic: backends decide how to decode and upload the referenced asset without
/// exposing a native texture object to the host.
public enum RendererEnvironmentLayout: String, Hashable, Sendable, Codable, CaseIterable {
    /// Latitude/longitude 2D image, normally an HDR Radiance or OpenEXR asset.
    case equirectangular
    /// Six-face cubemap container or a backend-supported cubemap strip.
    case cubemap
}

/// Backend-neutral reference to an environment image and its prepared-IBL cache location.
public struct RendererEnvironmentReference: Hashable, Sendable, Codable {
    /// Source image owned by the host's asset pipeline.
    public var url: URL
    /// How the source image maps onto the environment.
    public var layout: RendererEnvironmentLayout
    /// Encoding used when the referenced source is not intrinsically linear HDR data.
    public var colorEncoding: ColorEncoding
    /// Optional directory for backend-generated irradiance and prefiltered reflection assets.
    public var cacheDirectory: URL?

    public init(
        url: URL,
        layout: RendererEnvironmentLayout = .equirectangular,
        colorEncoding: ColorEncoding = .linear,
        cacheDirectory: URL? = nil
    ) {
        self.url = url.standardizedFileURL
        self.layout = layout
        self.colorEncoding = colorEncoding
        self.cacheDirectory = cacheDirectory?.standardizedFileURL
    }
}

/// Opaque generational reference to a backend-owned presentation surface.
public struct RenderSurfaceHandle: Hashable, Sendable, Codable {
    public var backendID: RenderBackendID
    public var index: UInt32
    public var generation: UInt32

    public init(backendID: RenderBackendID, index: UInt32, generation: UInt32) {
        self.backendID = backendID
        self.index = index
        self.generation = generation
    }
}

/// Description of a renderer-owned offscreen target.
public struct RenderTargetDescriptor: Hashable, Sendable, Codable {
    public var width: Int
    public var height: Int
    public var sampleCount: Int
    public var colorFormat: RendererColorFormat
    public var depthStencilFormat: RendererDepthStencilFormat?

    public init(
        width: Int,
        height: Int,
        sampleCount: Int = 1,
        colorFormat: RendererColorFormat = .automatic,
        depthStencilFormat: RendererDepthStencilFormat? = .depth32Float
    ) {
        self.width = max(1, width)
        self.height = max(1, height)
        self.sampleCount = max(1, sampleCount)
        self.colorFormat = colorFormat
        self.depthStencilFormat = depthStencilFormat
    }
}

/// Backend-neutral destination selected for a frame.
public enum RenderFrameDestination: Hashable, Sendable, Codable {
    case surface(RenderSurfaceHandle)
    case offscreen(RenderTargetDescriptor)
}

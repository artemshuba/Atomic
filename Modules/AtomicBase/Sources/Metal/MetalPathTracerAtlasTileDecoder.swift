import Foundation
import Metal

/// Reads a generated 8-bit map's pixels for the path tracer's atlas on the GPU, at the extent the atlas plans for
/// it: from the texture the raster already made for it when there is one, else from one made here.
///
/// The CPU route it replaces read a bake's maps back from disk (the raster lets them go once they are on the GPU),
/// decoded block-compressed maps texel by texel and box-filtered them to the budget's extent. With a furnished
/// flat's 31 bakes that kept the path tracer's materials flat for seconds in Release and far longer in Debug.
/// Here the sampler decodes the blocks, a mip level stands in for the box filter, and nothing is read
/// from disk when the raster has drawn the material.
///
/// The bytes come back as the atlas's 8-bit pages store them: authored sRGB bytes for a colour map, data as it is,
/// with the asset's channel swizzle applied (the texture carries it).
final class MetalPathTracerAtlasTileDecoder: @unchecked Sendable {
    /// The kernel's `TileParameters`.
    private struct TileParameters {
        var width: UInt32
        var height: UInt32
        var level: Float
        /// 1 when the source decodes sRGB on sampling, so the kernel encodes the authored bytes back.
        var encodesSRGB: UInt32
    }

    /// Threads a side of a threadgroup.
    private static let threadgroupSide = 16

    private let device: MTLDevice
    private let queue: MTLCommandQueue
    private let pipeline: MTLComputePipelineState
    /// Makes a texture for a map the raster has not drawn.
    private let loader: TextureLoader

    /// A decoder on `device`, its kernel compiled now. Nil when it cannot be.
    init?(device: MTLDevice) {
        guard let queue = device.makeCommandQueue(),
              let library = try? device.makeLibrary(source: Self.source, options: nil),
              let function = library.makeFunction(name: "path_tracer_atlas_tile"),
              let pipeline = try? device.makeComputePipelineState(function: function) else { return nil }

        self.device = device
        self.queue = queue
        self.pipeline = pipeline
        self.loader = TextureLoader(device: device)
    }

    /// Whether `asset` takes this route: an in-memory map the atlas stores on an 8-bit page. Reads the shape only:
    /// `hasValidStorage` counts the bytes, which reads a let-go map back.
    static func decodes(_ asset: TextureAsset) -> Bool {
        asset.pixelFormat != .rgba16Float && asset.width > 0 && asset.height > 0
    }

    /// `asset` as tightly packed RGBA8 at `width × height`, which must be one of its texture's mip levels. Uses
    /// `residentTexture` (the raster's) when given, else makes a texture and lets the asset's bytes go again if they
    /// were let go before. Waits for the GPU. Nil when no level matches or the GPU work fails.
    func pixels(
        of asset: TextureAsset,
        colorEncoding: ColorEncoding,
        residentTexture: MTLTexture?,
        width: Int,
        height: Int
    ) -> [UInt8]? {
        guard Self.decodes(asset), width > 0, height > 0,
              let source = residentTexture ?? makeTexture(for: asset, colorEncoding: colorEncoding),
              let level = Self.level(of: source, width: width, height: height) else { return nil }

        let descriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .rgba8Unorm, width: width, height: height, mipmapped: false)
        descriptor.usage = [.shaderWrite]
        descriptor.storageMode = .shared
        guard let target = device.makeTexture(descriptor: descriptor),
              let commands = queue.makeCommandBuffer(),
              let encoder = commands.makeComputeCommandEncoder() else { return nil }

        var parameters = TileParameters(
            width: UInt32(width), height: UInt32(height), level: Float(level),
            encodesSRGB: Self.decodesSRGB(source.pixelFormat) ? 1 : 0)
        encoder.setComputePipelineState(pipeline)
        encoder.setTexture(source, index: 0)
        encoder.setTexture(target, index: 1)
        encoder.setBytes(&parameters, length: MemoryLayout<TileParameters>.stride, index: 0)
        encoder.dispatchThreads(
            MTLSize(width: width, height: height, depth: 1),
            threadsPerThreadgroup: MTLSize(width: Self.threadgroupSide, height: Self.threadgroupSide, depth: 1))
        encoder.endEncoding()
        commands.commit()
        commands.waitUntilCompleted()
        guard commands.status == .completed else { return nil }

        var bytes = [UInt8](repeating: 0, count: width * height * 4)
        bytes.withUnsafeMutableBytes { raw in
            target.getBytes(raw.baseAddress!, bytesPerRow: width * 4,
                            from: MTLRegionMake2D(0, 0, width, height), mipmapLevel: 0)
        }
        return bytes
    }

    // MARK: - Private

    private static func level(of texture: MTLTexture, width: Int, height: Int) -> Int? {
        (0..<texture.mipmapLevelCount).first {
            max(1, texture.width >> $0) == width && max(1, texture.height >> $0) == height
        }
    }

    private static func decodesSRGB(_ format: MTLPixelFormat) -> Bool {
        switch format {
        case .rgba8Unorm_srgb, .bc1_rgba_srgb, .bc2_rgba_srgb, .bc3_rgba_srgb: return true
        default: return false
        }
    }

    /// The texture the raster would make, with its mip chain. Reading the bytes may bring them back from their
    /// file; they go again afterwards when they had gone before, so the atlas leaves the memory as it found it.
    private func makeTexture(for asset: TextureAsset, colorEncoding: ColorEncoding) -> MTLTexture? {
        let wasResident = asset.areBytesResident
        let texture = loader.createTexture(from: asset, colorEncoding: colorEncoding)
        if !wasResident {
            asset.releaseBytesIfReloadable()
        }
        return texture
    }

    private static let source = """
    #include <metal_stdlib>
    using namespace metal;

    struct TileParameters {
        uint width;
        uint height;
        float level;
        uint encodesSRGB;
    };

    static float encode_srgb(float value) {
        value = saturate(value);
        return value <= 0.0031308 ? value * 12.92 : 1.055 * pow(value, 1.0 / 2.4) - 0.055;
    }

    kernel void path_tracer_atlas_tile(texture2d<float, access::sample> source [[texture(0)]],
                                       texture2d<float, access::write> target [[texture(1)]],
                                       constant TileParameters& parameters [[buffer(0)]],
                                       uint2 position [[thread_position_in_grid]]) {
        if (position.x >= parameters.width || position.y >= parameters.height) { return; }

        constexpr sampler texel(coord::normalized, filter::nearest, mip_filter::nearest, address::clamp_to_edge);
        float2 uv = (float2(position) + 0.5) / float2(parameters.width, parameters.height);
        float4 color = source.sample(texel, uv, level(parameters.level));
        if (parameters.encodesSRGB != 0) {
            color.rgb = float3(encode_srgb(color.r), encode_srgb(color.g), encode_srgb(color.b));
        }
        target.write(color, position);
    }
    """
}

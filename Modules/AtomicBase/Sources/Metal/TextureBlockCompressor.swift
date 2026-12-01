import Foundation
import Metal

/// Block-compresses RGBA8 and R8 textures for the GPU (BC1, BC4 and BC5) on the GPU, one thread a 4×4 block: the
/// inverse of ``TexturePixelDecoding``. A block-compressed texture takes a quarter (BC5) to an eighth (BC1, BC4) of
/// RGBA8's memory and is sampled as it is, so it also costs less bandwidth to draw.
///
/// - **BC1** fits each block's colours with a line through RGB: along their principal axis through the outermost
///   two, then refined by least squares for the indices that line gave (as stb_dxt and squish do). A block of one
///   colour takes the endpoints whose blend decodes nearest it.
/// - **BC4** spans each block's lowest and highest value with eight levels. **BC5** is two BC4 blocks, red then
///   green, for a normal map whose Z the renderer rebuilds.
///
/// Every level of the source's mip chain is encoded; a level smaller than a block repeats its edge texels. On the
/// CPU a debug build took minutes for a furnished flat's bakes, which only Developer Mode compresses.
public final class TextureBlockCompressor: @unchecked Sendable {
    /// Where one level lies in the source and goes in the output; the kernels' `LevelParameters`.
    private struct LevelParameters {
        var offset: UInt32
        var rowStride: UInt32
        var width: UInt32
        var height: UInt32
        /// Bytes a source texel: 4 for RGBA8, 1 for R8.
        var channels: UInt32
        var outputOffset: UInt32
        var blocksWide: UInt32
        var blocksHigh: UInt32

        init(_ asset: TextureAsset, level: Int, outputOffset: Int) {
            let width = asset.levelWidth(level), height = asset.levelHeight(level)
            offset = UInt32(asset.levelByteOffset(level))
            rowStride = UInt32(level == 0 ? asset.bytesPerRow : asset.pixelFormat.bytesPerRow(width: width))
            self.width = UInt32(width)
            self.height = UInt32(height)
            channels = UInt32(asset.pixelFormat.bytesPerPixel)
            self.outputOffset = UInt32(outputOffset)
            blocksWide = UInt32((width + 3) / 4)
            blocksHigh = UInt32((height + 3) / 4)
        }
    }

    /// The formats ``compress(_:to:)`` writes.
    public static let compressibleFormats: Set<TextureAssetPixelFormat> = [.bc1RGBA, .bc4R, .bc5RG]

    /// Threads a side of a threadgroup: 8×8 blocks.
    private static let threadgroupSide = 8

    private let device: MTLDevice
    private let queue: MTLCommandQueue
    private let pipelines: [TextureAssetPixelFormat: MTLComputePipelineState]
    /// BC1's endpoints for a channel of one value, by value: 5-bit pairs, then 6-bit pairs.
    private let solidEndpoints: MTLBuffer

    /// A compressor on `device`, its kernels compiled now. Nil when they cannot be.
    public init?(device: MTLDevice) {
        guard let queue = device.makeCommandQueue(),
              let library = try? device.makeLibrary(source: Self.source, options: nil) else { return nil }

        var pipelines: [TextureAssetPixelFormat: MTLComputePipelineState] = [:]
        for (format, name) in [(TextureAssetPixelFormat.bc1RGBA, "compress_bc1"), (.bc4R, "compress_bc4"),
                               (.bc5RG, "compress_bc5")] {
            guard let function = library.makeFunction(name: name),
                  let pipeline = try? device.makeComputePipelineState(function: function) else { return nil }
            pipelines[format] = pipeline
        }
        let table = Self.solidEndpointTable(bits: 5) + Self.solidEndpointTable(bits: 6)
        guard let solidEndpoints = device.makeBuffer(bytes: table, length: table.count, options: .storageModeShared)
        else { return nil }

        self.device = device
        self.queue = queue
        self.pipelines = pipelines
        self.solidEndpoints = solidEndpoints
    }

    /// `asset` compressed to `format`, every level it has: an RGBA8 colour map as BC1 (no alpha), a normal map's X
    /// and Y as BC5, one channel as BC4. Waits for the GPU. Nil unless `asset` is valid RGBA8 or R8 and `format` is
    /// one of ``compressibleFormats``.
    public func compress(_ asset: TextureAsset, to format: TextureAssetPixelFormat) -> TextureAsset? {
        guard let pipeline = pipelines[format],
              asset.pixelFormat == .rgba8Unorm || asset.pixelFormat == .r8Unorm, asset.hasValidStorage else {
            return nil
        }

        let output = TextureAsset(width: asset.width, height: asset.height, pixelFormat: format, bytes: [],
                                  mipmapLevelCount: asset.mipmapLevelCount)
        let source = asset.bytes
        guard let sourceBuffer = source.withUnsafeBytes({ bytes in
                  device.makeBuffer(bytes: bytes.baseAddress!, length: bytes.count, options: .storageModeShared)
              }),
              let outputBuffer = device.makeBuffer(length: output.requiredByteCount, options: .storageModeShared),
              let commands = queue.makeCommandBuffer(),
              let encoder = commands.makeComputeCommandEncoder() else { return nil }

        encoder.setComputePipelineState(pipeline)
        encoder.setBuffer(sourceBuffer, offset: 0, index: 0)
        encoder.setBuffer(outputBuffer, offset: 0, index: 1)
        encoder.setBuffer(solidEndpoints, offset: 0, index: 3)
        for level in 0..<asset.mipmapLevelCount {
            var parameters = LevelParameters(asset, level: level, outputOffset: output.levelByteOffset(level))
            encoder.setBytes(&parameters, length: MemoryLayout<LevelParameters>.stride, index: 2)
            encoder.dispatchThreads(
                MTLSize(width: Int(parameters.blocksWide), height: Int(parameters.blocksHigh), depth: 1),
                threadsPerThreadgroup: MTLSize(width: Self.threadgroupSide, height: Self.threadgroupSide, depth: 1))
        }
        encoder.endEncoding()
        commands.commit()
        commands.waitUntilCompleted()
        guard commands.status == .completed else { return nil }

        let bytes = [UInt8](UnsafeRawBufferPointer(start: outputBuffer.contents(), count: output.requiredByteCount))
        return TextureAsset(width: asset.width, height: asset.height, pixelFormat: format, bytes: bytes,
                            mipmapLevelCount: asset.mipmapLevelCount)
    }

    // MARK: - Tables

    /// For each 8-bit value, the endpoint pair `(a, b)` of `bits` bits whose blend `(2a + b) / 3`, as the decoder
    /// expands and rounds it, lies nearest: 256 pairs of bytes.
    private static func solidEndpointTable(bits: Int) -> [UInt8] {
        let maximum = (1 << bits) - 1
        let expanded = (0...maximum).map { bits == 5 ? $0 << 3 | $0 >> 2 : $0 << 2 | $0 >> 4 }
        var table: [UInt8] = []
        for value in 0..<256 {
            var best = (0, 0)
            var bestError = Int.max
            for a in 0...maximum {
                for b in 0...maximum {
                    let error = abs((2 * expanded[a] + expanded[b]) / 3 - value)
                    if error < bestError { bestError = error; best = (a, b) }
                }
            }
            table += [UInt8(best.0), UInt8(best.1)]
        }
        return table
    }

    // MARK: - Kernels

    private static let source = """
    #include <metal_stdlib>
    using namespace metal;

    struct LevelParameters {
        uint offset;
        uint rowStride;
        uint width;
        uint height;
        uint channels;
        uint outputOffset;
        uint blocksWide;
        uint blocksHigh;
    };

    // A texel's first three channels (a channel R8 lacks reads 0), clamped into the level.
    static float3 texel(device const uchar *source, constant LevelParameters &level, uint x, uint y) {
        uint index = level.offset + min(y, level.height - 1) * level.rowStride + min(x, level.width - 1) * level.channels;
        return level.channels == 1 ? float3(source[index], 0, 0)
                                   : float3(source[index], source[index + 1], source[index + 2]);
    }

    static void writeBytes(device uchar *output, uint start, uint value, uint count) {
        for (uint byte = 0; byte < count; byte++) { output[start + byte] = uchar((value >> (8 * byte)) & 0xFF); }
    }

    // MARK: BC1

    static ushort pack565(float3 colour) {
        uint r = uint(clamp(colour.r / 255.0 * 31.0 + 0.5, 0.0, 31.0));
        uint g = uint(clamp(colour.g / 255.0 * 63.0 + 0.5, 0.0, 63.0));
        uint b = uint(clamp(colour.b / 255.0 * 31.0 + 0.5, 0.0, 31.0));
        return ushort(r << 11 | g << 5 | b);
    }

    static int3 expand565(ushort value) {
        int r = (value >> 11) & 31, g = (value >> 5) & 63, b = value & 31;
        return int3(r << 3 | r >> 2, g << 2 | g >> 4, b << 3 | b >> 2);
    }

    struct BC1Fit {
        ushort colour0;
        ushort colour1;
        uint indices;
        float error;
    };

    // Quantizes the endpoints, orders them for four-colour mode, and gives each texel the nearest of the colours
    // the block decodes to. Equal endpoints decode in three-colour mode, where index 3 is black: index 0 for all.
    static BC1Fit evaluateBC1(thread const float3 *texels, float3 first, float3 second) {
        ushort colour0 = pack565(first), colour1 = pack565(second);
        if (colour0 < colour1) { ushort swapped = colour0; colour0 = colour1; colour1 = swapped; }
        int3 decoded0 = expand565(colour0), decoded1 = expand565(colour1);
        float3 palette[4] = { float3(decoded0), float3(decoded1), float3((2 * decoded0 + decoded1) / 3),
                              float3((decoded0 + 2 * decoded1) / 3) };
        uint count = colour0 == colour1 ? 1 : 4;

        BC1Fit fit = { colour0, colour1, 0, 0 };
        for (uint i = 0; i < 16; i++) {
            uint nearest = 0;
            float nearestDistance = INFINITY;
            for (uint index = 0; index < count; index++) {
                float3 difference = texels[i] - palette[index];
                float distance = dot(difference, difference);
                if (distance < nearestDistance) { nearestDistance = distance; nearest = index; }
            }
            fit.indices |= nearest << (2 * i);
            fit.error += nearestDistance;
        }
        return fit;
    }

    // The endpoints that best fit the block for its indices, each texel a blend of the two by its index's weight
    // (1, 0, 2/3, 1/3), solved by least squares. False when the indices do not pin both down.
    static bool leastSquaresEndpoints(thread const float3 *texels, uint indices, thread float3 &first,
                                      thread float3 &second) {
        const float weights[4] = { 1.0, 0.0, 2.0 / 3.0, 1.0 / 3.0 };
        float aa = 0, bb = 0, ab = 0;
        float3 ax = 0, bx = 0;
        for (uint i = 0; i < 16; i++) {
            float a = weights[(indices >> (2 * i)) & 3], b = 1 - a;
            aa += a * a; bb += b * b; ab += a * b;
            ax += a * texels[i]; bx += b * texels[i];
        }
        float determinant = aa * bb - ab * ab;
        if (abs(determinant) < 1e-6) { return false; }
        first = clamp((ax * bb - bx * ab) / determinant, 0.0, 255.0);
        second = clamp((bx * aa - ax * ab) / determinant, 0.0, 255.0);
        return true;
    }

    // The direction the block's colours spread most along: power iterations on their covariance, from their
    // bounding diagonal, which is close to it and never orthogonal.
    static float3 principalAxis(thread const float3 *texels) {
        float3 mean = 0, low = texels[0], high = texels[0];
        for (uint i = 0; i < 16; i++) { mean += texels[i]; low = min(low, texels[i]); high = max(high, texels[i]); }
        mean /= 16;
        float3x3 covariance = float3x3(0);
        for (uint i = 0; i < 16; i++) {
            float3 d = texels[i] - mean;
            covariance += float3x3(d * d.x, d * d.y, d * d.z);
        }
        float3 axis = high - low;
        for (uint iteration = 0; iteration < 4; iteration++) {
            float3 next = covariance * axis;
            float length = max(abs(next.x), max(abs(next.y), abs(next.z)));
            if (length < 1e-6) { break; }
            axis = next / length;
        }
        return axis;
    }

    kernel void compress_bc1(device const uchar *source [[buffer(0)]],
                             device uchar *output [[buffer(1)]],
                             constant LevelParameters &level [[buffer(2)]],
                             constant uchar2 *solid [[buffer(3)]],
                             uint2 block [[thread_position_in_grid]]) {
        if (block.x >= level.blocksWide || block.y >= level.blocksHigh) { return; }
        float3 texels[16];
        bool isSolid = true;
        for (uint i = 0; i < 16; i++) {
            texels[i] = texel(source, level, block.x * 4 + i % 4, block.y * 4 + i / 4);
            isSolid = isSolid && all(texels[i] == texels[0]);
        }
        uint start = level.outputOffset + (block.y * level.blocksWide + block.x) * 8;

        if (isSolid) {
            // Index 2 is two thirds of colour 0; swapped, that blend is index 3; equal, every index is the colour.
            uchar2 r = solid[uint(texels[0].r)], g = solid[256 + uint(texels[0].g)], b = solid[uint(texels[0].b)];
            ushort colour0 = ushort(r.x) << 11 | ushort(g.x) << 5 | ushort(b.x);
            ushort colour1 = ushort(r.y) << 11 | ushort(g.y) << 5 | ushort(b.y);
            uint index = 2;
            if (colour0 < colour1) { ushort swapped = colour0; colour0 = colour1; colour1 = swapped; index = 3; }
            else if (colour0 == colour1) { index = 0; }
            uint indices = 0;
            for (uint i = 0; i < 16; i++) { indices |= index << (2 * i); }
            writeBytes(output, start, uint(colour0) | uint(colour1) << 16, 4);
            writeBytes(output, start + 4, indices, 4);
            return;
        }

        // The texels furthest along the axis either way are the line's first endpoints.
        float3 axis = principalAxis(texels);
        float lowest = INFINITY, highest = -INFINITY;
        uint low = 0, high = 0;
        for (uint i = 0; i < 16; i++) {
            float along = dot(texels[i], axis);
            if (along < lowest) { lowest = along; low = i; }
            if (along > highest) { highest = along; high = i; }
        }
        BC1Fit best = evaluateBC1(texels, texels[high], texels[low]);
        for (uint refinement = 0; refinement < 2; refinement++) {
            float3 first, second;
            if (!leastSquaresEndpoints(texels, best.indices, first, second)) { break; }
            BC1Fit candidate = evaluateBC1(texels, first, second);
            if (candidate.error >= best.error) { break; }
            best = candidate;
        }
        writeBytes(output, start, uint(best.colour0) | uint(best.colour1) << 16, 4);
        writeBytes(output, start + 4, best.indices, 4);
    }

    // MARK: BC4 and BC5

    // Eight levels from the block's highest value down to its lowest, each texel at its nearest. Equal endpoints
    // decode in six-level mode, where index 0 is the value.
    static void writeBC4(thread const float *values, device uchar *output, uint start) {
        float lowest = values[0], highest = values[0];
        for (uint i = 0; i < 16; i++) { lowest = min(lowest, values[i]); highest = max(highest, values[i]); }
        int high = int(highest), low = int(lowest);
        output[start] = uchar(high);
        output[start + 1] = uchar(low);

        ulong bits = 0;
        if (high > low) {
            float levels[8];
            levels[0] = high;
            levels[1] = low;
            for (int index = 2; index < 8; index++) { levels[index] = float(((8 - index) * high + (index - 1) * low) / 7); }
            for (uint i = 0; i < 16; i++) {
                uint nearest = 0;
                float nearestDistance = INFINITY;
                for (uint index = 0; index < 8; index++) {
                    float distance = abs(values[i] - levels[index]);
                    if (distance < nearestDistance) { nearestDistance = distance; nearest = index; }
                }
                bits |= ulong(nearest) << (3 * i);
            }
        }
        for (uint byte = 0; byte < 6; byte++) { output[start + 2 + byte] = uchar((bits >> (8 * byte)) & 0xFF); }
    }

    static void readChannel(device const uchar *source, constant LevelParameters &level, uint2 block, uint channel,
                            thread float *values) {
        for (uint i = 0; i < 16; i++) { values[i] = texel(source, level, block.x * 4 + i % 4, block.y * 4 + i / 4)[channel]; }
    }

    kernel void compress_bc4(device const uchar *source [[buffer(0)]],
                             device uchar *output [[buffer(1)]],
                             constant LevelParameters &level [[buffer(2)]],
                             uint2 block [[thread_position_in_grid]]) {
        if (block.x >= level.blocksWide || block.y >= level.blocksHigh) { return; }
        float values[16];
        readChannel(source, level, block, 0, values);
        writeBC4(values, output, level.outputOffset + (block.y * level.blocksWide + block.x) * 8);
    }

    kernel void compress_bc5(device const uchar *source [[buffer(0)]],
                             device uchar *output [[buffer(1)]],
                             constant LevelParameters &level [[buffer(2)]],
                             uint2 block [[thread_position_in_grid]]) {
        if (block.x >= level.blocksWide || block.y >= level.blocksHigh) { return; }
        uint start = level.outputOffset + (block.y * level.blocksWide + block.x) * 16;
        float values[16];
        readChannel(source, level, block, 0, values);
        writeBC4(values, output, start);
        readChannel(source, level, block, 1, values);
        writeBC4(values, output, start + 8);
    }
    """
}

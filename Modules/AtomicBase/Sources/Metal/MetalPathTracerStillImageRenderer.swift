import Foundation
import Metal

@MainActor
final class MetalPathTracerStillImageRenderer {
    private let device: MTLDevice
    private let queue: MTLCommandQueue

    init(device: MTLDevice, queue: MTLCommandQueue) {
        self.device = device
        self.queue = queue
    }

    func renderImage(
        snapshot: SceneRenderSnapshot,
        backend: RayTracingBackend,
        targetWidth: Int,
        targetHeight: Int,
        supersampleFactor: Int,
        exposure: Float,
        toneMappingMode: RendererToneMappingMode,
        qualitySettings: RendererPathTracerSettings,
        library: MTLLibrary,
        resourceCache: MetalResourceCache
    ) -> RenderedImage? {
        let factor = max(1, min(supersampleFactor, 4))
        let renderWidth = max(1, targetWidth) * factor
        let renderHeight = max(1, targetHeight) * factor
        guard let commandBuffer = queue.makeCommandBuffer() else {
            return nil
        }

        let pass = MetalPathTracerPass(
            device: device,
            maximumDimension: max(renderWidth, renderHeight),
            frameSlotCount: 1,
            qualitySettings: qualitySettings,
            buildsMaterialTextureAtlasSynchronously: true
        )
        do {
            try pass.configure(library: library)
        } catch {
            return nil
        }

        var stats = RendererStats()
        func renderComputeFrame() -> MetalPathTracerFrame? {
            pass.render(
                snapshot: snapshot,
                requestedWidth: renderWidth,
                requestedHeight: renderHeight,
                exposure: exposure,
                toneMappingMode: toneMappingMode,
                frameSlot: 0,
                commandBuffer: commandBuffer,
                resourceCache: resourceCache,
                stats: &stats
            )
        }

        func renderHardwareFrame() -> MetalPathTracerFrame? {
            let builder = MetalRTAccelerationStructureBuilder(device: device)
            guard builder.isSupported else { return nil }
            guard let accelerationFrame = builder.makeFrame(snapshot: snapshot, commandBuffer: commandBuffer) else {
                return nil
            }
            return pass.renderMetalRT(
                snapshot: snapshot,
                requestedWidth: renderWidth,
                requestedHeight: renderHeight,
                exposure: exposure,
                toneMappingMode: toneMappingMode,
                frameSlot: 0,
                commandBuffer: commandBuffer,
                resourceCache: resourceCache,
                accelerationFrame: accelerationFrame,
                stats: &stats
            )
        }

        let frame: MetalPathTracerFrame?
        switch backend {
        case .automatic:
            frame = renderHardwareFrame() ?? renderComputeFrame()
        case .compute:
            frame = renderComputeFrame()
        case .hardware:
            frame = renderHardwareFrame() ?? renderComputeFrame()
        }

        guard let frame,
              let readbackBuffer = makeReadbackBuffer(for: frame.texture) else {
            return nil
        }
        encodeReadback(from: frame.texture, into: readbackBuffer, commandBuffer: commandBuffer)
        commandBuffer.commit()
        commandBuffer.waitUntilCompleted()
        guard commandBuffer.status == .completed, commandBuffer.error == nil else {
            return nil
        }

        let supersampled = readRGBA16FloatImage(
            from: readbackBuffer,
            width: frame.width,
            height: frame.height
        )
        guard factor > 1 else {
            return supersampled
        }
        return Self.downsampleRGBA8(supersampled, width: targetWidth, height: targetHeight, factor: factor)
    }

    private func makeReadbackBuffer(for texture: MTLTexture) -> MTLBuffer? {
        guard texture.pixelFormat == .rgba16Float else {
            return nil
        }
        let bytesPerRow = texture.width * 4 * MemoryLayout<Float16>.stride
        return device.makeBuffer(length: bytesPerRow * texture.height, options: .storageModeShared)
    }

    private func encodeReadback(from texture: MTLTexture, into buffer: MTLBuffer, commandBuffer: MTLCommandBuffer) {
        let bytesPerRow = texture.width * 4 * MemoryLayout<Float16>.stride
        let blitEncoder = commandBuffer.makeBlitCommandEncoder()
        blitEncoder?.copy(
            from: texture,
            sourceSlice: 0,
            sourceLevel: 0,
            sourceOrigin: MTLOrigin(x: 0, y: 0, z: 0),
            sourceSize: MTLSize(width: texture.width, height: texture.height, depth: 1),
            to: buffer,
            destinationOffset: 0,
            destinationBytesPerRow: bytesPerRow,
            destinationBytesPerImage: bytesPerRow * texture.height
        )
        blitEncoder?.endEncoding()
    }

    private func readRGBA16FloatImage(from buffer: MTLBuffer, width: Int, height: Int) -> RenderedImage {
        let pixelCount = width * height
        let components = buffer.contents().bindMemory(to: Float16.self, capacity: pixelCount * 4)
        var pixels = [UInt8](repeating: 255, count: pixelCount * 4)
        for index in 0..<pixelCount {
            let source = index * 4
            let target = index * 4
            pixels[target] = Self.encodeSRGB(Float(components[source]))
            pixels[target + 1] = Self.encodeSRGB(Float(components[source + 1]))
            pixels[target + 2] = Self.encodeSRGB(Float(components[source + 2]))
            pixels[target + 3] = UInt8(min(max((Float(components[source + 3]) * 255).rounded(), 0), 255))
        }
        return RenderedImage(width: width, height: height, rgba8Pixels: pixels)
    }

    private static func encodeSRGB(_ linear: Float) -> UInt8 {
        let clamped = min(max(linear, 0), 1)
        let value: Float
        if clamped <= 0.0031308 {
            value = clamped * 12.92
        } else {
            value = 1.055 * pow(clamped, 1 / 2.4) - 0.055
        }
        return UInt8(min(max((value * 255).rounded(), 0), 255))
    }

    private static func downsampleRGBA8(_ image: RenderedImage, width: Int, height: Int, factor: Int) -> RenderedImage {
        guard factor > 1 else {
            return image
        }

        var pixels = [UInt8](repeating: 255, count: width * height * 4)
        for y in 0..<height {
            for x in 0..<width {
                var red = 0
                var green = 0
                var blue = 0
                var alpha = 0
                for sampleY in 0..<factor {
                    for sampleX in 0..<factor {
                        let sourceX = x * factor + sampleX
                        let sourceY = y * factor + sampleY
                        let sourceIndex = (sourceY * image.width + sourceX) * 4
                        red += Int(image.rgba8Pixels[sourceIndex])
                        green += Int(image.rgba8Pixels[sourceIndex + 1])
                        blue += Int(image.rgba8Pixels[sourceIndex + 2])
                        alpha += Int(image.rgba8Pixels[sourceIndex + 3])
                    }
                }

                let sampleCount = factor * factor
                let targetIndex = (y * width + x) * 4
                pixels[targetIndex] = UInt8(red / sampleCount)
                pixels[targetIndex + 1] = UInt8(green / sampleCount)
                pixels[targetIndex + 2] = UInt8(blue / sampleCount)
                pixels[targetIndex + 3] = UInt8(alpha / sampleCount)
            }
        }

        return RenderedImage(width: width, height: height, rgba8Pixels: pixels)
    }
}

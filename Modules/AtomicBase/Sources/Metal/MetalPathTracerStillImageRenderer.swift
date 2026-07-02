import Foundation
import Metal
import QuartzCore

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

        // Hardware MetalRT when the backend allows it and the device supports it; the acceleration
        // structure is built once (first submission) and reused for every sample. A hardware refusal
        // before the first accumulated sample falls back to the compute kernel, matching the live
        // preview's backend resolution.
        let builder = backend == .compute ? nil : MetalRTAccelerationStructureBuilder(device: device)
        var usesHardware = builder?.isSupported == true
        var accelerationFrame: MetalRTAccelerationStructureFrame?

        // Progressive accumulation to the sampling budget — one sample per command buffer, the same
        // cadence the live preview uses (`MetalPathTracerPass` accumulates across submissions). The
        // still previously encoded exactly one sample and ignored the budget, which left
        // `.fixedSamples`/`.convergeTo` stills at 1 spp noise. The cap bounds `.timeBudget` runs.
        var stats = RendererStats()
        var frame: MetalPathTracerFrame?
        var convergenceStartedAt: CFTimeInterval?
        let safetySampleCap = 4096
        while stats.pathTracerSampleCount < safetySampleCap {
            guard let commandBuffer = queue.makeCommandBuffer() else {
                return nil
            }
            if usesHardware, accelerationFrame == nil {
                accelerationFrame = builder?.makeFrame(snapshot: snapshot, commandBuffer: commandBuffer)
                if accelerationFrame == nil {
                    usesHardware = false
                }
            }
            let rendered: MetalPathTracerFrame?
            if usesHardware, let accelerationFrame {
                rendered = pass.renderMetalRT(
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
            } else {
                rendered = pass.render(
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
            guard let rendered else {
                if usesHardware, frame == nil {
                    // Hardware refused before any sample accumulated — drop the uncommitted buffer
                    // and retry the loop on the compute kernel.
                    usesHardware = false
                    accelerationFrame = nil
                    continue
                }
                return nil
            }
            commandBuffer.commit()
            commandBuffer.waitUntilCompleted()
            guard commandBuffer.status == .completed, commandBuffer.error == nil else {
                return nil
            }
            frame = rendered
            // Convergence clock starts after the first sample lands, mirroring the live path's
            // `pathTracerConvergenceStartedAt` semantics for `.timeBudget`.
            let elapsedMilliseconds = convergenceStartedAt.map { (CACurrentMediaTime() - $0) * 1000 }
            if convergenceStartedAt == nil {
                convergenceStartedAt = CACurrentMediaTime()
            }
            guard qualitySettings.samplingBudget.wantsMoreSamples(
                sampleCount: stats.pathTracerSampleCount,
                convergenceElapsedMilliseconds: elapsedMilliseconds
            ) else {
                break
            }
        }

        guard let frame,
              let readbackBuffer = makeReadbackBuffer(for: frame.texture),
              let readbackCommandBuffer = queue.makeCommandBuffer() else {
            return nil
        }
        encodeReadback(from: frame.texture, into: readbackBuffer, commandBuffer: readbackCommandBuffer)
        readbackCommandBuffer.commit()
        readbackCommandBuffer.waitUntilCompleted()
        guard readbackCommandBuffer.status == .completed, readbackCommandBuffer.error == nil else {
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

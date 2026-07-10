import Foundation
import Metal

/// Raster velocity / motion-vector pass.
///
/// Re-draws opaque scene geometry into an `rg16Float` motion target — screen-space pixel delta
/// current→previous (`prevPixel - curPixel`, y-down), the same encoding as the path tracer's
/// motion AOV and the MetalFX convention — with its own single-sample depth buffer, independent
/// of the multisampled forward pass (the SSR G-buffer prepass structure). The motion target is
/// shared temporal infrastructure: TAA reprojection consumes it now; SSGI/SSR history
/// stabilization consume it in later R-lane slices.
///
/// Motion sources:
/// - **Camera reprojection everywhere:** the pass tracks the previous frame's view-projection and
///   projects each fragment through both matrices. Callers must supply the **jitter-free**
///   view-projection (TAA jitters the projection it renders color with, but motion vectors stay
///   jitter-free — the PT/MetalFX convention, test-locked on the PT side).
/// - **Per-object motion for rigid movers:** previous world transforms are tracked by stable
///   ``RendererObjectID`` via the shared ``ObjectMotionTracker`` policy (one policy for the PT
///   AOV and this pass). New objects and deformers fall back to
///   camera-only motion; TAA's disocclusion/clamp rejects their stale history.
///
/// Pixels no geometry covers keep the clear value `(0, 0)` — background/sky is treated as static.
///
/// Encoded only while a temporal consumer (TAA) is active, so a build with TAA off encodes
/// nothing and stays byte-identical. Targets are renderer-owned render targets, **not uploads** —
/// the static-scene zero-upload assertions (`LiveRenderPathSmokeTests`) are unaffected.
///
/// - Important: Rendering and tracking are nonisolated so the render worker can own the encode;
///   callers must serialize access (single in-flight frame, like the other raster passes). Call
///   ``encode(items:viewProjection:resourceCache:hiZCulledObjectIDs:commandBuffer:stats:)``
///   exactly once per rendered live frame while active — it advances the per-object tracking.
final class MetalVelocityPass: @unchecked Sendable {
    /// Motion target format: `rg` = screen-space pixel delta current→previous.
    static let motionPixelFormat: MTLPixelFormat = .rg16Float
    /// Private depth buffer format for the velocity re-draw.
    static let depthPixelFormat: MTLPixelFormat = .depth32Float

    private let device: MTLDevice
    private var pipeline: MTLRenderPipelineState?
    private var depthState: MTLDepthStencilState?
    /// The motion target written by the last ``encode`` (valid after a successful encode).
    private(set) var motionTexture: MTLTexture?
    /// The velocity re-draw's depth (valid after a successful encode). TAA samples it for
    /// closest-depth velocity dilation.
    private(set) var depthTexture: MTLTexture?
    private var motionTracker = ObjectMotionTracker()
    private let motionFlagLock = NSLock()
    private var hadObjectMotionStorage = false
    /// Previous frame's (jitter-free) view-projection; `nil` until the first encoded frame — the
    /// first frame reprojects with the current matrix, i.e. zero camera motion.
    private var previousViewProjection: Matrix4x4?

    init(device: MTLDevice) {
        self.device = device
    }

    /// Whether the pipeline is ready (set once the shader library is configured).
    var isReady: Bool { pipeline != nil }

    @MainActor
    func configure(library: MTLLibrary) throws {
        pipeline = try MetalPipelineFactory.makeVelocityPipelineState(device: device, library: library)
        let depthDescriptor = MTLDepthStencilDescriptor()
        depthDescriptor.depthCompareFunction = .less
        depthDescriptor.isDepthWriteEnabled = true
        depthState = device.makeDepthStencilState(descriptor: depthDescriptor)
    }

    /// Releases targets and drops all temporal tracking.
    func reset() {
        motionTexture = nil
        depthTexture = nil
        invalidateHistory()
    }

    /// Drops temporal tracking (previous object transforms + previous view-projection) without
    /// releasing targets: the next frame reprojects onto itself (zero motion). Call on content
    /// discontinuities that invalidate temporal history (scene swap, camera teleport, resize).
    func invalidateHistory() {
        motionTracker.reset()
        previousViewProjection = nil
        motionFlagLock.lock()
        hadObjectMotionStorage = false
        motionFlagLock.unlock()
    }

    /// Whether the last encoded frame carried any per-object motion (a tracked rigid mover).
    /// The renderer's TAA settle logic reads this on the main actor one frame later to keep the
    /// on-demand viewport awake while movers leave unconverged history; the lock covers the
    /// worker-write/main-read handoff (frames are already serialized one-in-flight).
    var hadObjectMotionLastEncode: Bool {
        motionFlagLock.lock()
        defer { motionFlagLock.unlock() }
        return hadObjectMotionStorage
    }

    /// Ensures the motion + depth targets exist at `width`×`height`. Returns `nil` on allocation
    /// failure or a degenerate size.
    func targets(width: Int, height: Int) -> (motion: MTLTexture, depth: MTLTexture)? {
        guard width > 0, height > 0 else { return nil }
        if let motion = motionTexture, let depth = depthTexture,
           motion.width == width, motion.height == height {
            return (motion, depth)
        }

        let motionDescriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: Self.motionPixelFormat, width: width, height: height, mipmapped: false)
        motionDescriptor.storageMode = .private
        motionDescriptor.usage = [.renderTarget, .shaderRead]

        let depthDescriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: Self.depthPixelFormat, width: width, height: height, mipmapped: false)
        depthDescriptor.storageMode = .private
        // `.shaderRead` so TAA disocclusion can compare against the velocity-pass depth.
        depthDescriptor.usage = [.renderTarget, .shaderRead]

        guard let motion = device.makeTexture(descriptor: motionDescriptor),
              let depth = device.makeTexture(descriptor: depthDescriptor) else {
            motionTexture = nil
            depthTexture = nil
            return nil
        }
        motion.label = "Velocity Motion"
        depth.label = "Velocity Depth"
        motionTexture = motion
        depthTexture = depth
        return (motion, depth)
    }

    /// Encodes the velocity re-draw for one frame and advances the per-object motion tracking.
    ///
    /// - Parameters:
    ///   - items: The **opaque** items to draw (the caller applies the same layer/transparency
    ///     split as the forward pass; transparent surfaces carry no meaningful single-layer motion).
    ///   - viewProjection: This frame's **jitter-free** view-projection (see the type docs).
    ///   - width:/height: Motion target size in pixels (the render — not drawable — resolution).
    ///   - resourceCache: Mesh buffer cache shared with the forward pass (read-only here; the
    ///     buffers were uploaded for the forward draw, so this pass never uploads).
    ///   - hiZCulledObjectIDs: Objects Hi-Z visibility culled this frame (skipped, matching forward).
    ///   - commandBuffer: The live frame's command buffer.
    ///   - stats: Frame stats (draw calls accumulate).
    /// - Returns: `true` if the pass encoded (targets + pipeline ready), `false` otherwise.
    @discardableResult
    func encode(
        items: [RasterRenderItemHot],
        viewProjection: Matrix4x4,
        width: Int,
        height: Int,
        resourceCache: MetalResourceCache,
        hiZCulledObjectIDs: Set<UInt64>? = nil,
        commandBuffer: MTLCommandBuffer,
        stats: inout RendererStats
    ) -> Bool {
        guard let pipeline, let depthState,
              let targets = targets(width: width, height: height) else {
            return false
        }

        // Advance tracking first so the policy sees every frame exactly once, then resolve the
        // matrices this frame reprojects with.
        let deltas = motionTracker.advanceAndComputeDeltas(itemCount: items.count) { index in
            let item = items[index]
            return ObjectMotionTracker.Item(
                objectID: item.objectID,
                worldMatrix: item.worldMatrix,
                meshContentVersion: item.mesh.contentVersion
            )
        }
        let previous = previousViewProjection ?? viewProjection
        previousViewProjection = viewProjection
        motionFlagLock.lock()
        hadObjectMotionStorage = !deltas.isEmpty
        motionFlagLock.unlock()

        let descriptor = MTLRenderPassDescriptor()
        descriptor.colorAttachments[0].texture = targets.motion
        descriptor.colorAttachments[0].loadAction = .clear
        descriptor.colorAttachments[0].storeAction = .store
        descriptor.colorAttachments[0].clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 0)
        descriptor.depthAttachment.texture = targets.depth
        descriptor.depthAttachment.loadAction = .clear
        descriptor.depthAttachment.clearDepth = 1
        descriptor.depthAttachment.storeAction = .store

        guard let encoder = commandBuffer.makeRenderCommandEncoder(descriptor: descriptor) else {
            return false
        }
        encoder.label = "Velocity"
        encoder.setRenderPipelineState(pipeline)
        encoder.setDepthStencilState(depthState)
        encoder.setFrontFacing(.counterClockwise) // engine-wide winding (matches the forward pass)

        var frameUniforms = GPUVelocityFrameUniforms(
            viewProj: viewProjection.metalSIMD,
            prevViewProj: previous.metalSIMD,
            viewport: SIMD4<Float>(Float(width), Float(height), 0, 0)
        )
        encoder.setVertexBytes(&frameUniforms, length: MemoryLayout<GPUVelocityFrameUniforms>.stride, index: 1)
        encoder.setFragmentBytes(&frameUniforms, length: MemoryLayout<GPUVelocityFrameUniforms>.stride, index: 1)

        var encodedCullMode: MTLCullMode?
        for (index, item) in items.enumerated() {
            if let hiZCulledObjectIDs, hiZCulledObjectIDs.contains(item.visibilityObjectID) { continue }
            guard item.vertexCount > 0,
                  let buffers = resourceCache.cachedBuffers(for: item.mesh) else { continue }

            let cullMode = MetalMaterialBinder.metalCullMode(for: item.cullMode)
            if cullMode != encodedCullMode {
                encoder.setCullMode(cullMode)
                encodedCullMode = cullMode
            }
            // prevModel = delta * model reconstructs the previous world transform for tracked
            // rigid movers; everything else reprojects with its current transform (camera-only).
            let model = item.worldMatrix
            let prevModel = deltas[index].map { $0 * model } ?? model
            var drawUniforms = GPUVelocityDrawUniforms(
                model: model.metalSIMD,
                prevModel: prevModel.metalSIMD
            )
            encoder.setVertexBytes(&drawUniforms, length: MemoryLayout<GPUVelocityDrawUniforms>.stride, index: 2)
            encoder.setVertexBuffer(buffers.vertexBuffer, offset: 0, index: 0)
            if let indexBuffer = buffers.indexBuffer {
                encoder.drawIndexedPrimitives(
                    type: .triangle, indexCount: buffers.indexCount, indexType: .uint32,
                    indexBuffer: indexBuffer, indexBufferOffset: 0)
            } else {
                encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: buffers.vertexCount)
            }
            stats.drawCallCount += 1
        }
        encoder.endEncoding()
        return true
    }
}

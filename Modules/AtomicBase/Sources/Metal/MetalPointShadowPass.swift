import Foundation
import Metal
import simd

/// Cube shadow maps for shadow-casting point lights. For each light, the scene's normalized
/// distance-from-light is rasterized into the 6 faces of one slice of an r32Float cube array; the
/// forward pass samples it along the fragment→light direction (see `sample_point_shadow`).
///
/// Snapshot-backed rendering is nonisolated for the render worker migration. The pass mutates
/// Metal resources and static-shadow cache state, so callers must serialize access through the
/// renderer's render pipeline.
final class MetalPointShadowPass: @unchecked Sendable {
    /// A resolved shadow-casting point light: where it is, which cube-array slice it owns, a stable
    /// identity (its source node) used to detect when a slice still holds the same light's shadow, and
    /// the radius of its bulb, which keeps casters right round the bulb out of the map.
    struct Light {
        var position: Vector3
        var range: Float
        var slice: Int
        var id: ObjectIdentifier?
        var sourceRadius: Float = 0
    }

    /// Nearest a caster is drawn into a cube face, metres, whatever the bulb.
    static let minimumNearClip: Float = 0.05
    /// Nearest a caster is drawn into a cube face, in the bulb's radii. A caster this close to a bulb is
    /// lit round its sides by the bulb and casts no umbra, only a faint wide dimming: a lamp's holder,
    /// about 2.6 radii under its bulb, drew a hard disk a metre wide on the floor. Left out, it costs
    /// nothing per pixel, where softening every pixel's lookup by the bulb's size cost several times the
    /// whole frame.
    static let nearClipRadii: Float = 3

    /// How near a light's casters are drawn into its cube, metres.
    static func nearClip(sourceRadius: Float) -> Float {
        max(minimumNearClip, sourceRadius * nearClipRadii)
    }

    /// Maximum simultaneous point-light shadows (one cube-array slice each) — the configured
    /// budget, fixed at init because the cube array is allocated at this size. See
    /// ``RendererShadowSettings/maxPointShadowLights-swift.property`` for configuration and
    /// oversubscription behavior.
    let maxLights: Int

    /// When true, a light's 6 cube faces are re-rendered only when its identity, position, range, or the
    /// shadow-caster set changed since the slice was last drawn (static lights then cost nothing).
    var cacheStaticShadows = false
    private var sliceContent: [SliceContent?]

    /// What a cube-array slice currently holds, for the static-shadow cache.
    private struct SliceContent: Equatable {
        var id: ObjectIdentifier?
        var position: Vector3
        var range: Float
        var sourceRadius: Float
        var generation: UInt64
    }

    private let device: MTLDevice
    private let cubeSize: Int
    /// Cube face resolution, for host shadow diagnostics.
    var cubeResolution: Int { cubeSize }
    private var pipeline: MTLRenderPipelineState?
    /// Alpha-tested variant used only for masked casters.
    private var cutoutPipeline: MTLRenderPipelineState?
    private var depthState: MTLDepthStencilState?
    private var depthTexture: MTLTexture?
    private(set) var cubeArray: MTLTexture?

    init(device: MTLDevice, cubeSize: Int = 1024, maxLights: Int = RendererShadowSettings.maxPointShadowLights) {
        self.device = device
        self.cubeSize = cubeSize
        self.maxLights = max(1, maxLights)
        self.sliceContent = [SliceContent?](repeating: nil, count: self.maxLights)
    }

    /// A failed command cannot seed static-shadow reuse on the next successful frame.
    func invalidateCachedContents() {
        for index in sliceContent.indices { sliceContent[index] = nil }
    }

    func configure(library: MTLLibrary) throws {
        pipeline = try MetalPipelineFactory.makePointShadowPipelineState(device: device, library: library)
        cutoutPipeline = try MetalPipelineFactory.makePointShadowCutoutPipelineState(device: device, library: library)
        depthState = MetalPipelineFactory.makeDepthState(device: device)
    }

    /// Allocates the cube array + transient depth on first use, so scenes with no shadow-casting
    /// point light cost no shadow memory.
    private func ensureTextures() {
        guard cubeArray == nil else { return }

        let cube = MTLTextureDescriptor()
        cube.textureType = .typeCubeArray
        cube.pixelFormat = .r32Float
        cube.width = cubeSize
        cube.height = cubeSize
        cube.arrayLength = maxLights
        cube.storageMode = .private
        cube.usage = [.renderTarget, .shaderRead]
        cubeArray = device.makeTexture(descriptor: cube)

        let depth = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .depth32Float, width: cubeSize, height: cubeSize, mipmapped: false
        )
        depth.storageMode = .private
        depth.usage = [.renderTarget]
        depthTexture = device.makeTexture(descriptor: depth)
    }

    @MainActor
    func render(
        submission: SceneRenderSubmission,
        lights: [Light],
        casterGeneration: UInt64,
        commandBuffer: MTLCommandBuffer,
        resourceCache: MetalResourceCache,
        stats: inout RendererStats
    ) {
        guard let pipeline, let depthState, !lights.isEmpty else { return }
        ensureTextures()
        guard let cubeArray, let depthTexture else { return }

        for light in lights where light.slice >= 0 && light.slice < maxLights {
            // Static-shadow cache: skip a light's 6 faces if its slice already holds the same light
            // (by node id), at the same position/range, with the same shadow-caster generation. The
            // private cube texture retains the previous content, so the forward pass samples it as-is.
            let content = SliceContent(
                id: light.id,
                position: light.position,
                range: light.range,
                sourceRadius: light.sourceRadius,
                generation: casterGeneration
            )
            if cacheStaticShadows, light.id != nil, sliceContent[light.slice] == content {
                continue
            }
            // Cache miss (or caching off): this slice's 6 faces are re-rasterized this frame. On a
            // static scene with `cacheStaticShadows` on, an unchanged light must not reach here — a
            // non-zero `pointShadowRerenderCount` on a settled frame is a silent per-frame recompute.
            stats.pointShadowRerenderCount += 1
            sliceContent[light.slice] = content
            let faceViewProjections = faceViewProjections(lightPosition: light.position, range: light.range,
                                                          near: Self.nearClip(sourceRadius: light.sourceRadius))
            for face in 0..<6 {
                let descriptor = MTLRenderPassDescriptor()
                descriptor.colorAttachments[0].texture = cubeArray
                descriptor.colorAttachments[0].slice = light.slice * 6 + face
                descriptor.colorAttachments[0].loadAction = .clear
                descriptor.colorAttachments[0].storeAction = .store
                descriptor.colorAttachments[0].clearColor = MTLClearColor(red: 1, green: 0, blue: 0, alpha: 1)
                descriptor.depthAttachment.texture = depthTexture
                descriptor.depthAttachment.loadAction = .clear
                descriptor.depthAttachment.storeAction = .dontCare
                descriptor.depthAttachment.clearDepth = 1.0

                guard let encoder = commandBuffer.makeRenderCommandEncoder(descriptor: descriptor) else { continue }
                encoder.setRenderPipelineState(pipeline)
                encoder.setDepthStencilState(depthState)
                encoder.setFrontFacing(.counterClockwise)
                // Two-sided (no culling): front-face culling peter-pans thin walls; for an interior
                // point light it would also detach shadows by the wall thickness. Bias controls acne.
                encoder.setCullMode(.none)
                encoder.setViewport(MTLViewport(
                    originX: 0, originY: 0, width: Double(cubeSize), height: Double(cubeSize), znear: 0, zfar: 1
                ))

                var faceUniforms = GPUPointShadowFaceUniforms(
                    viewProjection: faceViewProjections[face].metalSIMD,
                    lightPositionAndRange: SIMD4<Float>(light.position.x, light.position.y, light.position.z,
                                                        max(light.range, 0.0001))
                )
                encoder.setVertexBytes(&faceUniforms, length: MemoryLayout<GPUPointShadowFaceUniforms>.stride, index: 1)
                encoder.setFragmentBytes(&faceUniforms, length: MemoryLayout<GPUPointShadowFaceUniforms>.stride, index: 1)
                var clipEquation = GPUSectionCutEquations(submission.clipPlane)
                encoder.setVertexBytes(&clipEquation, length: MemoryLayout<GPUSectionCutEquations>.stride, index: 3)
                let hasClipPlane = submission.clipPlane != nil

                for item in submission.shadowItems where castsShadow(item) {
                    drawMesh(
                        item: item,
                        participatesInClip: participatesInClip(item, hasClipPlane: hasClipPlane),
                        encoder: encoder,
                        resourceCache: resourceCache,
                        stats: &stats
                    )
                }
                encoder.endEncoding()
            }
        }
    }

    func render(
        snapshot: RenderFrameSnapshot,
        lights: [Light],
        casterGeneration: UInt64,
        commandBuffer: MTLCommandBuffer,
        resourceCache: MetalResourceCache,
        stats: inout RendererStats
    ) {
        guard let pipeline, let depthState, !lights.isEmpty else { return }
        ensureTextures()
        guard let cubeArray, let depthTexture else { return }

        for light in lights where light.slice >= 0 && light.slice < maxLights {
            // Static-shadow cache: skip a light's 6 faces if its slice already holds the same light
            // (by node id), at the same position/range, with the same shadow-caster generation. The
            // private cube texture retains the previous content, so the forward pass samples it as-is.
            let content = SliceContent(
                id: light.id,
                position: light.position,
                range: light.range,
                sourceRadius: light.sourceRadius,
                generation: casterGeneration
            )
            if cacheStaticShadows, light.id != nil, sliceContent[light.slice] == content {
                continue
            }
            // Cache miss (or caching off): this slice's 6 faces are re-rasterized this frame. On a
            // static scene with `cacheStaticShadows` on, an unchanged light must not reach here — a
            // non-zero `pointShadowRerenderCount` on a settled frame is a silent per-frame recompute.
            stats.pointShadowRerenderCount += 1
            sliceContent[light.slice] = content
            let faceViewProjections = faceViewProjections(lightPosition: light.position, range: light.range,
                                                          near: Self.nearClip(sourceRadius: light.sourceRadius))
            for face in 0..<6 {
                let descriptor = MTLRenderPassDescriptor()
                descriptor.colorAttachments[0].texture = cubeArray
                descriptor.colorAttachments[0].slice = light.slice * 6 + face
                descriptor.colorAttachments[0].loadAction = .clear
                descriptor.colorAttachments[0].storeAction = .store
                descriptor.colorAttachments[0].clearColor = MTLClearColor(red: 1, green: 0, blue: 0, alpha: 1)
                descriptor.depthAttachment.texture = depthTexture
                descriptor.depthAttachment.loadAction = .clear
                descriptor.depthAttachment.storeAction = .dontCare
                descriptor.depthAttachment.clearDepth = 1.0

                guard let encoder = commandBuffer.makeRenderCommandEncoder(descriptor: descriptor) else { continue }
                encoder.setDepthStencilState(depthState)
                encoder.setFrontFacing(.counterClockwise)
                // Two-sided (no culling): front-face culling peter-pans thin walls; for an interior
                // point light it would also detach shadows by the wall thickness. Bias controls acne.
                encoder.setCullMode(.none)
                encoder.setViewport(MTLViewport(
                    originX: 0, originY: 0, width: Double(cubeSize), height: Double(cubeSize), znear: 0, zfar: 1
                ))

                var faceUniforms = GPUPointShadowFaceUniforms(
                    viewProjection: faceViewProjections[face].metalSIMD,
                    lightPositionAndRange: SIMD4<Float>(light.position.x, light.position.y, light.position.z,
                                                        max(light.range, 0.0001))
                )
                encoder.setVertexBytes(&faceUniforms, length: MemoryLayout<GPUPointShadowFaceUniforms>.stride, index: 1)
                encoder.setFragmentBytes(&faceUniforms, length: MemoryLayout<GPUPointShadowFaceUniforms>.stride, index: 1)
                var clipEquation = GPUSectionCutEquations(snapshot.clipPlane)
                encoder.setVertexBytes(&clipEquation, length: MemoryLayout<GPUSectionCutEquations>.stride, index: 3)
                let hasClipPlane = snapshot.clipPlane != nil

                var boundPipeline: ObjectIdentifier?
                // One memo per encoder: each cube face opens its own.
                var cutoutState = MetalAlphaCutoutEncoderState()
                for item in snapshot.shadowItems.hot where item.castsShadow {
                    selectPipeline(
                        for: item,
                        cold: snapshot.shadowItems.cold,
                        opaquePipeline: pipeline,
                        boundPipeline: &boundPipeline,
                        cutoutState: &cutoutState,
                        encoder: encoder,
                        resourceCache: resourceCache,
                        stats: &stats
                    )
                    drawMesh(
                        item: item,
                        cold: snapshot.shadowItems.cold,
                        participatesInClip: participatesInClip(item, hasClipPlane: hasClipPlane),
                        encoder: encoder,
                        resourceCache: resourceCache,
                        stats: &stats
                    )
                }
                encoder.endEncoding()
            }
        }
    }

    /// The 6 cube-face view-projections (90° perspective from the light).
    ///
    /// Each face's basis (forward, right, up) is derived to satisfy: a fragment that rasterizes to
    /// texel (s,t) of face F must lie along `ibl_cube_direction(F, s*2-1, t*2-1)` — the same cube
    /// convention `ibl_cube_direction` uses (proven correct by the HDR IBL cube), with Metal's
    /// render-target Y-flip (texture t = (1 − y_ndc)/2) folded in. The view matrix is built straight
    /// from that basis rather than via `lookAt`, whose up/handedness convention does not line up.
    private func faceViewProjections(lightPosition: Vector3, range: Float, near: Float) -> [Matrix4x4] {
        let far = max(range, near + 0.1)
        let projection = perspective(fovYRadians: .pi / 2, aspect: 1, near: near, far: far)
        // (forward, right, up) per face: forward = face normal; right/up = the world directions
        // that screen +x / +y map to so the fragment direction equals ibl_cube_direction(F, …).
        let faces: [(forward: Vector3, right: Vector3, up: Vector3)] = [
            (Vector3(1, 0, 0),  Vector3(0, 0, -1), Vector3(0, 1, 0)),   // +X
            (Vector3(-1, 0, 0), Vector3(0, 0, 1),  Vector3(0, 1, 0)),   // -X
            (Vector3(0, 1, 0),  Vector3(1, 0, 0),  Vector3(0, 0, -1)),  // +Y
            (Vector3(0, -1, 0), Vector3(1, 0, 0),  Vector3(0, 0, 1)),   // -Y
            (Vector3(0, 0, 1),  Vector3(1, 0, 0),  Vector3(0, 1, 0)),   // +Z
            (Vector3(0, 0, -1), Vector3(-1, 0, 0), Vector3(0, 1, 0))    // -Z
        ]
        return faces.map { face in
            projection * faceView(eye: lightPosition, right: face.right, up: face.up, forward: face.forward)
        }
    }

    /// World→camera view matrix for a camera at `eye` whose world axes are `right` (screen +x),
    /// `up` (screen +y), and `forward` into the scene (camera looks down its own −Z).
    private func faceView(eye: Vector3, right: Vector3, up: Vector3, forward: Vector3) -> Matrix4x4 {
        Matrix4x4([
            right.x,    right.y,    right.z,    -Vector3.dot(right, eye),
            up.x,       up.y,       up.z,       -Vector3.dot(up, eye),
            -forward.x, -forward.y, -forward.z,  Vector3.dot(forward, eye),
            0,          0,          0,           1
        ])
    }

    /// Row-major perspective mapping `[near, far]` into Metal's `z ∈ [0, 1]` clip range.
    private func perspective(fovYRadians: Float, aspect: Float, near: Float, far: Float) -> Matrix4x4 {
        let f = 1 / tan(fovYRadians / 2)
        let zRange = near - far
        return Matrix4x4([
            f / aspect, 0, 0, 0,
            0, f, 0, 0,
            0, 0, far / zRange, (far * near) / zRange,
            0, 0, -1, 0
        ])
    }

    @MainActor
    private func castsShadow(_ item: RenderItem) -> Bool {
        // `MeshComponent.castsShadows` (already applied when building `shadowItems`) is authoritative. The
        // pass only drops what physically cannot cast an opaque shadow: transparent surfaces and portal
        // backdrops. Emissive / unlit materials cast like any solid — matching the ray-traced path.
        if (item.material?.rasterTransmission ?? 0) > 0.001 {
            return false
        }
        return !(item.material is PortalBackdropMaterial)
    }

    /// Whether a caster is cut by the plane: a plane exists, the item is not opted out, and it is not
    /// a background-layer mesh (background is excluded from the cut by default).
    private func participatesInClip(_ item: RenderItem, hasClipPlane: Bool) -> Bool {
        hasClipPlane && !item.ignoresClipPlane && item.renderLayer != .background
    }

    private func participatesInClip(_ item: RasterRenderItemHot, hasClipPlane: Bool) -> Bool {
        hasClipPlane && !item.ignoresClipPlane && item.renderLayer != .background
    }

    @MainActor
    private func drawMesh(
        item: RenderItem,
        participatesInClip: Bool,
        encoder: MTLRenderCommandEncoder,
        resourceCache: MetalResourceCache,
        stats: inout RendererStats
    ) {
        let mesh = item.mesh
        guard !mesh.vertices.isEmpty else { return }

        let transforms = item.copyTransforms

        guard let buffers = resourceCache.buffers(for: mesh, stats: &stats) else { return }
        encoder.setVertexBuffer(buffers.vertexBuffer, offset: 0, index: 0)
        // An instance-set cluster draws each of its instances in turn.
        for transform in transforms {
            var drawUniforms = GPUDrawUniforms(
                model: transform.world.metalSIMD,
                normalMatrix: transform.normal,
                clipControl: SIMD4<Float>(participatesInClip ? 1 : 0, 0, 0, 0)
            )
            encoder.setVertexBytes(&drawUniforms, length: MemoryLayout<GPUDrawUniforms>.stride, index: 2)
            if let indexBuffer = buffers.indexBuffer {
                encoder.drawIndexedPrimitives(
                    type: .triangle, indexCount: buffers.indexCount, indexType: .uint32,
                    indexBuffer: indexBuffer, indexBufferOffset: 0
                )
            } else {
                encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: buffers.vertexCount)
            }
        }
    }

    /// Selects the opaque or alpha-tested caster pipeline for one item (see `MetalShadowPass`). The
    /// cutout fragment re-binds nothing else: the face uniforms it also reads are already bound for
    /// the whole face at buffer 1.
    private func selectPipeline(
        for item: RasterRenderItemHot,
        cold: [RasterRenderItemCold],
        opaquePipeline: MTLRenderPipelineState,
        boundPipeline: inout ObjectIdentifier?,
        cutoutState: inout MetalAlphaCutoutEncoderState,
        encoder: MTLRenderCommandEncoder,
        resourceCache: MetalResourceCache,
        stats: inout RendererStats
    ) {
        var cutout: MetalAlphaCutoutBinding?
        if item.isAlphaCutout, cutoutPipeline != nil, cold.indices.contains(item.coldIndex) {
            cutout = MetalAlphaCutout.binding(
                for: cold[item.coldIndex].material,
                resourceCache: resourceCache,
                stats: &stats
            )
        }
        let pipelineForItem = cutout != nil ? (cutoutPipeline ?? opaquePipeline) : opaquePipeline
        if boundPipeline != ObjectIdentifier(pipelineForItem) {
            encoder.setRenderPipelineState(pipelineForItem)
            boundPipeline = ObjectIdentifier(pipelineForItem)
        }
        if let cutout {
            cutoutState.bind(cutout, on: encoder)
        }
    }

    private func drawMesh(
        item: RasterRenderItemHot,
        cold: [RasterRenderItemCold],
        participatesInClip: Bool,
        encoder: MTLRenderCommandEncoder,
        resourceCache: MetalResourceCache,
        stats: inout RendererStats
    ) {
        guard item.vertexCount > 0 else { return }

        let transforms = cold.indices.contains(item.coldIndex)
            ? cold[item.coldIndex].copyTransforms(hot: item) : [(item.worldMatrix, item.normalMatrix)]

        guard let buffers = resourceCache.cachedBuffers(for: item.mesh, stats: &stats) else { return }
        encoder.setVertexBuffer(buffers.vertexBuffer, offset: 0, index: 0)
        // An instance-set cluster draws each of its instances in turn.
        for transform in transforms {
            var drawUniforms = GPUDrawUniforms(
                model: transform.world.metalSIMD,
                normalMatrix: transform.normal,
                clipControl: SIMD4<Float>(participatesInClip ? 1 : 0, 0, 0, 0)
            )
            encoder.setVertexBytes(&drawUniforms, length: MemoryLayout<GPUDrawUniforms>.stride, index: 2)
            if let indexBuffer = buffers.indexBuffer {
                encoder.drawIndexedPrimitives(
                    type: .triangle, indexCount: buffers.indexCount, indexType: .uint32,
                    indexBuffer: indexBuffer, indexBufferOffset: 0
                )
            } else {
                encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: buffers.vertexCount)
            }
        }
    }
}

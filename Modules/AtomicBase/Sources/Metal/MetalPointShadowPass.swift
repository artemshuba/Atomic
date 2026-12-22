import Foundation
import Metal
import simd

/// Cube shadow maps for shadow-casting point lights. For each light, the scene's normalized
/// distance-from-light is rasterized into the 6 faces of one slice of an r32Float cube array; the
/// forward pass samples it along the fragment→light direction (see `sample_point_shadow`).
///
/// A light's cube is one layered render pass: each caster is drawn once with six instances, and the
/// vertex shader sends instance `n` to face `n` (`render_target_array_index`). Six passes of every
/// caster cost six times the encoders and draws for the same pixels.
///
/// Snapshot-backed rendering is nonisolated for the render worker migration. The pass mutates
/// Metal resources and static-shadow cache state, so callers must serialize access through the
/// renderer's render pipeline.
final class MetalPointShadowPass: @unchecked Sendable {
    /// A resolved shadow-casting point light: where it is, which cube-array slice it owns, and the radius of
    /// its bulb, which keeps casters right round the bulb out of the map.
    struct Light: Equatable {
        var position: Vector3
        var range: Float
        var slice: Int
        var sourceRadius: Float = 0

        /// Nearest a caster is drawn into a face, metres.
        var nearClip: Float { MetalPointShadowPass.nearClip(sourceRadius: sourceRadius) }
        /// Farthest a caster is drawn into a face, metres.
        var farClip: Float { max(range, nearClip + 0.1) }
    }

    /// Faces of a cube, and the instances each caster is drawn with.
    static let faceCount = 6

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

    /// When true, a light's 6 cube faces are re-rendered only when its position, range or bulb, or a shadow caster
    /// within its reach, changed since the slice was last drawn (static lights then cost nothing).
    var cacheStaticShadows = false
    private var slices: [Slice?]

    /// What a cube-array slice currently holds, for the static-shadow cache.
    private struct Slice {
        var content: PointShadowCubeContent
        /// The whole scene's casters when the slice was last found to hold `content`: while they stay as they are,
        /// there is no need to look at those within the light's reach.
        var generation: UInt64
        var light: Light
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
        self.slices = [Slice?](repeating: nil, count: self.maxLights)
    }

    /// A failed command cannot seed static-shadow reuse on the next successful frame.
    func invalidateCachedContents() {
        for index in slices.indices { slices[index] = nil }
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

        // One depth layer per face, kept on chip: the pass never stores it.
        let depth = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .depth32Float, width: cubeSize, height: cubeSize, mipmapped: false
        )
        depth.textureType = .type2DArray
        depth.arrayLength = Self.faceCount
        depth.storageMode = .memoryless
        depth.usage = [.renderTarget]
        depthTexture = device.makeTexture(descriptor: depth)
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
            // The private cube texture keeps what was drawn, so the forward pass samples a slice left alone as it is.
            if holdsUnchangedScene(light, casterGeneration: casterGeneration) { continue }

            let casters = PointShadowCubeContent.castersReached(by: light, in: snapshot)
            let content = cacheStaticShadows ? PointShadowCubeContent(light, reached: casters, in: snapshot) : nil
            if let content, slices[light.slice]?.content == content {
                slices[light.slice] = Slice(content: content, generation: casterGeneration, light: light)
                continue
            }

            // Cache miss (or caching off): this slice's 6 faces are re-rasterized this frame. On a
            // static scene with `cacheStaticShadows` on, an unchanged light must not reach here — a
            // non-zero `pointShadowRerenderCount` on a settled frame is a silent per-frame recompute.
            stats.pointShadowRerenderCount += 1
            slices[light.slice] = nil
            guard let encoder = makeCubeEncoder(for: light, cubeArray: cubeArray, depthTexture: depthTexture,
                                                commandBuffer: commandBuffer) else { continue }

            slices[light.slice] = content.map { Slice(content: $0, generation: casterGeneration, light: light) }
            // With nothing in reach the slice is still cleared of what it held.
            if !casters.isEmpty {
                configure(encoder, for: light, depthState: depthState, clipPlane: snapshot.clipPlane)
                draw(casters, of: snapshot, pipeline: pipeline, encoder: encoder, resourceCache: resourceCache,
                     stats: &stats)
            }
            encoder.endEncoding()
        }
    }

    /// Draws the shadow items at `casters` into the cube `encoder` is set up for.
    private func draw(_ casters: [Int], of snapshot: RenderFrameSnapshot, pipeline: MTLRenderPipelineState,
                      encoder: MTLRenderCommandEncoder, resourceCache: MetalResourceCache,
                      stats: inout RendererStats) {
        let items = snapshot.shadowItems
        let hasClipPlane = snapshot.clipPlane != nil
        var boundPipeline: ObjectIdentifier?
        // One memo per encoder: each light's cube opens its own.
        var cutoutState = MetalAlphaCutoutEncoderState()
        for index in casters {
            let item = items.hot[index]
            selectPipeline(
                for: item,
                cold: items.cold,
                opaquePipeline: pipeline,
                boundPipeline: &boundPipeline,
                cutoutState: &cutoutState,
                encoder: encoder,
                resourceCache: resourceCache,
                stats: &stats
            )
            drawMesh(
                item: item,
                cold: items.cold,
                participatesInClip: participatesInClip(item, hasClipPlane: hasClipPlane),
                encoder: encoder,
                resourceCache: resourceCache,
                stats: &stats
            )
        }
    }

    /// Whether `light`'s slice was drawn for the light as it is and no caster in the scene has changed since.
    private func holdsUnchangedScene(_ light: Light, casterGeneration: UInt64) -> Bool {
        guard cacheStaticShadows, let slice = slices[light.slice] else { return false }

        return slice.generation == casterGeneration && slice.light == light
    }

    /// Opens the layered pass that draws `light`'s cube, its slice's six faces cleared to the far distance.
    private func makeCubeEncoder(
        for light: Light,
        cubeArray: MTLTexture,
        depthTexture: MTLTexture,
        commandBuffer: MTLCommandBuffer
    ) -> MTLRenderCommandEncoder? {
        let descriptor = MTLRenderPassDescriptor()
        descriptor.colorAttachments[0].texture = cubeArray
        // The base layer: the shader's layer index counts from here.
        descriptor.colorAttachments[0].slice = light.slice * Self.faceCount
        descriptor.colorAttachments[0].loadAction = .clear
        descriptor.colorAttachments[0].storeAction = .store
        descriptor.colorAttachments[0].clearColor = MTLClearColor(red: 1, green: 0, blue: 0, alpha: 1)
        descriptor.depthAttachment.texture = depthTexture
        descriptor.depthAttachment.loadAction = .clear
        descriptor.depthAttachment.storeAction = .dontCare
        descriptor.depthAttachment.clearDepth = 1.0
        descriptor.renderTargetArrayLength = Self.faceCount
        guard let encoder = commandBuffer.makeRenderCommandEncoder(descriptor: descriptor) else { return nil }

        encoder.label = "Point Shadow Cube"
        return encoder
    }

    /// Sets up `encoder` to draw casters into `light`'s cube: the six face transforms are bound for the vertex shader
    /// to pick by instance.
    private func configure(_ encoder: MTLRenderCommandEncoder, for light: Light, depthState: MTLDepthStencilState,
                           clipPlane: ClipPlane?) {
        encoder.setDepthStencilState(depthState)
        encoder.setFrontFacing(.counterClockwise)
        // Two-sided (no culling): front-face culling peter-pans thin walls; for an interior
        // point light it would also detach shadows by the wall thickness. Bias controls acne.
        encoder.setCullMode(.none)
        encoder.setViewport(MTLViewport(
            originX: 0, originY: 0, width: Double(cubeSize), height: Double(cubeSize), znear: 0, zfar: 1
        ))

        let lightPositionAndRange = SIMD4<Float>(light.position.x, light.position.y, light.position.z,
                                                 max(light.range, 0.0001))
        var faces = faceViewProjections(of: light).map {
            GPUPointShadowFaceUniforms(viewProjection: $0.metalSIMD, lightPositionAndRange: lightPositionAndRange)
        }
        let facesLength = MemoryLayout<GPUPointShadowFaceUniforms>.stride * faces.count
        encoder.setVertexBytes(&faces, length: facesLength, index: 1)
        encoder.setFragmentBytes(&faces, length: facesLength, index: 1)
        var clipEquation = GPUSectionCutEquations(clipPlane)
        encoder.setVertexBytes(&clipEquation, length: MemoryLayout<GPUSectionCutEquations>.stride, index: 3)
    }

    /// The 6 cube-face view-projections (90° perspective from the light).
    ///
    /// Each face's basis (forward, right, up) is derived to satisfy: a fragment that rasterizes to
    /// texel (s,t) of face F must lie along `ibl_cube_direction(F, s*2-1, t*2-1)` — the same cube
    /// convention `ibl_cube_direction` uses (proven correct by the HDR IBL cube), with Metal's
    /// render-target Y-flip (texture t = (1 − y_ndc)/2) folded in. The view matrix is built straight
    /// from that basis rather than via `lookAt`, whose up/handedness convention does not line up.
    private func faceViewProjections(of light: Light) -> [Matrix4x4] {
        let projection = perspective(fovYRadians: .pi / 2, aspect: 1, near: light.nearClip, far: light.farClip)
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
            projection * faceView(eye: light.position, right: face.right, up: face.up, forward: face.forward)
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

    /// Whether a caster is cut by the plane: a plane exists, the item is not opted out, and it is not
    /// a background-layer mesh (background is excluded from the cut by default).
    private func participatesInClip(_ item: RasterRenderItemHot, hasClipPlane: Bool) -> Bool {
        hasClipPlane && !item.ignoresClipPlane && item.renderLayer != .background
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

        guard let buffers = resourceCache.cachedBuffers(for: item.mesh, slot: item.meshSlot, stats: &stats) else { return }
        encoder.setVertexBuffer(buffers.vertexBuffer, offset: 0, index: 0)
        // An instance-set cluster draws each of its instances in turn.
        for transform in transforms {
            var drawUniforms = GPUDrawUniforms(
                model: transform.world.metalSIMD,
                normalMatrix: transform.normal,
                clipControl: SIMD4<Float>(participatesInClip ? 1 : 0, 0, 0, 0)
            )
            encoder.setVertexBytes(&drawUniforms, length: MemoryLayout<GPUDrawUniforms>.stride, index: 2)
            // One instance per cube face (see the type's notes).
            if let indexBuffer = buffers.indexBuffer {
                encoder.drawIndexedPrimitives(
                    type: .triangle, indexCount: buffers.indexCount, indexType: .uint32,
                    indexBuffer: indexBuffer, indexBufferOffset: 0, instanceCount: Self.faceCount
                )
            } else {
                encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: buffers.vertexCount,
                                       instanceCount: Self.faceCount)
            }
        }
    }
}

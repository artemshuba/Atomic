import Metal
import simd

extension MetalRenderer {
    /// The per-frame ray-traced-shadow plan: which lights trace, packed GPU light data, and the
    /// per-forward-light-index mask-layer array the forward pass folds into `GPULight.rtShadowData`.
    struct RTShadowPlan {
        /// Packed ray-traced lights, one per assigned mask layer (index = layer).
        var lights: [GPURTShadowLight]
        /// Mask layer per light in `snapshot.lights` order (-1 = shadow-map path). Aligned so the
        /// forward pass can index it by the same light index it packs `GPULight` from.
        var layerForLightIndex: [Int]

        var isActive: Bool { !lights.isEmpty }

        static let inactive = RTShadowPlan(lights: [], layerForLightIndex: [])
    }

    /// Rewrites every shadow-casting light's technique to ``shadowTechniqueOverride``, if one is set.
    ///
    /// Called once per collected raster submission, before any consumer inspects `shadowTechnique`.
    /// With no override (the default) this returns without touching the submission, so the array is
    /// never copied and the frame stays byte-identical. Non-casting lights are left alone: forcing a
    /// technique onto a light that casts no shadow would not change the image but would make the
    /// RT-shadow budget count lights that never trace.
    func applyShadowTechniqueOverride(to submission: inout SceneRenderSubmission) {
        guard let shadowTechniqueOverride else { return }
        for index in submission.lights.indices
        where submission.lights[index].castsShadows
            && submission.lights[index].shadowTechnique != shadowTechniqueOverride {
            submission.lights[index].shadowTechnique = shadowTechniqueOverride
        }
    }

    /// Decides which submitted lights use ray-traced shadows this frame and assigns mask layers.
    ///
    /// A light qualifies when it casts shadows, opts into `.rayTraced`, and the renderer master enable
    /// (`allowsRayTracedShadows`) plus device support are on. The directional light takes layer 0; up
    /// to `maxRayTracedShadowLights` local (point/spot/area) lights follow. Everything else — and the whole
    /// frame on an unsupported device or with the master enable off — keeps the shadow-map path, so the
    /// default (no `.rayTraced` lights) stays byte-identical.
    @MainActor
    func planRayTracedShadows(
        lights: [RenderLight],
        settings: RendererShadowSettings
    ) -> RTShadowPlan {
        // Gate on device capability (not `rtShadowPass`, which is created lazily with the shader
        // library on first render). `encodeRayTracedShadowMask` re-checks the pass before tracing.
        guard settings.isEnabled,
              settings.allowsRayTracedShadows,
              device.supportsRaytracing else {
            return .inactive
        }

        let forwardLights = Array(lights.prefix(Self.maxRasterForwardLights))
        var layerForLightIndex = [Int](repeating: -1, count: forwardLights.count)
        var packed: [GPURTShadowLight] = []
        var localCount = 0
        let localBudget = RendererShadowSettings.maxRayTracedShadowLights

        for (index, light) in forwardLights.enumerated() {
            guard light.castsShadows, light.shadowTechnique == .rayTraced else { continue }
            if light.type == .ambient { continue }
            let isDirectional = light.type == .directional
            if !isDirectional {
                guard localCount < localBudget else { continue }
                localCount += 1
            }
            let layer = packed.count
            layerForLightIndex[index] = layer

            let typeValue: Float
            let positionOrDirection: SIMD3<Float>
            let radiusParam: Float
            var areaTangentAndHalfWidth = SIMD4<Float>.zero
            var areaBitangentAndHalfHeight = SIMD4<Float>.zero
            switch light.type {
            case .directional:
                typeValue = 1
                // Store the unit direction *toward* the light (light.direction is the travel direction).
                let dir = simd_normalize(SIMD3<Float>(light.direction.x, light.direction.y, light.direction.z))
                positionOrDirection = -dir
                radiusParam = max(0, light.angularRadius)
            case .spot:
                typeValue = 2
                positionOrDirection = SIMD3<Float>(light.position.x, light.position.y, light.position.z)
                radiusParam = max(0, light.sourceRadius)
            case .area:
                // Rect area light: the trace kernel samples shadow-ray targets uniformly across the
                // rect itself, so the penumbra matches the LTC shading's anisotropic footprint.
                typeValue = 3
                positionOrDirection = SIMD3<Float>(light.position.x, light.position.y, light.position.z)
                radiusParam = 0
                let tangent = simd_normalize(SIMD3<Float>(
                    light.areaTangent.x, light.areaTangent.y, light.areaTangent.z))
                let forward = simd_normalize(SIMD3<Float>(
                    light.direction.x, light.direction.y, light.direction.z))
                let bitangent = simd_cross(tangent, forward)
                areaTangentAndHalfWidth = SIMD4<Float>(tangent, max(light.areaWidth * 0.5, 0.0001))
                areaBitangentAndHalfHeight = SIMD4<Float>(bitangent, max(light.areaHeight * 0.5, 0.0001))
            default:
                typeValue = 0
                positionOrDirection = SIMD3<Float>(light.position.x, light.position.y, light.position.z)
                radiusParam = max(0, light.sourceRadius)
            }

            packed.append(GPURTShadowLight(
                positionOrDirectionAndType: SIMD4<Float>(positionOrDirection, typeValue),
                params: SIMD4<Float>(radiusParam, max(light.range, 0.001), Float(layer), 0),
                areaTangentAndHalfWidth: areaTangentAndHalfWidth,
                areaBitangentAndHalfHeight: areaBitangentAndHalfHeight
            ))
        }

        guard !packed.isEmpty else { return .inactive }
        return RTShadowPlan(lights: packed, layerForLightIndex: layerForLightIndex)
    }

    /// Encodes the ray-traced-shadow depth prepass + trace + denoise for `plan`, returning the mask
    /// texture the forward pass binds and the layer count for `FrameUniforms.rtShadowOptions`. Returns
    /// `nil` when the accel structure or depth prepass is unavailable this frame (the caller then keeps
    /// the shadow-map path — a documented safe fallback). The depth prepass uses the shared
    /// `forwardDepthOnlyPipeline`; the accel frame comes from the path tracer's shared builder.
    ///
    /// The TLAS geometry comes from `snapshot.rayTracedSceneSnapshot`, captured at main-actor frame
    /// capture (building it here would walk live Node/Material references and trip MainActor
    /// isolation on the render worker — the same trap the SSR fallback's snapshot capture solves).
    /// A frame captured without it (no consumer requested `sceneItems`) keeps the shadow-map path.
    @MainActor
    func encodeRayTracedShadowMask(
        plan: RTShadowPlan,
        snapshot: RenderFrameSnapshot,
        viewProjection: simd_float4x4,
        width: Int,
        height: Int,
        frameSlot: Int,
        commandBuffer: MTLCommandBuffer,
        stats: inout RendererStats
    ) -> (mask: MTLTexture, layerCount: Int)? {
        guard plan.isActive, let rtShadowPass, rtShadowPass.isSupported, width > 0, height > 0,
              let sceneSnapshot = snapshot.rayTracedSceneSnapshot else {
            return nil
        }

        // Shared acceleration structure (same builder as the path tracer). No RT lights → never called.
        guard let accelerationFrame = pathTracerCoordinator.prepareRasterRTAccelerationIfNeeded(
            snapshot: sceneSnapshot, commandBuffer: commandBuffer, stats: &stats
        ) else {
            return nil
        }

        guard let depthTexture = updateRTShadowDepthTexture(width: width, height: height),
              let depthPipeline = forwardDepthOnlyPipeline else {
            return nil
        }

        // Early depth-only prepass: scene depth the compute pass reconstructs world position from.
        let depthDescriptor = MTLRenderPassDescriptor()
        depthDescriptor.depthAttachment.texture = depthTexture
        depthDescriptor.depthAttachment.loadAction = .clear
        depthDescriptor.depthAttachment.clearDepth = 1.0
        depthDescriptor.depthAttachment.storeAction = .store
        guard let depthEncoder = commandBuffer.makeRenderCommandEncoder(descriptor: depthDescriptor) else {
            return nil
        }
        depthEncoder.label = "RT Shadow Depth Prepass"
        var depthFrameUniforms = forwardPass.makeFrameUniforms(
            snapshot: snapshot,
            viewProjection: viewProjection,
            cameraPosition: snapshot.camera.position,
            time: snapshot.time,
            shadowFrame: .disabled,
            environment: forwardEnvironmentBindings(),
            shadows: forwardShadowBindings(),
            options: forwardRenderOptions(from: snapshot.settings)
        )
        forwardPass.encodeDepthPrepass(
            snapshot: snapshot,
            frameUniforms: &depthFrameUniforms,
            pipeline: depthPipeline,
            viewportSize: CGSize(width: width, height: height),
            encoder: depthEncoder,
            stats: &stats,
            frameSlot: frameSlot
        )
        depthEncoder.endEncoding()

        let inverseViewProjection = simd_inverse(viewProjection)
        let produced = rtShadowPass.encode(
            sceneDepth: depthTexture,
            width: width,
            height: height,
            lights: plan.lights,
            inverseViewProjection: inverseViewProjection,
            cameraPosition: snapshot.camera.position,
            samplesPerLight: snapshot.settings.shadowSettings.rayTracedShadowSamplesPerLight,
            denoise: snapshot.settings.shadowSettings.rayTracedShadowDenoise,
            accelerationStructure: accelerationFrame.topLevelAccelerationStructure,
            bottomLevelAccelerationStructures: accelerationFrame.bottomLevelAccelerationStructures,
            commandBuffer: commandBuffer
        )
        guard produced, let mask = rtShadowPass.maskTexture else { return nil }
        stats.rayTracedShadowRayCount =
            width * height * plan.lights.count
            * max(1, snapshot.settings.shadowSettings.rayTracedShadowSamplesPerLight)
        let dispatchTiming = rtShadowPass.lastDispatchMilliseconds
        stats.rayTracedShadowTraceMilliseconds = dispatchTiming.trace
        stats.rayTracedShadowDenoiseMilliseconds = dispatchTiming.denoise
        return (mask, plan.lights.count)
    }

    private func updateRTShadowDepthTexture(width: Int, height: Int) -> MTLTexture? {
        if let existing = rtShadowDepthTexture, existing.width == width, existing.height == height {
            return existing
        }
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .depth32Float, width: width, height: height, mipmapped: false
        )
        descriptor.usage = [.renderTarget, .shaderRead]
        descriptor.storageMode = .private
        let texture = device.makeTexture(descriptor: descriptor)
        texture?.label = "RT Shadow Depth Prepass"
        rtShadowDepthTexture = texture
        return texture
    }
}

import Metal
import simd

/// CPU encoding services over explicitly owned passes. Calls execute inside the worker's exclusive
/// encoding interval; settings are frozen when the bundle is formed, never read from the host.
extension RasterPassBundle {
    func forwardShadowBindings(
        pointShadowSlices: [Int] = [],
        spotShadowSlices: [Int] = [],
        spotShadowNormalOffset: Float = 0,
        spotShadowAreaRadii: SIMD4<Float> = .zero,
        rtShadowLayers: [Int] = [],
        rtShadowMaskTexture: MTLTexture? = nil
    ) -> MetalForwardRenderPass.ShadowBindings {
        MetalForwardRenderPass.ShadowBindings(
            directionalDepthTexture: shadowPass.depthTexture,
            pointShadowCubeArray: pointShadowPass.cubeArray,
            pointShadowSlices: pointShadowSlices,
            spotShadowDepthArray: spotShadowPass.depthArray,
            spotShadowSlices: spotShadowSlices,
            spotShadowViewProjections: spotShadowPass.sliceViewProjections,
            spotShadowTexelSize: spotShadowPass.texelSize,
            spotShadowNormalOffset: spotShadowNormalOffset,
            spotShadowAreaRadii: spotShadowAreaRadii,
            rtShadowLayers: rtShadowLayers,
            rtShadowMaskTexture: rtShadowMaskTexture,
            skyOcclusion: skyOcclusionPass.output,
            probeVolume: probeVolumePass.output,
            lightmap: lightmapPass.output
        )
    }

    func forwardShadowBindings(
        for shadowStage: RasterShadowStagePlan,
        rtShadowLayers: [Int] = [],
        rtShadowMaskTexture: MTLTexture? = nil
    ) -> MetalForwardRenderPass.ShadowBindings {
        forwardShadowBindings(
            pointShadowSlices: shadowStage.pointShadowSlices,
            spotShadowSlices: shadowStage.spotShadowSlices,
            spotShadowNormalOffset: shadowStage.spotShadowNormalOffset,
            spotShadowAreaRadii: shadowStage.spotShadowAreaRadii,
            rtShadowLayers: rtShadowLayers,
            rtShadowMaskTexture: rtShadowMaskTexture
        )
    }

    nonisolated static func forwardRenderOptions(
        from settings: RenderFrameSettingsSnapshot
    ) -> MetalForwardRenderPass.RenderOptions {
        MetalForwardRenderPass.RenderOptions(
            debugViewMode: settings.debugViewMode,
            exposure: settings.exposure,
            toneMappingMode: settings.toneMappingMode,
            fog: settings.fog,
            volumetric: settings.volumetric,
            specularAntialiasing: settings.specularAntialiasing,
            atmosphere: settings.atmosphere,
            foregroundLayer: settings.foregroundLayer,
            shadowSettings: settings.shadowSettings,
            viewportGrid: settings.viewportGrid,
            isWireframeModeEnabled: settings.isWireframeModeEnabled,
            usesInstancedMeshDrawing: settings.usesInstancedMeshDrawing,
            surfaceChannelView: settings.surfaceChannelView
        )
    }

    /// Runs G-buffer, scene-color copy and SSR before post. Optional RT misses use the captured
    /// scene snapshot; optional temporal history is pass-owned and reset by the host's CPU barrier.
    func encodeScreenSpaceReflections(
        snapshot: RenderFrameSnapshot,
        frameUniforms: inout GPUFrameUniforms,
        colorTexture: MTLTexture,
        width: Int,
        height: Int,
        viewProjection: Matrix4x4,
        cameraPosition: Vector3,
        environment: MetalForwardRenderPass.EnvironmentBindings,
        shadows: MetalForwardRenderPass.ShadowBindings,
        options: MetalForwardRenderPass.RenderOptions,
        frameSlot: Int,
        commandBuffer: MTLCommandBuffer,
        stats: inout RendererStats,
        motion: MTLTexture? = nil,
        temporalFeedback: Float = 0
    ) {
        let settings = screenSpaceReflection
        guard settings.isEnabled, !settings.replacesEnvironment,
              screenSpaceReflectionPass.isReady,
              let gPipeline = screenSpaceReflectionPass.pipeline,
              let targets = screenSpaceReflectionPass.gBufferTargets(width: width, height: height),
              let colorSource = screenSpaceReflectionPass.colorSource(
                  width: width, height: height, pixelFormat: colorTexture.pixelFormat) else {
            return
        }

        // Ray-traced miss fallback (stage 2). The geometry snapshot was captured on the main actor
        // at frame capture (`RenderFrameSnapshot.rayTracedSceneSnapshot` — snapshotting walks
        // live objects); preparing the GPU resources from it (shared acceleration frame + material
        // triangles over value data) is worker-safe, so it happens here on both the live worker
        // and the offscreen main paths. Unavailable → march-only frame.
        var rayTracedFallback: MetalScreenSpaceReflectionPass.RayTracedFallbackResources?
        if settings.isRayTracedFallbackEnabled,
           let sceneSnapshot = snapshot.rayTracedSceneSnapshot,
           pathTracerCoordinator.supportsHardwareRayTracing,
           let prepared = pathTracerCoordinator.prepareRasterRTReflectionResourcesIfNeeded(
               snapshot: sceneSnapshot, commandBuffer: commandBuffer) {
            rayTracedFallback = MetalScreenSpaceReflectionPass.RayTracedFallbackResources(
                accelerationFrame: prepared.accelerationFrame,
                triangleBuffer: prepared.triangleBuffer,
                irradianceTexture: environment.hasDiffuseIBL ? environment.irradianceTexture : nil)
        }
        stats.usedRayTracedReflectionFallback = rayTracedFallback != nil

        // 1) G-buffer prepass: opaque geometry -> packed normal/roughness/metallic + depth.
        let gBufferDescriptor = screenSpaceReflectionPass.makeGBufferRenderPassDescriptor(
            color: targets.color, depth: targets.depth)
        if let gBufferEncoder = commandBuffer.makeRenderCommandEncoder(descriptor: gBufferDescriptor) {
            forwardPass.encodeForwardPass(
                snapshot: snapshot,
                frameUniforms: &frameUniforms,
                pipeline: gPipeline,
                transparentPipeline: gPipeline,
                viewportSize: CGSize(width: width, height: height),
                drawsViewportGrid: false,
                environment: environment,
                shadows: shadows,
                options: options,
                encoder: gBufferEncoder,
                commandBuffer: commandBuffer,
                stats: &stats,
                frameSlot: frameSlot,
                layerMode: .opaqueOnly,
                sampleCount: 1,
                // f_gbuffer consumes only the vertex transform + MaterialUniforms — the shading
                // frame resources would all be unused-binding validation warnings here.
                bindsFragmentResources: false)
            gBufferEncoder.endEncoding()
        }

        // 2) Copy the scene color so the ray-march can sample it while blending into the same target.
        if let blit = commandBuffer.makeBlitCommandEncoder() {
            blit.copy(
                from: colorTexture,
                sourceSlice: 0, sourceLevel: 0,
                sourceOrigin: MTLOrigin(x: 0, y: 0, z: 0),
                sourceSize: MTLSize(width: width, height: height, depth: 1),
                to: colorSource,
                destinationSlice: 0, destinationLevel: 0,
                destinationOrigin: MTLOrigin(x: 0, y: 0, z: 0))
            // Cone blur: the march samples a roughness-scaled mip of this copy, so
            // regenerate the chain after every blit while the blur is active. Strength 0 skips
            // this entirely — only level 0 is written and sampled, the legacy sharp path.
            if settings.coneBlurStrength > 0, colorSource.mipmapLevelCount > 1 {
                blit.generateMipmaps(for: colorSource)
            }
            blit.endEncoding()
        }

        var uniforms = GPUSSRUniforms(
            viewProj: viewProjection.metalSIMD,
            invViewProj: viewProjection.inverse.metalSIMD,
            cameraPos: SIMD4<Float>(cameraPosition.x, cameraPosition.y, cameraPosition.z, 1),
            params0: SIMD4<Float>(settings.intensity, settings.maxRayDistance, settings.thickness, settings.maxRoughness),
            params1: SIMD4<Float>(settings.edgeFade, Float(settings.stepCount), settings.coneBlurStrength, 0))
        if rayTracedFallback != nil {
            // Hit-shading inputs: the brightest directional light (one occlusion-tested N·L at the
            // hit) and the frame's constant ambient; the jitter frame index drives the roughness
            // cone only under the temporal chain (sharp otherwise — unaveraged jitter just shimmers).
            // Read from the captured value snapshot, never the live submission (this runs on the
            // render worker), and written as direct statements, not filter/max closures: a closure
            // formed inside this @MainActor-typed method reifies MainActor isolation and aborts on
            // the worker (same trap as the aoTemporal fallback; feature-sweep ssr.rtFallback 133).
            var sun: RenderLight?
            if let lights = snapshot.rayTracedSceneSnapshot?.lights {
                for light in lights where light.type == .directional {
                    if let current = sun, current.intensity >= light.intensity { continue }
                    sun = light
                }
            }
            let jitterFrame: Float = (motion != nil && settings.isTemporalStabilizationEnabled)
                ? screenSpaceReflectionPass.nextRayTracedJitterFrame() : -1
            uniforms.rtOptions = SIMD4<Float>(
                1,
                jitterFrame,
                (rayTracedFallback?.irradianceTexture != nil) ? 1 : 0,
                0)
            if let sun {
                let direction = sun.direction.normalized()
                uniforms.rtSunDirection = SIMD4<Float>(direction.x, direction.y, direction.z, 1)
                uniforms.rtSunColor = SIMD4<Float>(
                    sun.color.x * sun.intensity, sun.color.y * sun.intensity, sun.color.z * sun.intensity, 0)
            }
            let ambient = frameUniforms.ambientColorAndLightCount
            uniforms.rtAmbient = SIMD4<Float>(ambient.x, ambient.y, ambient.z, 0)
        }

        // 3) Temporally stabilized path (live TAA frames): trace to the dedicated
        //    reflection target, accumulate over the velocity-reprojected history, composite. Any
        //    failure falls through to the direct path — stabilization is lost, reflections are not.
        if let motion, settings.isTemporalStabilizationEnabled,
           screenSpaceReflectionPass.encodeTemporalReflections(
               colorSource: colorSource,
               sceneColor: colorTexture,
               motion: motion,
               uniforms: uniforms,
               feedback: temporalFeedback,
               rayTracedFallback: rayTracedFallback,
               commandBuffer: commandBuffer) {
            stats.usedScreenSpaceReflectionTemporal = true
            return
        }

        // 3b) Direct path: ray-march reflections, additively blended into the scene color.
        let ssrDescriptor = MTLRenderPassDescriptor()
        ssrDescriptor.colorAttachments[0].texture = colorTexture
        ssrDescriptor.colorAttachments[0].loadAction = .load
        ssrDescriptor.colorAttachments[0].storeAction = .store
        if let ssrEncoder = commandBuffer.makeRenderCommandEncoder(descriptor: ssrDescriptor) {
            screenSpaceReflectionPass.encodeReflections(
                colorSource: colorSource,
                uniforms: uniforms,
                rayTracedFallback: rayTracedFallback,
                encoder: ssrEncoder)
            ssrEncoder.endEncoding()
        }
    }

    /// Traces this frame's reflections for the forward pass that follows against the reflection surface
    /// the velocity pass drew, with no prepass. `viewProjection` must be the jitter-free one that pass
    /// drew with. Returns `nil`, having encoded nothing, until a frame has left a color to reflect.
    func encodeInjectedReflections(
        surface: MTLTexture,
        depth: MTLTexture,
        frameWidth: Int,
        frameHeight: Int,
        viewProjection: Matrix4x4,
        cameraPosition: Vector3,
        ditherFrame: Float,
        commandBuffer: MTLCommandBuffer
    ) -> MTLTexture? {
        let (width, height) = MetalScreenSpaceReflectionPass.injectionSize(width: frameWidth, height: frameHeight)
        guard screenSpaceReflectionPass.hasPreviousColor else { return nil }
        return screenSpaceReflectionPass.encodeInjection(
            uniforms: injectedReflectionTraceUniforms(
                viewProjection: viewProjection, cameraPosition: cameraPosition, ditherFrame: ditherFrame),
            width: width, height: height, surface: (surface, depth), commandBuffer: commandBuffer)
    }

    /// Draws the reflection prepass and traces this frame's reflections for the forward pass that follows.
    /// Returns `nil`, having encoded nothing, until a frame has left a color to reflect.
    func encodeInjectedReflections(
        snapshot: RenderFrameSnapshot,
        frameUniforms: GPUFrameUniforms,
        frameWidth: Int,
        frameHeight: Int,
        viewProjection: Matrix4x4,
        cameraPosition: Vector3,
        ditherFrame: Float,
        environment: MetalForwardRenderPass.EnvironmentBindings,
        shadows: MetalForwardRenderPass.ShadowBindings,
        options: MetalForwardRenderPass.RenderOptions,
        frameSlot: Int,
        commandBuffer: MTLCommandBuffer,
        stats: inout RendererStats
    ) -> MTLTexture? {
        let (width, height) = MetalScreenSpaceReflectionPass.injectionSize(width: frameWidth, height: frameHeight)
        guard screenSpaceReflectionPass.hasPreviousColor,
              let pipeline = screenSpaceReflectionPass.injectionPrepassPipeline,
              let targets = screenSpaceReflectionPass.gBufferTargets(width: width, height: height),
              let encoder = commandBuffer.makeRenderCommandEncoder(
                  descriptor: screenSpaceReflectionPass.makeGBufferRenderPassDescriptor(
                      color: targets.color, depth: targets.depth)) else {
            return nil
        }

        var prepassUniforms = frameUniforms
        encoder.label = "Reflection Prepass"
        forwardPass.encodeForwardPass(
            snapshot: snapshot,
            frameUniforms: &prepassUniforms,
            pipeline: pipeline,
            transparentPipeline: pipeline,
            viewportSize: CGSize(width: width, height: height),
            drawsViewportGrid: false,
            environment: environment,
            shadows: shadows,
            options: options,
            encoder: encoder,
            commandBuffer: commandBuffer,
            stats: &stats,
            frameSlot: frameSlot,
            layerMode: .opaqueOnly,
            sampleCount: 1,
            bindsFragmentResources: false)
        encoder.endEncoding()

        return screenSpaceReflectionPass.encodeInjection(
            uniforms: injectedReflectionTraceUniforms(
                viewProjection: viewProjection, cameraPosition: cameraPosition, ditherFrame: ditherFrame),
            width: width, height: height, commandBuffer: commandBuffer)
    }

    /// The injected trace's uniforms for a G-buffer drawn through `viewProjection`.
    private func injectedReflectionTraceUniforms(
        viewProjection: Matrix4x4,
        cameraPosition: Vector3,
        ditherFrame: Float
    ) -> GPUReflectionTraceUniforms {
        let settings = screenSpaceReflection
        return GPUReflectionTraceUniforms(
            viewProj: viewProjection.metalSIMD,
            invViewProj: viewProjection.inverse.metalSIMD,
            previousViewProj: viewProjection.metalSIMD,
            cameraPos: SIMD4<Float>(cameraPosition.x, cameraPosition.y, cameraPosition.z, 1),
            params0: SIMD4<Float>(
                settings.intensity, settings.maxRayDistance, settings.thickness, settings.maxRoughness),
            params1: SIMD4<Float>(
                settings.edgeFade, Float(settings.stepCount), settings.coneBlurStrength, ditherFrame))
    }

    /// Encodes the shared content shadow plan, then returns bindings containing the just-produced
    /// spot matrices and textures. Consumers cannot accidentally snapshot last frame's output.
    /// `probeCycles` bounds this frame's probe-volume update cycles: one per live frame keeps the
    /// viewport responsive, the offscreen still runs them all.
    func encodeShadows(plan: RasterContentPlan, live: Bool = false, frameSlot: Int, probeCycles: Int = 1,
                       lightmapBudget: MetalLightmapPass.Budget? = nil,
                       commandBuffer: MTLCommandBuffer, stats: inout RendererStats)
        -> MetalForwardRenderPass.ShadowBindings {
        if !plan.rayTracedShadows.isActive || !plan.snapshot.settings.shadowSettings.cachesRayTracedShadowsOnSurfaces {
            rtShadowPass?.surfaceCache.invalidate()
        }
        encodeShadows(snapshot: plan.snapshot, shadowFrame: plan.shadowFrame,
                      shadowStage: plan.shadowStage, frameSlot: frameSlot,
                      commandBuffer: commandBuffer, stats: &stats)
        // A live light scrub changes neither the receivers nor the GI settings. Keep the last
        // indirect bindings while direct illumination follows the gesture.
        if !live || !plan.snapshot.settings.shadowSettings.isPreviewingLightChange {
            encodeProbeVolume(snapshot: plan.snapshot, environment: plan.environment, maxCycles: probeCycles,
                              commandBuffer: commandBuffer, stats: &stats)
            let lightmapSettings = plan.snapshot.settings.lightmap
            encodeLightmap(snapshot: plan.snapshot, environment: plan.environment,
                           budget: lightmapBudget ?? .milliseconds(lightmapSettings.frameBudgetMilliseconds),
                           commandBuffer: commandBuffer, stats: &stats)
        }
        return forwardShadowBindings(for: plan.shadowStage,
                                     rtShadowLayers: plan.rayTracedShadows.layerForLightIndex)
    }

    /// Updates the probe volume when its settings are active and its inputs changed. The traced scene
    /// is prepared only when a cycle actually runs, so settled probes cost nothing here.
    func encodeProbeVolume(snapshot: RenderFrameSnapshot,
                           environment: MetalForwardRenderPass.EnvironmentBindings,
                           maxCycles: Int,
                           commandBuffer: MTLCommandBuffer,
                           stats: inout RendererStats) {
        let settings = snapshot.settings.probeVolume
        let ambient = snapshot.ambientLight
        let environmentDiffuse = forwardPass.environmentLightingUniforms(from: snapshot.environment).diffuse
        let sky = SIMD4<Float>(ambient.x + max(environmentDiffuse.x, 0),
                               ambient.y + max(environmentDiffuse.y, 0),
                               ambient.z + max(environmentDiffuse.z, 0), 0)
        let casterGeneration = settings.isActive ? shadowCasterGeneration(snapshot) : 0
        let coordinator = pathTracerCoordinator
        probeVolumePass.update(
            settings: settings,
            snapshot: snapshot,
            environment: environment,
            sky: sky,
            casterGeneration: casterGeneration,
            maxCycles: maxCycles,
            traceResources: {
                guard let sceneSnapshot = snapshot.rayTracedSceneSnapshot else { return nil }
                return coordinator.prepareRasterRTReflectionResourcesIfNeeded(
                    snapshot: sceneSnapshot, commandBuffer: commandBuffer)
            },
            commandBuffer: commandBuffer,
            stats: &stats)
    }

    /// Bakes the scene lightmap within `budget` when it is on and work remains. The traced scene is
    /// prepared only when the bake runs, so a settled lightmap costs nothing here.
    func encodeLightmap(snapshot: RenderFrameSnapshot,
                        environment: MetalForwardRenderPass.EnvironmentBindings,
                        budget: MetalLightmapPass.Budget,
                        commandBuffer: MTLCommandBuffer,
                        stats: inout RendererStats) {
        let settings = snapshot.settings.lightmap
        let ambient = snapshot.ambientLight
        let environmentDiffuse = forwardPass.environmentLightingUniforms(from: snapshot.environment).diffuse
        let sky = SIMD4<Float>(ambient.x + max(environmentDiffuse.x, 0),
                               ambient.y + max(environmentDiffuse.y, 0),
                               ambient.z + max(environmentDiffuse.z, 0), 0)
        let casterGeneration = settings.isEnabled ? shadowCasterGeneration(snapshot) : 0
        let coordinator = pathTracerCoordinator
        lightmapPass.update(
            settings: settings,
            snapshot: snapshot,
            environment: environment,
            sky: sky,
            casterGeneration: casterGeneration,
            budget: budget,
            accelerationFrame: {
                guard let sceneSnapshot = snapshot.rayTracedSceneSnapshot else { return nil }
                return coordinator.prepareRasterRTAccelerationFrameIfNeeded(
                    snapshot: sceneSnapshot, commandBuffer: commandBuffer)
            },
            commandBuffer: commandBuffer,
            stats: &stats)
    }

    func encodeShadows(
        snapshot: RenderFrameSnapshot,
        shadowFrame: MetalShadowFrame,
        shadowStage: RasterShadowStagePlan,
        frameSlot: Int,
        commandBuffer: MTLCommandBuffer,
        stats: inout RendererStats
    ) {
        let shadowSettings = shadowStage.settings
        let cachesShadows = shadowStage.cacheStaticShadows
        let needsCasterGeneration = (cachesShadows && !shadowStage.spotLights.isEmpty)
            || (shadowSettings.skyOcclusion.isEnabled && shadowSettings.skyOcclusion.shelteredChannels == nil)
        let casterGeneration = needsCasterGeneration ? shadowCasterGeneration(snapshot) : 0
        spotShadowPass.cacheStaticShadows = cachesShadows
        spotShadowPass.render(snapshot: snapshot, lights: shadowStage.spotLights,
                              casterGeneration: casterGeneration,
                              commandBuffer: commandBuffer, resourceCache: resourceCache, stats: &stats)
        skyOcclusionPass.render(snapshot: snapshot,
                                settings: shadowSettings.skyOcclusion,
                                casterGeneration: casterGeneration,
                                commandBuffer: commandBuffer, resourceCache: resourceCache, stats: &stats)

        if shadowFrame.isEnabled && shadowSettings.isEnabled {
            shadowPass.render(
                snapshot: snapshot,
                shadowFrame: shadowFrame,
                settings: shadowSettings,
                frameSlot: frameSlot,
                reusesTexels: shadowStage.reusesCascadeTexels,
                commandBuffer: commandBuffer,
                resourceCache: resourceCache,
                stats: &stats
            )
        }

        // Point-light cube shadows. Slice bindings are carried by RasterShadowStagePlan, not renderer state.
        pointShadowPass.cacheStaticShadows = shadowStage.cacheStaticShadows
        pointShadowPass.render(snapshot: snapshot, lights: shadowStage.pointLights,
                               casterGeneration: shadowStage.cacheStaticShadows && !shadowStage.pointLights.isEmpty
                                   ? shadowCasterGeneration(snapshot) : 0,
                               commandBuffer: commandBuffer, resourceCache: resourceCache, stats: &stats)

    }

    private func shadowCasterGeneration(_ snapshot: RenderFrameSnapshot) -> UInt64 {
        shadowPass.casterGeneration(of: snapshot)
    }

    /// What ``encodeEditorChrome`` needs from its depth texture this frame.
    func editorChromeDepthUse(settings: RenderFrameSettingsSnapshot) -> EditorChromeDepthUse {
        EditorChromeDepthUse(
            highlights: settings.objectHighlights,
            outlines: settings.objectOutlines,
            overlays: settings.viewportOverlays,
            overlaysHaveWork: viewportOverlayPass.hasWork(
                settings: settings.viewportOverlays,
                handles: settings.handles
            )
        )
    }

    /// Draws selection and overlays over resolved color/depth from captured settings. Wire resources
    /// were prepared before worker handoff; this stage never walks live selection or scene state.
    func encodeEditorChrome(
        snapshot: RenderFrameSnapshot,
        frameUniforms: GPUFrameUniforms,
        viewProjectionMatrix: Matrix4x4,
        drawableTexture: MTLTexture,
        depthTexture: MTLTexture?,
        drawableSize: CGSize,
        frameSlot: Int,
        commandBuffer: MTLCommandBuffer,
        stats: inout RendererStats
    ) {
        // Under the outline, so the outline of a highlighted object keeps its colour.
        selectionOutlinePass.renderHighlight(
            settings: snapshot.settings.objectHighlights,
            snapshot: snapshot,
            frameUniforms: frameUniforms,
            drawableTexture: drawableTexture,
            depthTexture: depthTexture,
            drawableSize: drawableSize,
            commandBuffer: commandBuffer,
            resourceCache: resourceCache,
            stats: &stats
        )

        selectionOutlinePass.render(
            settings: snapshot.settings.objectOutlines,
            snapshot: snapshot,
            frameUniforms: frameUniforms,
            drawableTexture: drawableTexture,
            depthTexture: depthTexture,
            drawableSize: drawableSize,
            commandBuffer: commandBuffer,
            resourceCache: resourceCache,
            stats: &stats
        )

        selectionWirePass.render(
            settings: snapshot.settings.objectOutlines,
            snapshot: snapshot,
            frameUniforms: frameUniforms,
            drawableTexture: drawableTexture,
            depthTexture: depthTexture,
            drawableSize: drawableSize,
            commandBuffer: commandBuffer
        )

        if viewportOverlayPass.hasWork(
               settings: snapshot.settings.viewportOverlays,
               handles: snapshot.settings.handles
           ),
           let overlayEncoder = Self.makeDrawableLoadRenderCommandEncoder(
            drawableTexture: drawableTexture,
            depthTexture: depthTexture,
            commandBuffer: commandBuffer
        ) {
            viewportOverlayPass.render(
                settings: snapshot.settings.viewportOverlays,
                handles: snapshot.settings.handles,
                frameUniforms: frameUniforms,
                viewProjectionMatrix: viewProjectionMatrix,
                drawableSize: drawableSize,
                frameSlot: frameSlot,
                depthReadOnlyState: forwardPass.depthReadOnlyState,
                depthAlwaysReadOnlyState: forwardPass.depthAlwaysReadOnlyState,
                encoder: overlayEncoder
            )
            overlayEncoder.endEncoding()
        }
    }

    nonisolated static func makeDrawableLoadRenderCommandEncoder(
        drawableTexture: MTLTexture,
        depthTexture: MTLTexture?,
        commandBuffer: MTLCommandBuffer
    ) -> MTLRenderCommandEncoder? {
        let descriptor = makeDrawableLoadRenderPassDescriptor(
            drawableTexture: drawableTexture,
            depthTexture: depthTexture
        )
        return commandBuffer.makeRenderCommandEncoder(descriptor: descriptor)
    }

    nonisolated static func makeDrawableLoadRenderPassDescriptor(
        drawableTexture: MTLTexture,
        depthTexture: MTLTexture?
    ) -> MTLRenderPassDescriptor {
        let descriptor = MTLRenderPassDescriptor()
        descriptor.colorAttachments[0].texture = drawableTexture
        descriptor.colorAttachments[0].loadAction = .load
        descriptor.colorAttachments[0].storeAction = .store
        if let depthTexture {
            descriptor.depthAttachment.texture = depthTexture
            descriptor.depthAttachment.loadAction = .load
            descriptor.depthAttachment.storeAction = .store
        }
        return descriptor
    }

    /// Returns the mask only after depth/RT encoding succeeds. Missing acceleration or pipeline keeps
    /// the documented shadow-map fallback. All bindings and light decisions belong to this frame.
    func encodeRayTracedShadowMask(
        plan: RasterRTShadowPlan,
        incremental: Bool = false,
        snapshot: RenderFrameSnapshot,
        environment: MetalForwardRenderPass.EnvironmentBindings,
        shadows: MetalForwardRenderPass.ShadowBindings,
        options: MetalForwardRenderPass.RenderOptions,
        viewProjection: simd_float4x4,
        width: Int,
        height: Int,
        frameSlot: Int,
        displayInterval: CFTimeInterval = 0,
        isCameraMoving: Bool = false,
        commandBuffer: MTLCommandBuffer,
        stats: inout RendererStats
    ) -> (mask: MTLTexture, layerCount: Int, charts: MetalLightmapPass.Charts?, regions: SurfaceShadowRegions?,
          skyLayer: Int?, skyWeight: Float)? {
        guard plan.isActive, let rtShadowPass, rtShadowPass.isSupported, width > 0, height > 0,
              let sceneSnapshot = snapshot.rayTracedSceneSnapshot else {
            return nil
        }

        let preview = incremental && snapshot.settings.shadowSettings.isPreviewingLightChange
        if snapshot.settings.shadowSettings.cachesRayTracedShadowsOnSurfaces {
            let coordinator = pathTracerCoordinator
            guard let cached = rtShadowPass.surfaceCache.encode(
                scene: sceneSnapshot, settings: snapshot.settings.lightmap, incremental: incremental,
                preview: preview, fade: incremental && snapshot.settings.shadowSettings.fadesSurfaceShadows,
                sharedOrder: lightmapPass.activeChartOrder,
                lights: plan.lights,
                sky: plan.tracesSkyOnSurfaces
                    ? SurfaceSky(snapshot.settings.shadowSettings.interiorDaylight)
                    : nil,
                casterGeneration: shadowCasterGeneration(snapshot),
                trace: MetalSurfaceShadowCache.TraceContext(
                    acceleration: {
                        coordinator.prepareSurfaceShadowAcceleration(snapshot: sceneSnapshot, inPortions: incremental,
                                                                     commandBuffer: commandBuffer)
                    },
                    commandBuffer: commandBuffer, displayInterval: displayInterval,
                    isCameraMoving: isCameraMoving, frameSize: SIMD2(width, height)),
                stats: &stats
            ) else { return nil }
            return (cached.mask, cached.hasLights ? plan.lights.count : 0, cached.charts, cached.regions,
                    cached.skyLayer, cached.skyWeight)
        }

        guard !preview, !plan.lights.isEmpty else { return nil }
        // Shared acceleration structure (same builder as the path tracer). No RT lights → never called.
        guard let accelerationFrame = pathTracerCoordinator.prepareRasterRTAccelerationIfNeeded(
            snapshot: sceneSnapshot, commandBuffer: commandBuffer, stats: &stats
        ) else {
            return nil
        }

        guard let depthTexture = rasterTargets.updateRTShadowDepthTexture(width: width, height: height),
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
            environment: environment,
            shadows: shadows,
            options: options
        )
        forwardPass.encodeDepthPrepass(
            snapshot: snapshot,
            frameUniforms: &depthFrameUniforms,
            pipeline: depthPipeline,
            cutoutPipeline: forwardDepthOnlyCutoutPipeline,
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
        return (mask, plan.lights.count, nil, nil, nil, 1)
    }
}

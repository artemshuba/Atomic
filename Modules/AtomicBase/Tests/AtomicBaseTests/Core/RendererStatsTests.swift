import MetalKit
import XCTest
import AtomicBase

final class RendererStatsTests: XCTestCase {
    func testRenderConfigurationDefaultsToSRGBOutputWithLinearClearColor() {
        let configuration = RenderConfiguration()

        XCTAssertEqual(configuration.colorFormat, .sdr)
        XCTAssertEqual(configuration.renderMode, .realtime)
        XCTAssertEqual(configuration.pathTracerBackend, .automatic)
        XCTAssertEqual(configuration.pathTracerSettings.upscalerMode, .native)
        XCTAssertEqual(configuration.debugViewMode, .shaded)
        XCTAssertNil(configuration.qualityPreset)
        XCTAssertEqual(configuration.exposure, 0)
        XCTAssertEqual(configuration.toneMappingMode, .none)
        XCTAssertTrue(configuration.specularAntialiasing.isEnabled)
        XCTAssertEqual(configuration.specularAntialiasing.strength, 0.5, accuracy: 0.000001)
        XCTAssertEqual(configuration.specularAntialiasing.maxRoughnessIncrease, 0.25, accuracy: 0.000001)
        XCTAssertTrue(configuration.shadowSettings.isEnabled)
        XCTAssertEqual(configuration.shadowSettings.mapSize, 2048)
        XCTAssertEqual(configuration.shadowSettings.depthBias, RendererShadowSettings.defaultDepthBias)
        XCTAssertEqual(configuration.shadowSettings.slopeDepthBias, RendererShadowSettings.defaultSlopeDepthBias)
        XCTAssertEqual(configuration.shadowSettings.strength, 0.85, accuracy: 0.000001)
        XCTAssertEqual(configuration.clearColor.red, 0.005981, accuracy: 0.000001)
        XCTAssertEqual(configuration.clearColor.green, 0.005981, accuracy: 0.000001)
        XCTAssertEqual(configuration.clearColor.blue, 0.008540, accuracy: 0.000001)
        XCTAssertEqual(configuration.clearColor.alpha, 1.0)
    }

    func testRenderConfigurationCanAcceptLinearClearColor() {
        let configuration = RenderConfiguration(
            clearColor: LinearRGBA(red: 0.2, green: 0.3, blue: 0.4, alpha: 1),
            clearColorEncoding: .linear,
            colorFormat: .sdrLinear,
            renderMode: .pathTracer,
            pathTracerBackend: .compute,
            debugViewMode: .normals,
            qualityPreset: nil,
            exposure: 0.75,
            toneMappingMode: .acesApproximation,
            shadowSettings: RendererShadowSettings(
                isEnabled: false,
                mapSize: 4096,
                depthBias: 0.4,
                slopeDepthBias: 0.6,
                strength: 0.5
            )
        )

        XCTAssertEqual(configuration.colorFormat, .sdrLinear)
        XCTAssertEqual(configuration.renderMode, .pathTracer)
        XCTAssertEqual(configuration.pathTracerBackend, .compute)
        XCTAssertEqual(configuration.debugViewMode, .normals)
        XCTAssertNil(configuration.qualityPreset)
        XCTAssertEqual(configuration.exposure, 0.75)
        XCTAssertEqual(configuration.toneMappingMode, .acesApproximation)
        XCTAssertFalse(configuration.shadowSettings.isEnabled)
        XCTAssertEqual(configuration.shadowSettings.mapSize, 4096)
        XCTAssertEqual(configuration.shadowSettings.depthBias, 0.4, accuracy: 0.000001)
        XCTAssertEqual(configuration.shadowSettings.slopeDepthBias, 0.6, accuracy: 0.000001)
        XCTAssertEqual(configuration.shadowSettings.strength, 0.5, accuracy: 0.000001)
        XCTAssertEqual(configuration.clearColor.red, 0.2, accuracy: 0.000001)
        XCTAssertEqual(configuration.clearColor.green, 0.3, accuracy: 0.000001)
        XCTAssertEqual(configuration.clearColor.blue, 0.4, accuracy: 0.000001)
    }

    func testRendererShadowSettingsSanitizeValues() {
        let settings = RendererShadowSettings(
            isEnabled: true,
            mapSize: 3000,
            depthBias: -1,
            slopeDepthBias: 10,
            strength: 2
        )

        XCTAssertTrue(settings.isEnabled)
        XCTAssertEqual(settings.mapSize, 2048)
        XCTAssertEqual(settings.depthBias, 0)
        XCTAssertEqual(settings.slopeDepthBias, 4)
        XCTAssertEqual(RendererShadowSettings(depthBias: 20).depthBias, 8)
        XCTAssertEqual(settings.strength, 1)
    }

    func testViewportGridSettingsExposeVisibilityMode() {
        let defaultSettings = RendererViewportGridSettings()
        XCTAssertEqual(defaultSettings.visibility, .twoSided)
        XCTAssertEqual(defaultSettings.elevation, 0)
        XCTAssertEqual(defaultSettings.minorLineWidthPixels, 0.8, accuracy: 0.000001)
        XCTAssertEqual(defaultSettings.majorLineWidthPixels, 1.25, accuracy: 0.000001)
        XCTAssertEqual(defaultSettings.axisLineWidthPixels, 1.4, accuracy: 0.000001)
        XCTAssertEqual(defaultSettings.fadeStartDistance, 0)
        XCTAssertEqual(defaultSettings.fadeEndDistance, 0)

        let topOnlySettings = RendererViewportGridSettings(isEnabled: true,
                                                           visibility: .topSideOnly,
                                                           elevation: -0.01,
                                                           minorLineWidthPixels: 0.5,
                                                           majorLineWidthPixels: 1.5,
                                                           axisLineWidthPixels: 2,
                                                           fadeStartDistance: 10,
                                                           fadeEndDistance: 30)
        XCTAssertEqual(topOnlySettings.visibility, .topSideOnly)
        XCTAssertEqual(topOnlySettings.elevation, -0.01, accuracy: 0.000001)
        XCTAssertEqual(topOnlySettings.minorLineWidthPixels, 0.5, accuracy: 0.000001)
        XCTAssertEqual(topOnlySettings.majorLineWidthPixels, 1.5, accuracy: 0.000001)
        XCTAssertEqual(topOnlySettings.axisLineWidthPixels, 2, accuracy: 0.000001)
        XCTAssertEqual(topOnlySettings.fadeStartDistance, 10)
        XCTAssertEqual(topOnlySettings.fadeEndDistance, 30)

        let invalidFade = RendererViewportGridSettings(fadeStartDistance: 10,
                                                       fadeEndDistance: 5)
        XCTAssertEqual(invalidFade.fadeStartDistance, 0)
        XCTAssertEqual(invalidFade.fadeEndDistance, 0)
    }

    func testMaterialGridSettingsClampInvalidValues() {
        let settings = MaterialGridSettings(spacing: -2,
                                            majorLineEvery: 0,
                                            minorAlpha: -1,
                                            majorAlpha: 2,
                                            axisAlpha: 3,
                                            minorLineWidthPixels: -1,
                                            majorLineWidthPixels: -2,
                                            axisLineWidthPixels: -3,
                                            fadeStartDistance: 10,
                                            fadeEndDistance: 5)

        XCTAssertEqual(settings.spacing, 0.001, accuracy: 0.000001)
        XCTAssertEqual(settings.majorLineEvery, 1)
        XCTAssertEqual(settings.minorAlpha, 0)
        XCTAssertEqual(settings.majorAlpha, 1)
        XCTAssertEqual(settings.axisAlpha, 1)
        XCTAssertEqual(settings.minorLineWidthPixels, 0)
        XCTAssertEqual(settings.majorLineWidthPixels, 0)
        XCTAssertEqual(settings.axisLineWidthPixels, 0)
        XCTAssertEqual(settings.fadeStartDistance, 0)
        XCTAssertEqual(settings.fadeEndDistance, 0)
    }

    func testRenderConfigurationAppliesQualityPresetSettingsWhenProvided() {
        let configuration = RenderConfiguration(
            qualityPreset: .quality,
            exposure: -2,
            toneMappingMode: .acesApproximation,
            shadowSettings: RendererShadowSettings(
                isEnabled: false,
                mapSize: 1024,
                depthBias: 3,
                slopeDepthBias: 3,
                strength: 0.1
            )
        )

        XCTAssertEqual(configuration.qualityPreset, .quality)
        XCTAssertEqual(configuration.exposure, -2)
        XCTAssertEqual(configuration.toneMappingMode, .acesApproximation)
        XCTAssertTrue(configuration.shadowSettings.isEnabled)
        XCTAssertEqual(configuration.shadowSettings.mapSize, 4096)
        XCTAssertEqual(configuration.shadowSettings.depthBias, RendererQualityPreset.quality.settings.shadowSettings.depthBias)
        XCTAssertEqual(configuration.shadowSettings.slopeDepthBias, RendererQualityPreset.quality.settings.shadowSettings.slopeDepthBias)
        XCTAssertEqual(configuration.shadowSettings.strength, 0.85, accuracy: 0.000001)
        XCTAssertEqual(configuration.pathTracerSettings.denoiseStrength, 0.55, accuracy: 0.000001)
        XCTAssertEqual(
            configuration.pathTracerSettings.materialTextureBindingLimit,
            RendererPathTracerSettings.maximumMaterialTextureBindings
        )
    }

    func testMetalFXUpscaledPresetEnablesSpatialUpscaling() {
        // The "MetalFX Upscaled" preset is the one tier that turns the path-tracer upscaler on,
        // so picking it in the UI engages MetalFX spatial. The other tiers stay at native.
        XCTAssertEqual(RendererQualityPreset.upscaled.settings.pathTracerSettings.upscalerMode, .spatial)
        XCTAssertEqual(RendererQualityPreset.performance.settings.pathTracerSettings.upscalerMode, .native)
        XCTAssertEqual(RendererQualityPreset.balanced.settings.pathTracerSettings.upscalerMode, .native)
        XCTAssertEqual(RendererQualityPreset.quality.settings.pathTracerSettings.upscalerMode, .native)
    }

    func testPathTracerSettingsSanitizeValues() {
        let low = RendererPathTracerSettings(
            denoiseStrength: -1,
            materialTextureBindingLimit: 0,
            materialTextureAtlasByteBudget: 0,
            upscalerMode: .spatial
        )
        let high = RendererPathTracerSettings(
            denoiseStrength: 2,
            materialTextureBindingLimit: 10_000,
            materialTextureAtlasByteBudget: 64 * 1024 * 1024 * 1024
        )

        XCTAssertEqual(low.denoiseStrength, 0)
        XCTAssertEqual(low.materialTextureBindingLimit, 1)
        XCTAssertEqual(low.materialTextureAtlasByteBudget, RendererPathTracerSettings.minimumMaterialTextureAtlasByteBudget)
        XCTAssertEqual(low.upscalerMode, .spatial)
        XCTAssertEqual(high.denoiseStrength, 1)
        XCTAssertEqual(high.materialTextureBindingLimit, RendererPathTracerSettings.maximumMaterialTextureBindings)
        XCTAssertEqual(high.materialTextureAtlasByteBudget, RendererPathTracerSettings.maximumMaterialTextureAtlasByteBudget)
        XCTAssertEqual(high.upscalerMode, .native)
        XCTAssertEqual(
            RendererPathTracerSettings().materialTextureAtlasByteBudget,
            RendererPathTracerSettings.defaultMaterialTextureAtlasByteBudget)
        XCTAssertEqual(RendererPathTracerSettings.defaultMaterialTextureAtlasByteBudget, 512 * 1024 * 1024)
    }

    func testSamplingBudgetSanitizesAndReportsSampleTarget() {
        // Sample counts clamp to >= 1; a non-positive time budget falls back to 8 ms.
        XCTAssertEqual(RendererSamplingBudget.fixedSamples(-5).sanitized(), .fixedSamples(1))
        XCTAssertEqual(RendererSamplingBudget.convergeTo(samples: 0).sanitized(), .convergeTo(samples: 1))
        XCTAssertEqual(RendererSamplingBudget.timeBudget(milliseconds: -3).sanitized(), .timeBudget(milliseconds: 8))

        // sampleTarget drives the live accumulation loop.
        XCTAssertEqual(RendererSamplingBudget.fixedSamples(1).sampleTarget, 1)
        XCTAssertEqual(RendererSamplingBudget.convergeTo(samples: 512).sampleTarget, 512)
        // .timeBudget paces the live loop by wall-clock; `sampleTarget` is only the fallback cap it
        // reports to consumers that cannot pace by time (e.g. an offline still render).
        XCTAssertEqual(
            RendererSamplingBudget.timeBudget(milliseconds: 8).sampleTarget,
            RendererSamplingBudget.timeBudgetFallbackSamples
        )
    }

    func testSamplingBudgetWantsMoreSamplesPolicy() {
        // No preview yet (0 samples): never request more, regardless of budget.
        XCTAssertFalse(RendererSamplingBudget.fixedSamples(4).wantsMoreSamples(
            sampleCount: 0, convergenceElapsedMilliseconds: nil))
        XCTAssertFalse(RendererSamplingBudget.timeBudget(milliseconds: 16).wantsMoreSamples(
            sampleCount: 0, convergenceElapsedMilliseconds: 0))

        // Sample-paced modes accumulate up to the target and ignore elapsed time.
        XCTAssertTrue(RendererSamplingBudget.fixedSamples(4).wantsMoreSamples(
            sampleCount: 3, convergenceElapsedMilliseconds: 9_999))
        XCTAssertFalse(RendererSamplingBudget.fixedSamples(4).wantsMoreSamples(
            sampleCount: 4, convergenceElapsedMilliseconds: nil))
        XCTAssertTrue(RendererSamplingBudget.convergeTo(samples: 64).wantsMoreSamples(
            sampleCount: 63, convergenceElapsedMilliseconds: nil))
        XCTAssertFalse(RendererSamplingBudget.convergeTo(samples: 64).wantsMoreSamples(
            sampleCount: 64, convergenceElapsedMilliseconds: nil))

        // .timeBudget paces purely by elapsed wall-clock: keep going under budget, stop once over.
        let sixteenMs = RendererSamplingBudget.timeBudget(milliseconds: 16)
        XCTAssertTrue(sixteenMs.wantsMoreSamples(sampleCount: 5, convergenceElapsedMilliseconds: 10))
        XCTAssertFalse(sixteenMs.wantsMoreSamples(sampleCount: 5, convergenceElapsedMilliseconds: 20))
        // Unknown elapsed (first frame of a convergence) keeps going; the next frame supplies timing.
        XCTAssertTrue(sixteenMs.wantsMoreSamples(sampleCount: 1, convergenceElapsedMilliseconds: nil))
        // It is time-bounded, not sample-bounded: well past the fallback cap but still under time.
        XCTAssertTrue(sixteenMs.wantsMoreSamples(
            sampleCount: RendererSamplingBudget.timeBudgetFallbackSamples + 1000,
            convergenceElapsedMilliseconds: 5))
    }

    func testPathTracerSettingsDefaultsStayBackwardCompatible() {
        // Defaults must reproduce the renderer's historical behaviour exactly.
        let defaults = RendererPathTracerSettings()
        XCTAssertEqual(defaults.samplingBudget, .convergeTo(samples: 256))
        XCTAssertEqual(defaults.russianRouletteStartBounce, 2)
    }

    func testPathTracerSettingsClampRussianRouletteToBounceRange() {
        XCTAssertEqual(
            RendererPathTracerSettings(maxBounces: 3, russianRouletteStartBounce: 10).russianRouletteStartBounce,
            3
        )
        XCTAssertEqual(RendererPathTracerSettings(russianRouletteStartBounce: 0).russianRouletteStartBounce, 1)
    }

    func testPathTracerPresetsCarryDocumentedConfig() {
        let realtime = RendererPathTracerSettings.realtime
        let balanced = RendererPathTracerSettings.balanced
        let production = RendererPathTracerSettings.productionStill

        XCTAssertEqual(realtime.upscalerMode, .spatial)
        XCTAssertEqual(realtime.samplingBudget, .fixedSamples(1))
        XCTAssertEqual(balanced.upscalerMode, .native)
        XCTAssertEqual(balanced.samplingBudget.sampleTarget, 64)
        XCTAssertEqual(production.upscalerMode, .native)

        // Convergence and path depth increase from real-time toward production.
        XCTAssertLessThan(realtime.samplingBudget.sampleTarget, balanced.samplingBudget.sampleTarget)
        XCTAssertLessThan(balanced.samplingBudget.sampleTarget, production.samplingBudget.sampleTarget)
        XCTAssertLessThan(realtime.maxBounces, balanced.maxBounces)
        XCTAssertLessThan(balanced.maxBounces, production.maxBounces)
    }

    func testRendererQualityPresetsOrderTiersByIncreasingQuality() {
        // The contract is the *ordering* between tiers, not the exact tuning constants (which are
        // free to change). Higher tiers must sharpen shadows and give the path-tracer preview more
        // texture budget while leaning less on denoise.
        let performance = RendererQualityPreset.performance.settings
        let balanced = RendererQualityPreset.balanced.settings
        let quality = RendererQualityPreset.quality.settings

        XCTAssertLessThan(performance.shadowSettings.mapSize, balanced.shadowSettings.mapSize)
        XCTAssertLessThan(balanced.shadowSettings.mapSize, quality.shadowSettings.mapSize)
        // Depth biases are measured in each tier's own texels, so the same values shrink in metres as
        // the map sharpens; the tiers must not compensate by hand.
        for tier in [performance, quality] {
            XCTAssertEqual(tier.shadowSettings.depthBias, balanced.shadowSettings.depthBias)
            XCTAssertEqual(tier.shadowSettings.slopeDepthBias, balanced.shadowSettings.slopeDepthBias)
        }

        XCTAssertGreaterThan(
            performance.pathTracerSettings.denoiseStrength,
            balanced.pathTracerSettings.denoiseStrength
        )
        XCTAssertGreaterThan(
            balanced.pathTracerSettings.denoiseStrength,
            quality.pathTracerSettings.denoiseStrength
        )

        // Contract anchors: every tier draws every material's textures (the atlas's byte budget bounds
        // its memory, a count would drop materials), and shadow strength is intentionally constant
        // across tiers (a look choice, not a quality dial).
        for tier in [performance, balanced, quality, RendererQualityPreset.upscaled.settings] {
            XCTAssertEqual(
                tier.pathTracerSettings.materialTextureBindingLimit,
                RendererPathTracerSettings.maximumMaterialTextureBindings
            )
        }
        XCTAssertEqual(performance.shadowSettings.strength, balanced.shadowSettings.strength)
        XCTAssertEqual(balanced.shadowSettings.strength, quality.shadowSettings.strength)
    }

    func testRendererModeKeepsStableRawValues() {
        XCTAssertEqual(RendererMode.realtime.rawValue, "realtime")
        XCTAssertEqual(RendererMode.pathTracer.rawValue, "pathTracer")
    }

    func testRayTracingBackendKeepsStableRawValues() {
        XCTAssertEqual(RayTracingBackend.automatic.rawValue, "auto")
        XCTAssertEqual(RayTracingBackend.compute.rawValue, "compute")
        XCTAssertEqual(RayTracingBackend.hardware.rawValue, "hardware")
    }

    func testRendererUpscalerModeKeepsStableRawValues() {
        XCTAssertEqual(RendererUpscalerMode.native.rawValue, "native")
        XCTAssertEqual(RendererUpscalerMode.spatial.rawValue, "spatial")
        XCTAssertEqual(RendererUpscalerMode.temporal.rawValue, "temporal")
        XCTAssertEqual(RendererUpscalerMode.temporalDenoised.rawValue, "temporalDenoised")
    }

    func testRendererDebugViewModesKeepShaderRawValues() {
        XCTAssertEqual(RendererDebugViewMode.shaded.rawValue, 0)
        XCTAssertEqual(RendererDebugViewMode.albedo.rawValue, 1)
        XCTAssertEqual(RendererDebugViewMode.normals.rawValue, 2)
        XCTAssertEqual(RendererDebugViewMode.uv.rawValue, 3)
        XCTAssertEqual(RendererDebugViewMode.lightingOnly.rawValue, 4)
        XCTAssertEqual(RendererDebugViewMode.shadows.rawValue, 5)
        XCTAssertEqual(RendererDebugViewMode.roughness.rawValue, 6)
        XCTAssertEqual(RendererDebugViewMode.metallic.rawValue, 7)
        XCTAssertEqual(RendererDebugViewMode.specular.rawValue, 8)
        XCTAssertEqual(RendererDebugViewMode.ambientOcclusion.rawValue, 9)
    }

    func testRendererStatsDefaultsRepresentNoRenderedFrame() {
        let stats = RendererStats()

        XCTAssertEqual(stats.frameIndex, 0)
        XCTAssertEqual(stats.frameStatus, .idle)
        XCTAssertFalse(stats.didRenderFrame)
        XCTAssertEqual(stats.framesPerSecond, 0)
        XCTAssertEqual(stats.cpuFrameTimeSeconds, 0)
        XCTAssertEqual(stats.cpuAverageFrameTimeSeconds, 0)
        XCTAssertEqual(stats.cpuMinimumFrameTimeSeconds, 0)
        XCTAssertEqual(stats.cpuMaximumFrameTimeSeconds, 0)
        XCTAssertEqual(stats.cpuDrawableWaitTimeSeconds, 0)
        XCTAssertEqual(stats.cpuFrameThrottleTimeSeconds, 0)
        XCTAssertEqual(stats.cpuEncodeTimeSeconds, 0)
        XCTAssertEqual(stats.cpuMainPreparationTimeSeconds, 0)
        XCTAssertEqual(stats.cpuMainCompletionTimeSeconds, 0)
        XCTAssertEqual(stats.cpuWorkerDrawableWaitTimeSeconds, 0)
        XCTAssertEqual(stats.cpuWorkerEncodeTimeSeconds, 0)
        XCTAssertEqual(stats.cpuActiveFrameTimeSeconds, 0)
        XCTAssertEqual(stats.gpuFrameTimeSeconds, 0)
        XCTAssertEqual(stats.drawCallCount, 0)
        XCTAssertEqual(stats.instancedDrawCallCount, 0)
        XCTAssertEqual(stats.forwardMeshDrawCallCount, 0)
        XCTAssertEqual(stats.drawnMeshInstanceCount, 0)
        XCTAssertEqual(stats.largestInstanceBatch, 0)
        XCTAssertEqual(stats.instanceBufferByteCount, 0)
        XCTAssertEqual(stats.instancingFallbackCount, 0)
        XCTAssertEqual(stats.culledMeshCount, 0)
        XCTAssertEqual(stats.drawnVertexCount, 0)
        XCTAssertEqual(stats.drawnTriangleCount, 0)
        XCTAssertEqual(stats.sceneVertexCount, 0)
        XCTAssertEqual(stats.sceneTriangleCount, 0)
        XCTAssertEqual(stats.meshUploadCount, 0)
        XCTAssertEqual(stats.meshBufferCacheCount, 0)
        XCTAssertEqual(stats.meshBufferMemoryByteCount, 0)
        XCTAssertEqual(stats.textureCacheHitCount, 0)
        XCTAssertEqual(stats.textureCacheMissCount, 0)
        XCTAssertEqual(stats.textureUploadCount, 0)
        XCTAssertEqual(stats.texturePruneCount, 0)
        XCTAssertEqual(stats.textureResourceCacheCount, 0)
        XCTAssertEqual(stats.textureResourceMemoryByteCount, 0)
        XCTAssertEqual(stats.transientRenderMemory, RendererTransientMemoryStats())
        XCTAssertEqual(stats.transientRenderMemoryByteCount, 0)
        XCTAssertEqual(stats.pathTracerResolvedBackend, .automatic)
        XCTAssertEqual(stats.pathTracerWidth, 0)
        XCTAssertEqual(stats.pathTracerHeight, 0)
        XCTAssertEqual(stats.pathTracerSampleCount, 0)
        XCTAssertEqual(stats.pathTracerRequestedUpscaler, .native)
        XCTAssertEqual(stats.pathTracerAppliedUpscaler, .native)
        XCTAssertEqual(stats.pathTracerPresentationWidth, 0)
        XCTAssertEqual(stats.pathTracerPresentationHeight, 0)
        XCTAssertEqual(stats.pathTracerAccelerationBuildTimeSeconds, 0)
        XCTAssertFalse(stats.pathTracerAccelerationDidReuse)
        XCTAssertEqual(stats.pathTracerAccelerationPrimitiveCount, 0)
        XCTAssertEqual(stats.pathTracerAccelerationInstanceCount, 0)
        XCTAssertEqual(stats.totalResourceMemoryByteCount, 0)

        // Cache-effectiveness counters default to zero — a stats snapshot with no rendered
        // frame reports no recomputes. A settled static frame must hold these at zero after warm-up.
        XCTAssertEqual(stats.featureEdgeExtractionCount, 0)
        XCTAssertEqual(stats.iblPrepareCount, 0)
        XCTAssertEqual(stats.pointShadowRerenderCount, 0)
        XCTAssertEqual(stats.spotShadowRerenderCount, 0)
    }

    @MainActor
    func testDetailedRendererStatsCollectionDefaultsOff() throws {
        let renderer = StatsPublishingRenderer()
        let erased: any Renderer = renderer

        XCTAssertFalse(erased.collectsDetailedStats)

        erased.collectsDetailedStats = true
        XCTAssertFalse(erased.collectsDetailedStats)
    }

    func testMetalRendererDetailedMemoryStatsStayBehindOptInFlag() throws {
        let sourceURL = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent("Sources/Metal/MetalRenderer.swift")
        let source = try String(contentsOf: sourceURL, encoding: .utf8)

        guard let guardRange = source.range(of: "if collectsDetailedStats {"),
              let encodeRange = source.range(
                of: "frameStats.cpuEncodeTimeSeconds",
                range: guardRange.upperBound..<source.endIndex
              )
        else {
            XCTFail("MetalRenderer must gate detailed memory stats behind collectsDetailedStats")
            return
        }

        let guardedSource = source[guardRange.lowerBound..<encodeRange.lowerBound]
        XCTAssertTrue(guardedSource.contains("resourceCache.textureResourceMemoryByteCount()"))
        XCTAssertTrue(guardedSource.contains("pathTracerCoordinator.transientMemory"))
        XCTAssertTrue(guardedSource.contains("selectionWirePass.memoryByteCount"))
        XCTAssertTrue(guardedSource.contains("pathTracerCoordinator.metalRTAccelerationMemoryByteCount"))
    }

    func testMetalRendererQualityPresetSetterAppliesShadowSettingsSourceGuard() throws {
        let sourceURL = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent("Sources/Metal/MetalRenderer.swift")
        let source = try String(contentsOf: sourceURL, encoding: .utf8)

        guard let setterStart = source.range(of: "public var qualityPreset: RendererQualityPreset?"),
              let setterEnd = source.range(
                  of: "public var pathTracerSettings: RendererPathTracerSettings",
                  range: setterStart.upperBound..<source.endIndex
              )
        else {
            XCTFail("MetalRenderer qualityPreset setter must stay visible to the source guard")
            return
        }

        let setterSource = source[setterStart.lowerBound..<setterEnd.lowerBound]
        // The preset's path-tracer settings are adopted with the current display transform carried over
        // (a tier is a cost bundle, not a look — see SceneRenderSettingsApplyTests).
        XCTAssertTrue(setterSource.contains("var pathTracer = settings.pathTracerSettings"))
        XCTAssertTrue(setterSource.contains(
            "pathTracer.pathTracerDisplayTransform = pathTracerSettings.pathTracerDisplayTransform"))
        XCTAssertTrue(setterSource.contains("pathTracerSettings = pathTracer"))
        XCTAssertTrue(setterSource.contains("shadowSettings = settings.shadowSettings"))
    }

    func testPathTracerCompositesEditorChromeAfterSceneImage() throws {
        let sourceURL = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent("Sources/Metal/MetalRenderer.swift")
        let source = try String(contentsOf: sourceURL, encoding: .utf8)

        guard let methodStart = source.range(of: "private func renderPathTracerPreview("),
              let methodEnd = source.range(
                of: "public func renderImage",
                range: methodStart.upperBound..<source.endIndex
              ) else {
            XCTFail("MetalRenderer path-tracer live path must stay visible to the source guard")
            return
        }

        let methodSource = source[methodStart.lowerBound..<methodEnd.lowerBound]
        // The chrome depth buffer is filled by a real depth-only raster pre-pass of the scene geometry,
        // so editor chrome occludes against rasterized depth like the raster path, rather than a depth
        // reconstructed from ray hits. Since the item-2 extraction the prelude (depth pre-pass + grid)
        // lives in `MetalPathTracerPreviewDriver.encodeChromeDepthPrelude`; the renderer facade must
        // call it and then composite selection outline + wire + viewport overlays through the shared
        // `encodeEditorChrome` stage (the same one the raster path uses), not duplicate either inline.
        XCTAssertTrue(methodSource.contains("encodeChromeDepthPrelude("))
        XCTAssertTrue(methodSource.contains("encodeEditorChrome("))
        XCTAssertFalse(methodSource.contains("encodeDepthPrepass("),
                       "the depth prelude belongs to MetalPathTracerPreviewDriver, not the facade")

        let driverURL = sourceURL.deletingLastPathComponent()
            .appendingPathComponent("MetalPathTracerPreviewDriver.swift")
        let driverSource = try String(contentsOf: driverURL, encoding: .utf8)
        XCTAssertTrue(driverSource.contains("encodeDepthPrepass("))
        XCTAssertTrue(driverSource.contains("drawViewportGridOverlayIfNeeded"))
    }

    /// The live PT preview routes its encoding through `MetalRenderWorker` like the raster
    /// path — a synchronous `encodeFrame` slice plus the async `submitFrameIfIdle` branch (present +
    /// commit from the worker, main-actor bookkeeping in the completion). Live chrome resource
    /// preparation must stay ahead of the handoff (the worker contract is snapshot-only encoding).
    func testPathTracerPreviewRoutesEncodingThroughRenderWorker() throws {
        let sourceURL = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent("Sources/Metal/MetalRenderer.swift")
        let source = try String(contentsOf: sourceURL, encoding: .utf8)

        guard let methodStart = source.range(of: "private func renderPathTracerPreview("),
              let methodEnd = source.range(
                of: "public func renderImage",
                range: methodStart.upperBound..<source.endIndex
              ) else {
            XCTFail("MetalRenderer path-tracer live path must stay visible to the source guard")
            return
        }
        let methodSource = source[methodStart.lowerBound..<methodEnd.lowerBound]

        XCTAssertTrue(methodSource.contains("renderWorker.beginFrame("))
        XCTAssertTrue(methodSource.contains("renderWorker.submitFrameIfIdle("))
        XCTAssertTrue(methodSource.contains("renderWorker.encodeFrame(for:"))
        // Resource preparation precedes the worker handoff: the prepare calls must appear before the
        // beginFrame handoff in the method body.
        let prepareRange = methodSource.range(of: "prepareSelectionWireResources(")
        let handoffRange = methodSource.range(of: "renderWorker.beginFrame(")
        if let prepareRange, let handoffRange {
            XCTAssertTrue(prepareRange.lowerBound < handoffRange.lowerBound,
                          "live chrome resource prep must run before the worker handoff")
        } else {
            XCTFail("expected both chrome resource prep and the worker handoff in renderPathTracerPreview")
        }
    }

    func testPathTracerGridOverlayUsesSingleSampleDepthTestedPipeline() throws {
        let sourceURL = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent("Sources/Metal/MetalForwardRenderPass.swift")
        let source = try String(contentsOf: sourceURL, encoding: .utf8)

        XCTAssertTrue(source.contains("singleSampleViewportGridPlanePipeline"))
        XCTAssertTrue(source.contains("sampleCount: 1"))
        XCTAssertTrue(source.contains("func drawViewportGridOverlayIfNeeded"))
        XCTAssertTrue(source.contains("depthState: depthReadOnlyState"))
    }

    func testForwardPassBindsLightArrayThroughBufferInsteadOfInlineBytes() throws {
        let sourceURL = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent("Sources/Metal/MetalForwardRenderPass.swift")
        let source = try String(contentsOf: sourceURL, encoding: .utf8)

        guard let methodStart = source.range(of: "func encodeForwardPass("),
              let methodEnd = source.range(
                of: "let ranges = layerRanges",
                range: methodStart.upperBound..<source.endIndex
              ) else {
            XCTFail("MetalForwardRenderPass.encodeForwardPass must stay visible to the source guard")
            return
        }

        let methodSource = source[methodStart.lowerBound..<methodEnd.lowerBound]
        // The reusable light buffer lives in MetalForwardLightTiling now.
        let tilingURL = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent("Sources/Metal/MetalForwardLightTiling.swift")
        let tiling = try String(contentsOf: tilingURL, encoding: .utf8)
        XCTAssertTrue(tiling.contains("private var forwardLightBuffers: [MTLBuffer?]"))
        // Packing now lives in the frame-shared helper; the encoder still binds a real light buffer.
        // ForwardLightUploadReuseTests cover actual write counts and immutable GPU readers.
        XCTAssertTrue(source.contains("lights.prefix(MetalRenderer.maxRasterForwardLights)"))
        XCTAssertTrue(methodSource.contains("makeVolumetricLightBuffer(snapshot: snapshot"))
        XCTAssertTrue(methodSource.contains("encoder.setFragmentBuffer(lightBuffer, offset: 0, index: 2)"))
        XCTAssertFalse(methodSource.contains("encoder.setFragmentBytes(baseAddress, length: bytes.count, index: 2)"))
    }

    func testHiZPyramidDefaultDoesNotRunVisibilityClassificationSourceGuard() throws {
        let sourceURL = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent("Sources/Metal/MetalRenderer.swift")
        let source = try String(contentsOf: sourceURL, encoding: .utf8)

        XCTAssertTrue(source.contains("let runsHiZPyramid = framePlan.runsHiZPyramid"))
        XCTAssertTrue(source.contains("let runsHiZVisibility = framePlan.runsHiZVisibility"))

        // The Hi-Z graph block moved into MetalFrameGraphBuilder.
        let builderURL = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent("Sources/Metal/MetalFrameGraphBuilder.swift")
        let builder = try String(contentsOf: builderURL, encoding: .utf8)
        guard let pyramidStart = builder.range(of: "if runsHiZPyramid, let hizDepth = hiZDepthSource"),
              let transparentStart = builder.range(
                of: "if usesRefractionSplit,",
                range: pyramidStart.upperBound..<builder.endIndex
              ) else {
            XCTFail("Hi-Z graph block must stay visible to the source guard")
            return
        }

        let pyramidBlock = builder[pyramidStart.lowerBound..<transparentStart.lowerBound]
        XCTAssertTrue(pyramidBlock.contains("hiZPyramidPass.build(source: hizDepth, commandBuffer: cmd)"))
        XCTAssertTrue(pyramidBlock.contains("if runsHiZVisibility {"))
        // Classification lives in the coordinator now; the renderer must invoke it only inside
        // the `runsHiZVisibility` branch, and the coordinator must own fill + classify.
        XCTAssertTrue(pyramidBlock.contains("hiZCullingCoordinator.classifyAndRecord("))
        XCTAssertFalse(pyramidBlock.contains("MetalHiZVisibilityPass.fillCandidates("))

        let coordinatorURL = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent("Sources/Metal/MetalHiZCullingCoordinator.swift")
        let coordinator = try String(contentsOf: coordinatorURL, encoding: .utf8)
        XCTAssertTrue(coordinator.contains("MetalHiZVisibilityPass.fillCandidates("))
        XCTAssertTrue(coordinator.contains("visibilityPass.classify("))
    }

    func testHiZCullingSignatureIsGatedByStage2EnableSourceGuard() throws {
        let sourceURL = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent("Sources/Metal/MetalRenderer.swift")
        let source = try String(contentsOf: sourceURL, encoding: .utf8)

        // The renderer itself must not build signatures inline anymore; the coordinator gates
        // signature construction (a full-item hash) behind the culling enable flag.
        XCTAssertFalse(source.contains("MetalHiZVisibilityCullingGate.makeSignature("))
        XCTAssertTrue(source.contains("hiZCullingCoordinator.makeFrameDecision("))
        XCTAssertTrue(source.contains("isEnabled: usesHiZCullingThisFrame"))

        let coordinatorURL = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent("Sources/Metal/MetalHiZCullingCoordinator.swift")
        let coordinator = try String(contentsOf: coordinatorURL, encoding: .utf8)
        guard let enabledGuard = coordinator.range(of: "guard isEnabled else {"),
              let signatureCall = coordinator.range(of: "MetalHiZVisibilityCullingGate.makeSignature(") else {
            XCTFail("Coordinator must gate signature construction behind the enable flag")
            return
        }
        XCTAssertTrue(enabledGuard.lowerBound < signatureCall.lowerBound,
                      "signature must be built only after the isEnabled guard")
        XCTAssertTrue(coordinator.contains("visibilityPass.fillOccludedObjectIDs("))
    }

    func testLiveShadowStageConsumesPreparedFrameSnapshotSourceGuard() throws {
        let sourceURL = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent("Sources/Metal/MetalRenderer.swift")
        let source = try String(contentsOf: sourceURL, encoding: .utf8)

        XCTAssertTrue(source.contains("let shadowFrame = shadowPass.makeFrame(from: rasterFrameSnapshot, wraps: cacheStaticShadows)"))
        XCTAssertTrue(source.contains("let shadowStage = makeShadowStagePlan(from: rasterFrameSnapshot, shadowFrame: shadowFrame)"))
        XCTAssertTrue(source.contains("updateShadowDiagnostics(\n            snapshot: rasterFrameSnapshot"))
        XCTAssertTrue(source.contains("if shadowStage.needsShadowMeshes {\n            meshUploadRequests.append(contentsOf: frameResourcePreparer.prepareShadowMeshes("))

        XCTAssertFalse(source.contains("private var pointShadowSlices"))
        XCTAssertFalse(source.contains("private var spotShadowSlices"))
        XCTAssertFalse(source.contains("private var spotShadowNormalOffset"))
        XCTAssertFalse(source.contains("resolvePointShadowLights("))
        XCTAssertFalse(source.contains("resolveSpotShadowLights("))
        XCTAssertFalse(source.contains("updateShadowDiagnostics(submission:"))
        XCTAssertFalse(source.contains("shadowCasterGeneration(_ submission"))

        let servicesURL = sourceURL.deletingLastPathComponent().appendingPathComponent("Renderer/RasterEncodingServices.swift")
        let services = try String(contentsOf: servicesURL, encoding: .utf8)
        guard let shadowStart = services.range(
            of: "func encodeShadows(\n        snapshot: RenderFrameSnapshot,"
        ),
              let chromeStart = services.range(
                of: "func encodeEditorChrome(",
                range: shadowStart.upperBound..<services.endIndex
              ) else {
            XCTFail("Raster service shadow stage must keep its snapshot-taking helper visible to this guard")
            return
        }

        let shadowStage = services[shadowStart.lowerBound..<chromeStart.lowerBound]
        XCTAssertTrue(shadowStage.contains("shadowStage: RasterShadowStagePlan"))
        XCTAssertTrue(shadowStage.contains("let shadowSettings = shadowStage.settings"))
        XCTAssertFalse(shadowStage.contains("frameResourcePreparer.prepareShadowMeshes("))
        XCTAssertTrue(shadowStage.contains("spotShadowPass.render(snapshot: snapshot, lights: shadowStage.spotLights"))
        XCTAssertTrue(shadowStage.contains("shadowPass.render(\n                snapshot: snapshot"))
        XCTAssertTrue(shadowStage.contains("pointShadowPass.cacheStaticShadows = shadowStage.cacheStaticShadows"))
        XCTAssertFalse(shadowStage.contains("pointShadowPass.cacheStaticShadows = cacheStaticShadows"))
        XCTAssertTrue(shadowStage.contains("pointShadowPass.render(snapshot: snapshot, lights: shadowStage.pointLights"))
        XCTAssertTrue(shadowStage.contains("? shadowCasterGeneration(snapshot) : 0"))
        XCTAssertFalse(shadowStage.contains("updateShadowDiagnostics(snapshot: snapshot"))
    }

    func testLiveEditorChromeConsumesFrameSnapshotSettingsSourceGuard() throws {
        let sourceURL = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent("Sources/Metal/MetalRenderer.swift")
        let source = try String(contentsOf: sourceURL, encoding: .utf8)

        let servicesURL = sourceURL.deletingLastPathComponent().appendingPathComponent("Renderer/RasterEncodingServices.swift")
        let services = try String(contentsOf: servicesURL, encoding: .utf8)
        guard let chromeStart = services.range(
            of: "func encodeEditorChrome(\n        snapshot: RenderFrameSnapshot,"
        ),
              let previewStart = services.range(
                of: "nonisolated static func makeDrawableLoadRenderCommandEncoder(",
                range: chromeStart.upperBound..<services.endIndex
              ) else {
            XCTFail("Raster service editor chrome helper must keep its snapshot-taking helper visible to this guard")
            return
        }

        let chromeStage = services[chromeStart.lowerBound..<previewStart.lowerBound]
        XCTAssertTrue(source.contains("frameResourcePreparer.prepareSelectionWireResources(\n            settings: rasterFrameSnapshot.settings.objectOutlines,"))
        XCTAssertTrue(chromeStage.contains("selectionOutlinePass.render(\n            settings: snapshot.settings.objectOutlines,\n            snapshot: snapshot,"))
        XCTAssertFalse(chromeStage.contains("frameResourcePreparer.prepareSelectionWireResources("))
        XCTAssertTrue(chromeStage.contains("selectionWirePass.render(\n            settings: snapshot.settings.objectOutlines,\n            snapshot: snapshot,"))
        XCTAssertTrue(chromeStage.contains("settings: snapshot.settings.objectOutlines"))
        XCTAssertTrue(chromeStage.contains("settings: snapshot.settings.viewportOverlays"))
        XCTAssertFalse(chromeStage.contains("settings: objectOutlines"))
        XCTAssertFalse(chromeStage.contains("settings: viewportOverlays"))
    }

    func testLiveRasterFrameUniformsUseSnapshotTimeSourceGuard() throws {
        let sourceURL = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent("Sources/Metal/MetalRenderer.swift")
        let source = try String(contentsOf: sourceURL, encoding: .utf8)

        XCTAssertTrue(source.contains("target: forwardRenderTargetSnapshot(drawableSize: drawableSize),\n            time: Float(time)"))
        XCTAssertTrue(source.contains("time: rasterFrameSnapshot.time"))
    }

    func testLiveRasterFrameSnapshotPassesThroughRenderWorkerSourceGuard() throws {
        let sourceURL = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent("Sources/Metal/MetalRenderer.swift")
        let source = try String(contentsOf: sourceURL, encoding: .utf8)

        XCTAssertTrue(source.contains("private let renderWorker: MetalRenderWorker"))
        XCTAssertTrue(source.contains("private let frameResourcePreparer: MetalFrameResourcePreparer"))
        // The live snapshot capture (`captureLiveFrame`, taken in line or ahead of admission while the
        // previous frame encodes) is a two-way branch (collect-hit item-store reuse vs full capture);
        // both assign the capture's snapshot, which becomes the `capturedRasterFrameSnapshot` that
        // feeds the worker. A path-traced capture has none: the raster picture drawn while the path
        // tracer waits for its materials takes one through the same helper.
        XCTAssertTrue(source.contains("private func captureLiveFrame("))
        XCTAssertTrue(source.contains("private func captureRasterFrameSnapshot("))
        XCTAssertEqual(source.components(separatedBy: "snapshot = RenderFrameSnapshot(").count - 1, 2)
        XCTAssertTrue(source.contains("let capturedRasterFrameSnapshot = capture.snapshot ?? captureRasterFrameSnapshot("))
        XCTAssertTrue(source.contains("let workerFrame = renderWorker.beginFrame(MetalRenderWorker.FrameInput("))
        XCTAssertTrue(source.contains("snapshot: capturedRasterFrameSnapshot"))
        XCTAssertTrue(source.contains("buildsHiZPyramid: buildsHiZPyramid"))
        XCTAssertTrue(source.contains("usesHiZVisibilityCulling: usesHiZCullingThisFrame"))
        XCTAssertTrue(source.contains("let rasterFrameSnapshot = workerFrame.input.snapshot"))
        XCTAssertTrue(source.contains("var meshUploadRequests = frameResourcePreparer.prepareVisibleMeshes("))
        XCTAssertTrue(source.contains("requestedKeys: &meshUploadRequestKeys"))
        // The worker-side mesh upload now accumulates into the shared frame stats box
        // (the graph pass closures, which live in MetalFrameGraphBuilder, cannot capture renderFrame's
        // `inout` stats). Slot-keyed streaming upload (perf: reuse streaming mesh buffers by frame
        // slot): the worker upload passes the frame slot through and still accumulates into the box.
        XCTAssertTrue(source.contains("self.resourceCache.uploadBuffers("))
        XCTAssertTrue(source.contains("for: meshUploadRequests,"))
        XCTAssertTrue(source.contains("frameSlot: frameSlot,"))
        XCTAssertTrue(source.contains("stats: &statsBox.stats"))
        // `graph.execute` now lives in the assembled graph's execute closure, moved into
        // MetalFrameGraphBuilder.
        let builderURL = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent("Sources/Metal/MetalFrameGraphBuilder.swift")
        XCTAssertTrue(try String(contentsOf: builderURL, encoding: .utf8).contains("graph.execute(plan)"))
        XCTAssertTrue(source.contains("let framePlan = renderWorker.makeFramePlan("))
        XCTAssertTrue(source.contains("capabilities: MetalRenderWorker.FrameCapabilities("))
        // The raster path's synchronous worker encode moved into MetalFramePacer.submit.
        let pacerURL = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent("Sources/Metal/MetalFramePacer.swift")
        let pacer = try String(contentsOf: pacerURL, encoding: .utf8)
        XCTAssertTrue(pacer.contains("renderWorker.encodeFrame(for: request.framePlan)"))
    }

    func testForegroundLayerWorkerPathUsesNonisolatedHelpersSourceGuard() throws {
        let sourceURL = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent("Sources/Metal/MetalRenderer.swift")
        let source = try String(contentsOf: sourceURL, encoding: .utf8)

        // The foreground graph pass + its depth allocation moved into MetalFrameGraphBuilder;
        // renderFrame keeps only the `Self.`-qualified eligibility check and
        // the still-`nonisolated static` helpers. The worker-isolation invariant still holds in the
        // moved pass — it invokes only those helpers (via the `MetalRenderer.` qualifier the move
        // introduced) and never the main-actor depth allocator or an instance `self`.
        let builderURL = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent("Sources/Metal/MetalFrameGraphBuilder.swift")
        let builder = try String(contentsOf: builderURL, encoding: .utf8)

        XCTAssertTrue(source.contains("let drawsForegroundLayer = Self.hasForegroundLayerItems(in: rasterFrameSnapshot)"))
        XCTAssertTrue(builder.contains("let foregroundDepthTexture = drawsForegroundLayer\n            ? rasterTargets.updateForegroundDepthTexture(to: drawableSize)\n            : nil"))
        XCTAssertTrue(source.contains("nonisolated static func hasForegroundLayerItems(in snapshot: RenderFrameSnapshot) -> Bool"))
        XCTAssertTrue(source.contains("nonisolated static func encodeForegroundLayer("))
        XCTAssertTrue(source.contains("nonisolated static func makeForegroundLayerRenderPassDescriptor("))
        guard let foregroundPassStart = builder.range(of: "graph.addPass(\"foreground\"") else {
            XCTFail("Foreground pass must stay visible to this worker-isolation guard")
            return
        }
        guard let chromeInputStart = builder.range(
            of: "let chromeInputResource",
            range: foregroundPassStart.upperBound..<builder.endIndex
        ) else {
            XCTFail("Editor chrome pass marker must stay visible to this worker-isolation guard")
            return
        }
        let foregroundPass = builder[foregroundPassStart.lowerBound..<chromeInputStart.lowerBound]

        XCTAssertTrue(foregroundPass.contains("MetalRenderer.encodeForegroundLayer("))
        XCTAssertFalse(foregroundPass.contains("hasForegroundLayerItems(in:"))
        XCTAssertFalse(foregroundPass.contains("updateForegroundDepthTexture(to:"))
        XCTAssertFalse(foregroundPass.contains("[self]"))
    }

    func testFrameResourcePreparerBuildsWorkerUploadRequestsSourceGuard() throws {
        let sourceURL = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent("Sources/Metal/MetalFrameResourcePreparer.swift")
        let source = try String(contentsOf: sourceURL, encoding: .utf8)

        XCTAssertTrue(source.contains(") -> [MetalMeshBufferUploadRequest]"))
        XCTAssertTrue(source.contains("appendUploadRequestIfNeeded("))
        XCTAssertTrue(source.contains("resourceCache.hasValidBuffers(for: key)"))
        XCTAssertTrue(source.contains("requests.append(MetalMeshBufferUploadRequest(mesh: mesh))"))
        XCTAssertFalse(source.contains("resourceCache.buffers(for:"))
    }

    func testLiveRasterRenderLoopPathSubmitsWorkerFramesAsynchronouslySourceGuard() throws {
        let sourceURL = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent("Sources/Metal/MetalRenderer.swift")
        let source = try String(contentsOf: sourceURL, encoding: .utf8)

        XCTAssertTrue(source.contains("allowsAsyncWorkerSubmission: true"))
        XCTAssertTrue(source.contains("let usesAsyncWorkerSubmission = allowsAsyncWorkerSubmission && usesAsyncRenderWorker"))
        XCTAssertTrue(source.contains("let completedFramesPerSecond = gpuFrameTime.completedFramesPerSecond"))
        XCTAssertTrue(source.contains("frameStats.framesPerSecond = completedFramesPerSecond > 0"))
        XCTAssertTrue(source.contains("guard !usesAsyncWorkerSubmission || !renderWorker.hasAsyncFrameInFlight else"))
        // The raster loop now hands the built frame to MetalFramePacer, which owns the
        // worker-vs-main submission policy (present/commit on the worker for async frames).
        XCTAssertTrue(source.contains("framePacer.submit(submitRequest, renderWorker: renderWorker)"))
        XCTAssertTrue(source.contains("async: usesAsyncWorkerSubmission"))
        // The `publishesFrameStats` / `finishesAsynchronously` + `defer` dance moved
        // into `MetalFrameStatsRecorder`. The renderer now seeds the frame + token from the recorder,
        // coalesces a busy frame via `skipPublish()`, and defers to the worker completion via
        // `deferToAsyncCompletion()`; the `defer` finalizes+publishes only when the token still opts in.
        XCTAssertTrue(source.contains("var (frameStats, statsRecording) = statsRecorder.begin()"))
        // The coalesced tick also downgrades the completion outcome (the honest-FPS fix) before
        // returning, so the guard pins the full three-line sequence.
        XCTAssertTrue(source.contains("statsRecording.skipPublish()\n            frameOutcome = .coalesced\n            return"))
        XCTAssertTrue(source.contains("statsRecording.deferToAsyncCompletion()"))
        XCTAssertTrue(source.contains("statsRecording.finish(&frameStats)"))
        // The async completion finalizes the shared frame stats box (the graph pass
        // closures accumulate into `statsBox`, not renderFrame's `inout frameStats`).
        XCTAssertTrue(source.contains("statsRecording.finishFromAsyncCompletion(&statsBox.stats)"))
        XCTAssertFalse(source.contains("var publishesFrameStats = true"))
        XCTAssertFalse(source.contains("var finishesAsynchronously = false"))

        // The stats lifecycle transitions live in the recorder now.
        let recorderURL = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent("Sources/Metal/MetalFrameStatsRecorder.swift")
        let recorder = try String(contentsOf: recorderURL, encoding: .utf8)
        XCTAssertTrue(recorder.contains("framesPerSecond: previous.framesPerSecond"))
        XCTAssertTrue(recorder.contains("func begin() -> (stats: RendererStats, recording: FrameRecording)"))
        XCTAssertTrue(recorder.contains("guard publishesOnFinish else { return }"))

        // The worker-side submission policy (async present/commit on the worker,
        // sync present/commit on the caller) and worker-side drawable acquisition live in MetalFramePacer,
        // not inline in the render loop.
        let pacerURL = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent("Sources/Metal/MetalFramePacer.swift")
        let pacer = try String(contentsOf: pacerURL, encoding: .utf8)
        XCTAssertTrue(pacer.contains("func submit(_ request: SubmitRequest, renderWorker: MetalRenderWorker) -> SubmitOutcome"))
        XCTAssertTrue(pacer.contains("renderWorker.submitFrameIfIdle("))
        // Present the drawable that was acquired on the worker (or main), never crossing threads.
        XCTAssertTrue(pacer.contains("cmd.present(presentable)"))
        XCTAssertTrue(pacer.contains("let acquireDrawableOnWorker: (() -> (any CAMetalDrawable)?)?"))
        XCTAssertTrue(pacer.contains("var usesLateDrawableAcquisition: Bool"))
        XCTAssertTrue(pacer.contains("var usesWorkerDrawableAcquisition: Bool"))
    }

    @MainActor
    func testMetalRendererPerformanceFeaturesDefaultToSafeProductionPath() throws {
        guard MTLCreateSystemDefaultDevice() != nil else {
            throw XCTSkip("Metal device unavailable")
        }

        let renderer = try MetalRenderer()

        XCTAssertTrue(renderer.usesAsyncRenderWorker)
        XCTAssertTrue(renderer.useSpatialIndex)
        // Off by default: they cost every frame and save only with a still camera.
        XCTAssertFalse(renderer.buildsHiZPyramid)
        XCTAssertFalse(renderer.usesHiZVisibilityCulling)
        // Late + worker-side drawable acquisition are the production defaults.
        XCTAssertTrue(renderer.usesLateDrawableAcquisition)
        XCTAssertTrue(renderer.usesWorkerDrawableAcquisition)
    }

    @MainActor
    func testMetalRendererQualityPresetSetterAppliesFullPresetSettings() throws {
        guard MTLCreateSystemDefaultDevice() != nil else {
            throw XCTSkip("Metal device unavailable")
        }

        let renderer = try MetalRenderer(configuration: RenderConfiguration(
            qualityPreset: nil,
            shadowSettings: RendererShadowSettings(
                isEnabled: false,
                mapSize: 1024,
                depthBias: 3,
                slopeDepthBias: 3,
                strength: 0.25
            )
        ))
        renderer.pathTracerSettings = RendererPathTracerSettings(
            denoiseStrength: 0,
            materialTextureBindingLimit: 1,
            upscalerMode: .spatial
        )

        renderer.qualityPreset = .quality

        XCTAssertEqual(renderer.qualityPreset, .quality)
        XCTAssertEqual(renderer.pathTracerSettings.denoiseStrength, 0.55, accuracy: 0.000001)
        XCTAssertEqual(
            renderer.pathTracerSettings.materialTextureBindingLimit,
            RendererPathTracerSettings.maximumMaterialTextureBindings
        )
        XCTAssertEqual(renderer.pathTracerSettings.upscalerMode, .native)
        XCTAssertTrue(renderer.shadowSettings.isEnabled)
        XCTAssertEqual(renderer.shadowSettings.mapSize, 4096)
        XCTAssertEqual(renderer.shadowSettings.depthBias, RendererQualityPreset.quality.settings.shadowSettings.depthBias)
        XCTAssertEqual(renderer.shadowSettings.slopeDepthBias, RendererQualityPreset.quality.settings.shadowSettings.slopeDepthBias)
        XCTAssertEqual(renderer.shadowSettings.strength, 0.85, accuracy: 0.000001)
    }

    @MainActor
    func testRendererStatsArePartOfPublicRendererContract() throws {
        let renderer = StatsPublishingRenderer()
        let erased: any Renderer = renderer

        erased.renderMode = .pathTracer
        erased.debugViewMode = .uv
        erased.exposure = -0.5
        erased.toneMappingMode = .acesApproximation
        erased.applyQualityPreset(.performance)
        let transientMemory = RendererTransientMemoryStats(
            shadowByteCount: 128,
            selectionByteCount: 64,
            pathTracerOutputTextureByteCount: 64,
            pathTracerAttributeTextureByteCount: 64,
            pathTracerAccumulationTextureByteCount: 96,
            pathTracerAccelerationBufferByteCount: 32,
            pathTracerMetalRTAccelerationStructureByteCount: 48,
            pathTracerLightBufferByteCount: 16,
            pathTracerFallbackTextureByteCount: 16
        )
        renderer.publishedStats = RendererStats(
            frameIndex: 7,
            frameStatus: .rendered,
            didRenderFrame: true,
            framesPerSecond: 60,
            cpuFrameTimeSeconds: 0.001,
            cpuAverageFrameTimeSeconds: 0.002,
            cpuMinimumFrameTimeSeconds: 0.001,
            cpuMaximumFrameTimeSeconds: 0.004,
            cpuDrawableWaitTimeSeconds: 0.0002,
            cpuFrameThrottleTimeSeconds: 0.0003,
            cpuEncodeTimeSeconds: 0.0005,
            cpuMainPreparationTimeSeconds: 0.00025,
            cpuMainCompletionTimeSeconds: 0.00005,
            cpuWorkerDrawableWaitTimeSeconds: 0.0004,
            cpuWorkerEncodeTimeSeconds: 0.00020,
            cpuActiveFrameTimeSeconds: 0.00050,
            gpuFrameTimeSeconds: 0.003,
            visitedNodeCount: 4,
            drawCallCount: 2,
            culledMeshCount: 3,
            drawnVertexCount: 24,
            drawnTriangleCount: 12,
            sceneVertexCount: 30,
            sceneTriangleCount: 14,
            meshCacheHitCount: 1,
            meshCacheMissCount: 1,
            meshUploadCount: 1,
            meshBufferCacheCount: 2,
            meshBufferMemoryByteCount: 1024,
            textureCacheHitCount: 3,
            textureCacheMissCount: 1,
            textureUploadCount: 1,
            texturePruneCount: 2,
            textureResourceCacheCount: 1,
            textureResourceMemoryByteCount: 2048,
            transientRenderMemory: transientMemory,
            transientRenderMemoryByteCount: transientMemory.totalByteCount,
            pathTracerResolvedBackend: .hardware,
            pathTracerWidth: 320,
            pathTracerHeight: 180,
            pathTracerSampleCount: 4,
            pathTracerRequestedUpscaler: .spatial,
            pathTracerAppliedUpscaler: .spatial,
            pathTracerPresentationWidth: 640,
            pathTracerPresentationHeight: 360,
            pathTracerAccelerationBuildTimeSeconds: 0.0007,
            pathTracerAccelerationDidReuse: true,
            pathTracerAccelerationPrimitiveCount: 42,
            pathTracerAccelerationInstanceCount: 3,
            lightCount: 1
        )

        XCTAssertEqual(erased.renderMode, .pathTracer)
        XCTAssertEqual(erased.debugViewMode, .uv)
        XCTAssertEqual(erased.qualityPreset, .performance)
        XCTAssertEqual(erased.exposure, -0.5)
        XCTAssertEqual(erased.toneMappingMode, .acesApproximation)
        XCTAssertEqual(erased.shadowSettings.mapSize, 1024)
        XCTAssertEqual(erased.shadowSettings.depthBias, RendererQualityPreset.performance.settings.shadowSettings.depthBias)
        XCTAssertEqual(erased.shadowSettings.slopeDepthBias, RendererQualityPreset.performance.settings.shadowSettings.slopeDepthBias)
        XCTAssertEqual(erased.shadowSettings.strength, 0.85, accuracy: 0.000001)
        XCTAssertTrue(erased.shadowSettings.isEnabled)
        XCTAssertFalse(erased.collectsDetailedStats)
        XCTAssertEqual(erased.stats.frameIndex, 7)
        XCTAssertEqual(erased.stats.frameStatus, .rendered)
        XCTAssertTrue(erased.stats.didRenderFrame)
        XCTAssertEqual(erased.stats.framesPerSecond, 60)
        XCTAssertEqual(erased.stats.cpuFrameTimeSeconds, 0.001)
        XCTAssertEqual(erased.stats.cpuAverageFrameTimeSeconds, 0.002)
        XCTAssertEqual(erased.stats.cpuMinimumFrameTimeSeconds, 0.001)
        XCTAssertEqual(erased.stats.cpuMaximumFrameTimeSeconds, 0.004)
        XCTAssertEqual(erased.stats.cpuDrawableWaitTimeSeconds, 0.0002)
        XCTAssertEqual(erased.stats.cpuFrameThrottleTimeSeconds, 0.0003)
        XCTAssertEqual(erased.stats.cpuEncodeTimeSeconds, 0.0005)
        XCTAssertEqual(erased.stats.cpuMainPreparationTimeSeconds, 0.00025)
        XCTAssertEqual(erased.stats.cpuMainCompletionTimeSeconds, 0.00005)
        XCTAssertEqual(erased.stats.cpuWorkerDrawableWaitTimeSeconds, 0.0004)
        XCTAssertEqual(erased.stats.cpuWorkerEncodeTimeSeconds, 0.00020)
        XCTAssertEqual(erased.stats.cpuActiveFrameTimeSeconds, 0.00050)
        XCTAssertEqual(erased.stats.gpuFrameTimeSeconds, 0.003)
        XCTAssertEqual(erased.stats.drawCallCount, 2)
        XCTAssertEqual(erased.stats.culledMeshCount, 3)
        XCTAssertEqual(erased.stats.drawnVertexCount, 24)
        XCTAssertEqual(erased.stats.drawnTriangleCount, 12)
        XCTAssertEqual(erased.stats.sceneVertexCount, 30)
        XCTAssertEqual(erased.stats.sceneTriangleCount, 14)
        XCTAssertEqual(erased.stats.meshBufferCacheCount, 2)
        XCTAssertEqual(erased.stats.meshBufferMemoryByteCount, 1024)
        XCTAssertEqual(erased.stats.texturePruneCount, 2)
        XCTAssertEqual(erased.stats.textureResourceCacheCount, 1)
        XCTAssertEqual(erased.stats.textureResourceMemoryByteCount, 2048)
        XCTAssertEqual(erased.stats.transientRenderMemory, transientMemory)
        XCTAssertEqual(erased.stats.transientRenderMemoryByteCount, 528)
        XCTAssertEqual(erased.stats.pathTracerResolvedBackend, .hardware)
        XCTAssertEqual(erased.stats.pathTracerWidth, 320)
        XCTAssertEqual(erased.stats.pathTracerHeight, 180)
        XCTAssertEqual(erased.stats.pathTracerSampleCount, 4)
        XCTAssertEqual(erased.stats.pathTracerRequestedUpscaler, .spatial)
        XCTAssertEqual(erased.stats.pathTracerAppliedUpscaler, .spatial)
        XCTAssertEqual(erased.stats.pathTracerPresentationWidth, 640)
        XCTAssertEqual(erased.stats.pathTracerPresentationHeight, 360)
        XCTAssertEqual(erased.stats.pathTracerAccelerationBuildTimeSeconds, 0.0007)
        XCTAssertTrue(erased.stats.pathTracerAccelerationDidReuse)
        XCTAssertEqual(erased.stats.pathTracerAccelerationPrimitiveCount, 42)
        XCTAssertEqual(erased.stats.pathTracerAccelerationInstanceCount, 3)
        XCTAssertEqual(erased.stats.totalResourceMemoryByteCount, 3600)
    }
}

@MainActor
private final class StatsPublishingRenderer: Renderer {
    let device: MTLDevice = MTLCreateSystemDefaultDevice()!
    var isWireframeModeEnabled = false
    var renderMode: RendererMode = .realtime
    var debugViewMode: RendererDebugViewMode = .shaded
    var qualityPreset: RendererQualityPreset?
    var exposure: Float = 0
    var toneMappingMode: RendererToneMappingMode = .none
    var shadowSettings = RendererShadowSettings()
    var publishedStats = RendererStats()

    var stats: RendererStats {
        publishedStats
    }

    func attachTo(view: MTKView) throws {}

    func updateDrawableSize(to size: CGSize) {}

    func render(scene: AtomicBase.Scene) {}
}

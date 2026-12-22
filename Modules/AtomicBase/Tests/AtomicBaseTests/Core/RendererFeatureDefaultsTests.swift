//
//  RendererFeatureDefaultsTests.swift
//  AtomicBaseTests
//
//  The renderer's documented defaults. A failure here means a default changed:
//  say why a new app should pay for it.
//
import Metal
import XCTest
@testable import AtomicBase

@MainActor
final class RendererFeatureDefaultsTests: XCTestCase {
    func testFeaturesOffByDefaultStayOff() throws {
        let renderer = try makeRenderer()

        XCTAssertNil(ShaderMaterial(shaderID: "test.defaults").panelSurface)
        XCTAssertFalse(renderer.buildsHiZPyramid)
        XCTAssertFalse(renderer.usesHiZVisibilityCulling)
        XCTAssertFalse(renderer.ambientOcclusion.isEnabled)
        XCTAssertFalse(renderer.globalIllumination.screenSpaceGI.isEnabled)
        XCTAssertFalse(renderer.screenSpaceReflection.isEnabled)
        XCTAssertFalse(renderer.probeVolume.isEnabled)
        XCTAssertFalse(renderer.lightmap.isEnabled)
        XCTAssertFalse(renderer.volumetric.isEnabled)
        XCTAssertFalse(renderer.fog.isEnabled)
        XCTAssertFalse(renderer.atmosphere.isEnabled)
        XCTAssertFalse(renderer.shadowSettings.skyOcclusion.isEnabled)
        XCTAssertFalse(renderer.shadowSettings.isPreviewingLightChange)
        XCTAssertFalse(renderer.shadowSettings.fadesSurfaceShadows)
        XCTAssertFalse(renderer.lightVisual.isEnabled)
        XCTAssertFalse(renderer.colorGrading.isEnabled)
        XCTAssertFalse(renderer.outputDithering)
        XCTAssertFalse(renderer.collectsDetailedStats)
        XCTAssertNil(renderer.viewportGrid)
    }

    func testFeaturesOnByDefaultStayOn() throws {
        let renderer = try makeRenderer()

        XCTAssertTrue(renderer.shadowSettings.isEnabled)
        XCTAssertEqual(renderer.shadowSettings.mapSize, 2048)
        XCTAssertEqual(renderer.shadowSettings.cascadeCount, 3)
        XCTAssertEqual(renderer.rasterSampleCount, 4)
        XCTAssertEqual(renderer.rasterResolutionScale, 1)
        XCTAssertEqual(renderer.rasterUpscaling, .bilinear)
        XCTAssertTrue(renderer.bloom.isEnabled)
        XCTAssertTrue(renderer.specularAntialiasing.isEnabled)
        XCTAssertTrue(renderer.useGPULightTiling)
        XCTAssertTrue(renderer.cullsLightsOutsideFrustum)
        XCTAssertTrue(renderer.useSpatialIndex)
        XCTAssertTrue(renderer.cacheStaticShadows)
        XCTAssertTrue(renderer.usesAsyncRenderWorker)
        XCTAssertTrue(renderer.overlapsFrameCaptureWithEncoding)
    }

    private func makeRenderer() throws -> MetalRenderer {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Metal device unavailable") }
        return try MetalRenderer()
    }
}

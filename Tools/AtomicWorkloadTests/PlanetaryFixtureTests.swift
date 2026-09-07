import AtomicBase
import XCTest
@testable import AtomicWorkload

@MainActor
final class PlanetaryFixtureTests: XCTestCase {
    func testLargeOriginShiftPreservesFixedCameraPoseAndRenderedPixels() async throws {
        let renderer = try MetalRenderer()
        defer { renderer.teardown() }
        let fixture = try PlanetaryFixture(renderer: renderer)
        fixture.update(measuredFrame: 2499, measuredFrames: 10_000, renderer: renderer, absoluteShiftOverride: 0)
        let originalPlanet = fixture.planet.position
        let originalCamera = fixture.camera.worldMatrix
        let options = RenderImageOptions(includesPostProcessing: true, honorsReducedResolutionMaterials: true, shaderTimeOverride: 0)
        let first = await renderer.renderImage(scene: fixture.scene, camera: fixture.camera,
            size: CGSize(width: 192, height: 108), options: options)
        fixture.update(measuredFrame: 2499, measuredFrames: 10_000, renderer: renderer, absoluteShiftOverride: 100)
        XCTAssertEqual(fixture.planet.position, originalPlanet)
        XCTAssertEqual(fixture.clouds.position, originalPlanet)
        XCTAssertEqual(fixture.camera.worldMatrix.m, originalCamera.m)
        let second = await renderer.renderImage(scene: fixture.scene, camera: fixture.camera,
            size: CGSize(width: 192, height: 108), options: options)
        let before = try XCTUnwrap(first)
        let after = try XCTUnwrap(second)
        XCTAssertEqual(before.rgba8Pixels, after.rgba8Pixels, "rebasing absolute coordinates must not change the fixed-pose image")
    }
}

import Metal
import XCTest
@testable import AtomicBase

/// The transmittance LUT compute pass. Builds the LUT through the
/// real engine renderer (so it uses the shipped metallib) and asserts physically-plausible properties.
@MainActor
final class RendererAtmosphereTransmittanceLUTTests: XCTestCase {
    func testParamsLayoutMatchesShader() {
        // float4 × 4 = 64 bytes; must match `AtmosphereLUTParams` in Environment.metal.
        XCTAssertEqual(MemoryLayout<MetalAtmosphereLUTPass.AtmosphereLUTParams>.stride, 64)
    }

    func testTransmittanceLUTIsPhysicallyPlausible() async throws {
        let renderer = try MetalRenderer()
        renderer.atmosphere = RendererAtmosphereSettings(isEnabled: true)

        // A render builds the LUT (revision-gated) during the per-frame prepare step.
        let scene = Scene(environment: SceneEnvironment(background: .proceduralSky(ProceduralSky())))
        let camera = scene.addCamera(position: Vector3(0, 0, 4), lookAt: Vector3(0, 0, 0), fov: 60)
        _ = await renderer.renderImage(scene: scene, camera: camera,
                                 size: CGSize(width: 16, height: 16), supersampleFactor: 1)

        let lut = try XCTUnwrap(renderer.atmosphereTransmittanceLUT,
                                "an enabled atmosphere must build a transmittance LUT")
        let w = MetalAtmosphereLUTPass.width
        let h = MetalAtmosphereLUTPass.height

        let bytesPerRow = w * 4 * MemoryLayout<Float16>.size
        var pixels = [Float16](repeating: 0, count: w * h * 4)
        pixels.withUnsafeMutableBytes { raw in
            lut.getBytes(raw.baseAddress!, bytesPerRow: bytesPerRow,
                         from: MTLRegionMake2D(0, 0, w, h), mipmapLevel: 0)
        }
        func texel(_ x: Int, _ y: Int) -> SIMD3<Float> {
            let i = (y * w + x) * 4
            return SIMD3<Float>(Float(pixels[i]), Float(pixels[i + 1]), Float(pixels[i + 2]))
        }

        let groundZenith = texel(w - 1, 0)      // ground, looking straight up (mu = +1): short path.
        let groundHorizon = texel(w / 2, 0)     // ground, horizon (mu ≈ 0): long path.
        let topZenith = texel(w - 1, h - 1)     // top of atmosphere, looking up: almost nothing above.

        for color in [groundZenith, groundHorizon, topZenith] {
            for channel in [color.x, color.y, color.z] {
                XCTAssert(channel >= 0 && channel <= 1.001, "transmittance out of range: \(channel)")
            }
        }
        XCTAssertLessThan(groundHorizon.x, groundZenith.x,
                          "a horizon path traverses more atmosphere than a zenith path")
        XCTAssertGreaterThan(topZenith.x, groundZenith.x,
                             "there is less atmosphere above the top boundary than above the ground")
        XCTAssertGreaterThan(topZenith.x, 0.95,
                             "near the top almost nothing remains to attenuate the ray")
        XCTAssertGreaterThan(groundHorizon.x, groundHorizon.z,
                             "Rayleigh removes blue more than red, so red transmittance exceeds blue")
    }

    func testBuildIsRevisionGated() async throws {
        let renderer = try MetalRenderer()
        renderer.atmosphere = RendererAtmosphereSettings(isEnabled: true)
        let scene = Scene(environment: SceneEnvironment(background: .proceduralSky(ProceduralSky())))
        let camera = scene.addCamera(position: Vector3(0, 0, 4), lookAt: Vector3(0, 0, 0), fov: 60)

        _ = await renderer.renderImage(scene: scene, camera: camera,
                                 size: CGSize(width: 16, height: 16), supersampleFactor: 1)
        let first = try XCTUnwrap(renderer.atmosphereTransmittanceLUT)
        _ = await renderer.renderImage(scene: scene, camera: camera,
                                 size: CGSize(width: 16, height: 16), supersampleFactor: 1)
        XCTAssertTrue(renderer.atmosphereTransmittanceLUT === first,
                      "an unchanged profile must reuse the cached LUT texture")
        XCTAssertEqual(renderer.atmosphereLUTBuildCount, 1)
    }

    func testCacheIdentityExcludesPlacementAndIntensity() async throws {
        let renderer = try MetalRenderer()
        renderer.atmosphere = RendererAtmosphereSettings(isEnabled: true)
        let scene = Scene(environment: SceneEnvironment(background: .proceduralSky(ProceduralSky())))
        let camera = scene.addCamera(position: Vector3(0, 0, 4), lookAt: Vector3(0, 0, 0), fov: 60)

        _ = await renderer.renderImage(scene: scene, camera: camera,
                                       size: CGSize(width: 16, height: 16), supersampleFactor: 1)
        XCTAssertEqual(renderer.atmosphereLUTBuildCount, 1)

        var moved = renderer.atmosphere
        moved.profile.planetCenter = Vector3(12_000, -4_000, 900)
        moved.profile.intensity = 7
        renderer.atmosphere = moved
        _ = await renderer.renderImage(scene: scene, camera: camera,
                                       size: CGSize(width: 16, height: 16), supersampleFactor: 1)
        XCTAssertEqual(renderer.atmosphereLUTBuildCount, 1,
                       "world placement and exposure do not change optical depth")

        moved.profile.ozoneAbsorption.x *= 2
        renderer.atmosphere = moved
        _ = await renderer.renderImage(scene: scene, camera: camera,
                                       size: CGSize(width: 16, height: 16), supersampleFactor: 1)
        XCTAssertEqual(renderer.atmosphereLUTBuildCount, 2,
                       "changing an optical coefficient must invalidate the LUT")
    }

    func testOzoneParametersReachTheLUTPass() {
        let profile = AtmosphereProfile(
            bottomRadius: 100,
            topRadius: 130,
            ozoneAbsorption: Vector3(0.1, 0.2, 0.3))
        let params = MetalAtmosphereLUTPass.makeParams(profile: profile)
        XCTAssertEqual(params.ozone, SIMD4<Float>(0.1, 0.2, 0.3, 30))
    }
}

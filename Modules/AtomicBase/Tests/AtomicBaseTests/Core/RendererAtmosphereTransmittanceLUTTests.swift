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
        XCTAssertEqual(MemoryLayout<MetalAtmosphereLUTPass.AtmosphereScatteringParams>.stride, 96)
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

    func testViewIdentityClampsExoAtmosphericAltitudeToStopChurn() {
        // Regression for the exo-atmospheric aerial-perspective fix: an unclamped altitude bin let a
        // space camera churn the sky-view + aerial 3D LUTs every ~thickness/256 of altitude change,
        // re-baking LUTs it must not even sample. The bin must saturate at the shell top (256).
        let profile = AtmosphereProfile(bottomRadius: 6_360, topRadius: 6_420)
        let sun = Vector3(0, 1, 0)

        // Two very different orbital radii along the same radial direction. Unclamped their bins would
        // be tens of thousands apart; clamped, both pin to the top shell and share one identity.
        let atTop = MetalAtmosphereLUTPass.makeViewIdentity(
            profile: profile, cameraPosition: Vector3(0, profile.topRadius, 0), sunDirection: sun)
        let lowOrbit = MetalAtmosphereLUTPass.makeViewIdentity(
            profile: profile, cameraPosition: Vector3(0, profile.topRadius * 1.5, 0), sunDirection: sun)
        let highOrbit = MetalAtmosphereLUTPass.makeViewIdentity(
            profile: profile, cameraPosition: Vector3(0, profile.topRadius * 3.4, 0), sunDirection: sun)

        XCTAssertEqual(atTop.altitudeBin, 256, "an exo-atmospheric camera pins to the shell top (bin 256)")
        XCTAssertEqual(lowOrbit, atTop,
                       "exo-atmospheric altitude must not churn the view identity")
        XCTAssertEqual(highOrbit, atTop,
                       "two different orbital radii must produce one identity (no per-frame re-bake)")

        // Inside the shell the bin still tracks altitude, so endo-atmospheric cameras vary as before.
        let thickness = profile.topRadius - profile.bottomRadius
        let lowEndo = MetalAtmosphereLUTPass.makeViewIdentity(
            profile: profile,
            cameraPosition: Vector3(0, profile.bottomRadius + thickness * 0.25, 0),
            sunDirection: sun)
        let highEndo = MetalAtmosphereLUTPass.makeViewIdentity(
            profile: profile,
            cameraPosition: Vector3(0, profile.bottomRadius + thickness * 0.75, 0),
            sunDirection: sun)
        XCTAssertEqual(lowEndo.altitudeBin, 64)
        XCTAssertEqual(highEndo.altitudeBin, 192)
        XCTAssertNotEqual(lowEndo, highEndo,
                          "an endo-atmospheric camera must still vary the identity by altitude")
    }

    func testOzoneParametersReachTheLUTPass() {
        let profile = AtmosphereProfile(
            bottomRadius: 100,
            topRadius: 130,
            ozoneAbsorption: Vector3(0.1, 0.2, 0.3))
        let params = MetalAtmosphereLUTPass.makeParams(profile: profile)
        XCTAssertEqual(params.ozone, SIMD4<Float>(0.1, 0.2, 0.3, 30))
    }

    func testRenderBuildsCompleteAtmosphereLUTSet() async throws {
        let renderer = try MetalRenderer()
        renderer.atmosphere = RendererAtmosphereSettings(
            isEnabled: true,
            profile: AtmosphereProfile(
                bottomRadius: 2,
                topRadius: 3,
                rayleighScaleHeight: 0.2,
                mieScaleHeight: 0.08))
        let scene = Scene(environment: SceneEnvironment(background: .proceduralSky(ProceduralSky())))
        let camera = scene.addCamera(position: Vector3(0, 0, 4), lookAt: .zero, fov: 60)

        _ = await renderer.renderImage(scene: scene, camera: camera,
                                       size: CGSize(width: 16, height: 16), supersampleFactor: 1)

        let multiple = try XCTUnwrap(renderer.atmosphereMultipleScatteringLUT)
        XCTAssertEqual(multiple.width, MetalAtmosphereLUTPass.multipleScatteringWidth)
        XCTAssertEqual(multiple.height, MetalAtmosphereLUTPass.multipleScatteringHeight)
        let sky = try XCTUnwrap(renderer.atmosphereSkyViewLUT)
        XCTAssertEqual(sky.width, MetalAtmosphereLUTPass.skyViewWidth)
        XCTAssertEqual(sky.height, MetalAtmosphereLUTPass.skyViewHeight)
        let aerialRadiance = try XCTUnwrap(renderer.atmosphereAerialRadianceLUT)
        let aerialTransmittance = try XCTUnwrap(renderer.atmosphereAerialTransmittanceLUT)
        XCTAssertEqual(aerialRadiance.textureType, .type3D)
        XCTAssertEqual(aerialRadiance.depth, MetalAtmosphereLUTPass.aerialDepth)
        XCTAssertEqual(aerialTransmittance.depth, MetalAtmosphereLUTPass.aerialDepth)
        XCTAssertEqual(renderer.atmosphereViewLUTBuildCount, 1)

        let multiplePixels = readHalfTexture2D(multiple)
        XCTAssertTrue(multiplePixels.allSatisfy { $0.isFinite && $0 >= 0 })
        let multipleRGB = multiplePixels.enumerated().compactMap { index, value in
            index % 4 == 3 ? nil : value
        }
        XCTAssertGreaterThan(multipleRGB.max() ?? 0, 0,
                             "multiple scattering must contain transported energy")
        XCTAssertLessThanOrEqual(multipleRGB.max() ?? 0, 0.081,
                                 "the higher-order source must not veil the terminator")
        let transmittancePixels = readHalfTexture3D(aerialTransmittance)
        XCTAssertTrue(transmittancePixels.allSatisfy { $0.isFinite && $0 >= 0 && $0 <= 1.001 })

        _ = await renderer.renderImage(scene: scene, camera: camera,
                                       size: CGSize(width: 16, height: 16), supersampleFactor: 1)
        XCTAssertEqual(renderer.atmosphereViewLUTBuildCount, 1,
                       "a settled planet-relative view must reuse sky/aerial LUTs")
    }

    private func readHalfTexture2D(_ texture: MTLTexture) -> [Float] {
        let components = 4
        let bytesPerRow = texture.width * components * MemoryLayout<Float16>.size
        var half = [Float16](repeating: 0, count: texture.width * texture.height * components)
        half.withUnsafeMutableBytes { bytes in
            texture.getBytes(
                bytes.baseAddress!,
                bytesPerRow: bytesPerRow,
                from: MTLRegionMake2D(0, 0, texture.width, texture.height),
                mipmapLevel: 0)
        }
        return half.map(Float.init)
    }

    private func readHalfTexture3D(_ texture: MTLTexture) -> [Float] {
        let components = 4
        let bytesPerRow = texture.width * components * MemoryLayout<Float16>.size
        let bytesPerImage = bytesPerRow * texture.height
        var half = [Float16](
            repeating: 0,
            count: texture.width * texture.height * texture.depth * components)
        half.withUnsafeMutableBytes { bytes in
            texture.getBytes(
                bytes.baseAddress!,
                bytesPerRow: bytesPerRow,
                bytesPerImage: bytesPerImage,
                from: MTLRegion(
                    origin: MTLOrigin(x: 0, y: 0, z: 0),
                    size: MTLSize(width: texture.width, height: texture.height, depth: texture.depth)),
                mipmapLevel: 0,
                slice: 0)
        }
        return half.map(Float.init)
    }
}

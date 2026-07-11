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

    func testViewIdentityClampsCoreOnlyExoViewToStopOrbitChurn() {
        // Regression for the exo-atmospheric sky/aerial fix: altitude and camera-up changes must not make
        // a space camera churn the sky-view + aerial 3D LUTs after both consumers have handed off to their
        // per-ray integrators. The core-only identity pins altitude and Sun zenith canonically.
        let profile = AtmosphereProfile(bottomRadius: 6_360, topRadius: 6_420)
        let sun = Vector3(0.70, 0.28, 0.42).normalized()

        // The shell top and blend band still key the live Sun zenith because a LUT contributes there.
        let atTop = MetalAtmosphereLUTPass.makeViewIdentity(
            profile: profile, cameraPosition: Vector3(0, profile.topRadius, 0), sunDirection: sun)
        XCTAssertEqual(atTop.altitudeBin, 256, "an exo-atmospheric camera pins to the shell top (bin 256)")
        XCTAssertNotEqual(atTop.sunZenithBin, 0, "the blend boundary still represents the live Sun zenith")

        // Different radii and radial directions in core-only orbit all share one identity. Before this
        // fix yawing by a fraction of a degree could change sunZenithBin and dispatch all view LUTs again.
        let orbitY = MetalAtmosphereLUTPass.makeViewIdentity(
            profile: profile, cameraPosition: Vector3(0, profile.topRadius * 1.5, 0), sunDirection: sun)
        let orbitZ = MetalAtmosphereLUTPass.makeViewIdentity(
            profile: profile, cameraPosition: Vector3(0, 0, profile.topRadius * 3.4), sunDirection: sun)
        let orbitX = MetalAtmosphereLUTPass.makeViewIdentity(
            profile: profile, cameraPosition: Vector3(profile.topRadius * 8, 0, 0), sunDirection: sun)
        XCTAssertEqual(orbitY.altitudeBin, 256)
        XCTAssertEqual(orbitY.sunZenithBin, 0)
        XCTAssertEqual(orbitZ, orbitY, "orbit yaw/pitch must not churn an invisible LUT identity")
        XCTAssertEqual(orbitX, orbitY, "different core-only orbital radii must share one identity")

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

    func testCoreOnlyOrbitReusesViewLUTWhileCameraDirectionChanges() async throws {
        let renderer = try MetalRenderer()
        renderer.atmosphere = RendererAtmosphereSettings(
            isEnabled: true,
            profile: AtmosphereProfile(bottomRadius: 2, topRadius: 3))
        let scene = Scene(environment: SceneEnvironment(background: .proceduralSky(ProceduralSky())))
        let camera = scene.addCamera(position: Vector3(0, 0, 10), lookAt: .zero, fov: 60)

        _ = await renderer.renderImage(scene: scene, camera: camera,
                                       size: CGSize(width: 16, height: 16), supersampleFactor: 1)
        XCTAssertEqual(renderer.atmosphereViewLUTBuildCount, 1)

        camera.position = Vector3(10, 0, 0)
        camera.lookAt(target: .zero)
        _ = await renderer.renderImage(scene: scene, camera: camera,
                                       size: CGSize(width: 16, height: 16), supersampleFactor: 1)
        camera.position = Vector3(0, 10, 0)
        camera.lookAt(target: .zero)
        _ = await renderer.renderImage(scene: scene, camera: camera,
                                       size: CGSize(width: 16, height: 16), supersampleFactor: 1)

        XCTAssertEqual(renderer.atmosphereViewLUTBuildCount, 1,
                       "core-only orbit must not rebuild view LUTs as camera-up changes")
    }

    func testSkyLUTToInlineHandoffIsRadiometricallyContinuous() async throws {
        // Keep world-space rays fixed while moving their origins through vacuum. Their atmosphere segments
        // are identical at every radius, so any color excursion is caused by the LUT/inline handoff rather
        // than parallax, animation, or image comparison noise. The oblique chord catches transport-model
        // drift; the radial chord also catches the LUT's under-resolved polar row. This exercises the shipped
        // Metal fragment path and actual RGBA8 presentation transform; no golden screenshot is involved.
        let profile = AtmosphereProfile(
            bottomRadius: 2,
            topRadius: 3,
            rayleighScattering: Vector3(0.30, 0.70, 1.60),
            rayleighScaleHeight: 0.16,
            mieScattering: 0.10,
            mieAbsorption: 0.02,
            mieScaleHeight: 0.04,
            mieAnisotropy: 0.72,
            ozoneAbsorption: Vector3(0.035, 0.105, 0.006),
            groundAlbedo: Vector3(0.1, 0.1, 0.1),
            intensity: 1)
        let sky = ProceduralSky(
            zenithColor: .zero,
            horizonColor: .zero,
            groundColor: .zero,
            colorEncoding: .linear,
            // No directional light: the LUT and inline paths must both use this authored Sun direction.
            sunDirection: Vector3(0.78, 0.22, 0.59).normalized(),
            sunColor: Vector3(1, 1, 1),
            sunIntensity: 4,
            sunGlowExponent: 2_000)
        let scene = Scene(environment: SceneEnvironment(background: .proceduralSky(sky)))
        let topEntry = Vector3(0, 0, profile.topRadius)
        let rays = [
            (name: "oblique", direction: Vector3(0.6, 0, -0.8)),
            (name: "radial", direction: Vector3(0, 0, -1)),
        ]
        let rayDirection = rays[0].direction
        let camera = scene.addCamera(position: topEntry,
                                     lookAt: topEntry + rayDirection, fov: 45)
        let renderer = try MetalRenderer()
        renderer.atmosphere = RendererAtmosphereSettings(isEnabled: true, profile: profile)

        let size = CGSize(width: 17, height: 17)
        let centerPixel = (8 * 17 + 8) * 4
        for ray in rays {
            var samples: [SIMD3<Int>] = []
            for step in 0...30 {
                let fraction = Float(step) / 30
                let radius = profile.topRadius * (1 + 0.15 * fraction)
                // Move backwards along the ray so its atmosphere entry/chord remain exactly fixed while
                // the camera radius traverses the handoff band.
                let entryDotRay = Vector3.dot(topEntry, ray.direction)
                let vacuumDistance = entryDotRay
                    + sqrt(entryDotRay * entryDotRay + radius * radius
                           - profile.topRadius * profile.topRadius)
                camera.position = topEntry - ray.direction * vacuumDistance
                camera.lookAt(target: camera.position + ray.direction)
                let result = await renderer.renderImage(
                    scene: scene, camera: camera, size: size, supersampleFactor: 1)
                let rendered = try XCTUnwrap(result)
                samples.append(SIMD3<Int>(
                    Int(rendered.rgba8Pixels[centerPixel]),
                    Int(rendered.rgba8Pixels[centerPixel + 1]),
                    Int(rendered.rgba8Pixels[centerPixel + 2])))
            }

            let adjacentDeltas = zip(samples, samples.dropFirst()).map { lhs, rhs in
                max(abs(rhs.x - lhs.x), abs(rhs.y - lhs.y), abs(rhs.z - lhs.z))
            }
            let channelExcursion = (0..<3).map { channel in
                let values = samples.map { $0[channel] }
                return (values.max() ?? 0) - (values.min() ?? 0)
            }.max() ?? 0
            let peakSignal = samples.reduce(0) { peak, sample in
                max(peak, max(sample.x, max(sample.y, sample.z)))
            }
            XCTAssertGreaterThan(
                peakSignal, 4,
                "\(ray.name) handoff rendered no atmosphere signal; an all-black sequence cannot prove continuity")
            XCTAssertLessThanOrEqual(
                adjacentDeltas.max() ?? 0, 2,
                "\(ray.name) LUT/inline blend introduced a visible one-step color jump: \(samples)")
            XCTAssertLessThanOrEqual(
                channelExcursion, 3,
                "unchanged \(ray.name) atmosphere ray changed color through the handoff: \(samples)")
        }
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

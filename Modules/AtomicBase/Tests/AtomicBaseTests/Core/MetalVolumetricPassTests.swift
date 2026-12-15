//
//  MetalVolumetricPassTests.swift
//  AtomicBaseTests
//
// Deferred reduced-resolution volumetrics: the volumetric integral is evaluated
//  in its own pass against the resolved opaque depth and composited back before tone mapping. These
//  tests drive `MetalVolumetricPass` directly with a constant-depth scene and a homogeneous medium,
//  so the expected in-scatter/transmittance are analytic:
//
//      T = exp(-extinction * distance),  in-scatter ≈ ambient * (1 - T)   (scattering-only medium)
//
//  and the pass encodes alpha = 1 - T for the premultiplied source-over composite.
//

import XCTest
import Metal
import simd
@testable import AtomicBase

@MainActor
final class MetalVolumetricPassTests: XCTestCase {
    private struct Harness {
        let device: MTLDevice
        let queue: MTLCommandQueue
        let forwardPass: MetalForwardRenderPass
        let volumetricPass: MetalVolumetricPass
        let snapshot: RenderFrameSnapshot
        let lightBuffer: MTLBuffer
    }

    private let fullSize = 8
    private let reducedSize = 4

    private func makeHarness() throws -> Harness {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal device unavailable") }
        let queue = try XCTUnwrap(device.makeCommandQueue())
        let library = try makeAtomicBaseLibrary(device: device)
        let resourceCache = MetalResourceCache(device: device)
        let forwardPass = MetalForwardRenderPass(
            device: device,
            materialBinder: MetalMaterialBinder(resourceCache: resourceCache),
            resourceCache: resourceCache,
            frameSlotCount: 3
        )
        let volumetricPass = try MetalVolumetricPass(device: device, library: library)

        // No lights: the march sees only the constant ambient in-scatter, keeping the expected
        // values analytic. The uploaded buffer is the same one the frame's forward encodes bind.
        let scene = Scene(environment: SceneEnvironment(background: .color(.zero), ambientLight: .none))
        let cameraNode = scene.addCamera(position: .zero, lookAt: Vector3(0, 0, 1), fov: 60)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        camera.setAspect(width: 8, height: 8)
        let snapshot = RenderFrameSnapshot.make(scene: scene, camera: camera)
        let lightBuffer = try XCTUnwrap(forwardPass.makeVolumetricLightBuffer(
            snapshot: snapshot,
            shadows: emptyShadowBindings(),
            frameSlot: 0
        ))
        return Harness(
            device: device,
            queue: queue,
            forwardPass: forwardPass,
            volumetricPass: volumetricPass,
            snapshot: snapshot,
            lightBuffer: lightBuffer
        )
    }

    /// A homogeneous scattering medium against a constant device depth of 0.5 under an identity
    /// view-projection: the marched endpoint of pixel (1,1) in the 4×4 reduced target is
    /// world (-0.25, 0.25, 0.5), distance √0.375, so T = exp(-√0.375) and the output must carry
    /// alpha = 1 - T with in-scatter ≈ ambient · (1 - T).
    func testUniformMediumMatchesAnalyticTransmittanceAndAmbientInScatter() throws {
        let harness = try makeHarness()
        let outputs = try encodeVolumetrics(harness: harness, sceneClearDepth: 0.5, jitterStrength: 0)

        let distance = Float(0.375).squareRoot()
        let expectedAlpha = 1 - exp(-distance)
        let ambient = SIMD3<Float>(0.5, 0.25, 0.125)

        let pixel = readPixelRGBA16F(outputs.scatter, 1, 1, device: harness.device, queue: harness.queue)
        XCTAssertEqual(pixel.3, expectedAlpha, accuracy: 0.02, "coverage must encode 1 - transmittance")
        XCTAssertEqual(pixel.0, ambient.x * expectedAlpha, accuracy: 0.02, "in-scatter tends toward ambient * (1 - T)")
        XCTAssertEqual(pixel.1, ambient.y * expectedAlpha, accuracy: 0.02)
        XCTAssertEqual(pixel.2, ambient.z * expectedAlpha, accuracy: 0.02)
        // The hue must be the ambient color's, not a grey shift.
        XCTAssertGreaterThan(pixel.0, pixel.1)
        XCTAssertGreaterThan(pixel.1, pixel.2)

        let marched = readPixelR32F(outputs.depth, 1, 1, device: harness.device, queue: harness.queue)
        XCTAssertEqual(marched, 0.5, accuracy: 0.001, "the marched depth output feeds the depth-aware upsample")
    }

    /// Sky/background pixels (device depth = 1) march the camera ray to the medium's `maxDistance`:
    /// shafts and haze must read against openings instead of cutting off at the geometry silhouette.
    /// In a homogeneous medium the sky path is at least as long as any geometry path, so its
    /// in-scatter coverage must be at least the geometry pixel's.
    func testSkyPixelsGatherInScatterToMaxDistance() throws {
        let harness = try makeHarness()
        let geometry = try encodeVolumetrics(harness: harness, sceneClearDepth: 0.5, jitterStrength: 0)
        let sky = try encodeVolumetrics(harness: harness, sceneClearDepth: 1.0, jitterStrength: 0)

        for x in 0..<reducedSize {
            let skyPixel = readPixelRGBA16F(sky.scatter, x, 2, device: harness.device, queue: harness.queue)
            let geometryPixel = readPixelRGBA16F(geometry.scatter, x, 2, device: harness.device, queue: harness.queue)
            XCTAssertGreaterThan(skyPixel.3, 0, "sky must gather in-scatter, not composite as a no-op")
            XCTAssertGreaterThanOrEqual(
                skyPixel.3, geometryPixel.3 - 0.001,
                "the sky ray marches at least as far as a geometry ray, so it scatters at least as much"
            )
        }

        // The marched-depth output keeps the raw device depth so the depth-aware upsample still
        // weights sky against sky.
        let marched = readPixelR32F(sky.depth, 1, 1, device: harness.device, queue: harness.queue)
        XCTAssertEqual(marched, 1.0, accuracy: 0.001)
    }

    /// Jitter dithers the march start per pixel. A homogeneous medium integrates identically at any
    /// step offset, so this uses a height-falloff (heterogeneous) medium where the offset genuinely
    /// changes the sampled densities: the jittered result must differ per pixel from the centered
    /// march (banding → unstructured noise) while preserving the mean (no brightness shift).
    func testJitterDithersHeterogeneousMediumWithoutBrightnessShift() throws {
        let harness = try makeHarness()
        // heightFalloff 2 above height 0: rays toward the upper half of the frame cross a density
        // gradient (exp(-2y) from 1 down to ~0.6), so the step offset changes what they sample.
        let centered = try encodeVolumetrics(
            harness: harness, sceneClearDepth: 0.5, jitterStrength: 0, heightFalloff: 2, height: 0)
        let jittered = try encodeVolumetrics(
            harness: harness, sceneClearDepth: 0.5, jitterStrength: 1, heightFalloff: 2, height: 0)

        var centeredMeanAlpha: Float = 0
        var jitteredMeanAlpha: Float = 0
        var centeredMeanRed: Float = 0
        var jitteredMeanRed: Float = 0
        var maxDifference: Float = 0
        for y in 0..<reducedSize {
            for x in 0..<reducedSize {
                let base = readPixelRGBA16F(centered.scatter, x, y, device: harness.device, queue: harness.queue)
                let dithered = readPixelRGBA16F(jittered.scatter, x, y, device: harness.device, queue: harness.queue)
                centeredMeanAlpha += base.3
                jitteredMeanAlpha += dithered.3
                centeredMeanRed += base.0
                jitteredMeanRed += dithered.0
                maxDifference = max(maxDifference, abs(dithered.3 - base.3))
                maxDifference = max(maxDifference, abs(dithered.0 - base.0))
            }
        }
        let pixelCount = Float(reducedSize * reducedSize)
        XCTAssertGreaterThan(maxDifference, 0.0005,
                             "jitter must actually move the sample positions (per-pixel dither)")
        XCTAssertEqual(jitteredMeanAlpha / pixelCount, centeredMeanAlpha / pixelCount, accuracy: 0.01,
                       "dithering must preserve mean coverage (no fog-thickness shift)")
        XCTAssertEqual(jitteredMeanRed / pixelCount, centeredMeanRed / pixelCount, accuracy: 0.01,
                       "dithering must preserve mean in-scatter (no brightness shift)")
    }

    /// Looking at a light through a medium, the photons and the viewing ray travel in
    /// opposite directions. Positive anisotropy must favour this view in both renderers.
    func testPositiveAnisotropyFavoursLookingTowardTheLight() async throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Metal device unavailable") }
        let scene = Scene(environment: SceneEnvironment(background: .color(.zero), ambientLight: .none))
        let camera = scene.addCamera(position: .zero, lookAt: Vector3(0, 0, -1), fov: 40)
        let sun = scene.addLight(type: .directional, intensity: 1, position: Vector3(0, 0, -1))
        sun.lookAt(target: .zero)
        let black = BasicMaterial(color: .zero)
        black.lightingEnabled = false
        scene.addMesh(name: "Black backdrop", mesh: Primitives.cube(size: 4),
                      material: black, position: Vector3(0, 0, -6), castsShadows: false)
        let renderer = try MetalRenderer()
        renderer.pathTracerSettings.samplingBudget = .fixedSamples(2)
        renderer.bloom.isEnabled = false
        let size = CGSize(width: 32, height: 32)
        let lamp = scene.addLight(type: .point, intensity: 1, range: 10, position: Vector3(0, 0, -3.5))
        let lampLight = try XCTUnwrap(lamp.getComponent(LightComponent.self))
        let sunLight = try XCTUnwrap(sun.getComponent(LightComponent.self))
        func center(_ g: Float, local: Float? = nil) async throws -> Int {
            renderer.volumetric = RendererVolumetricSettings(
                isEnabled: true, scattering: 0.3, anisotropy: g, localLightAnisotropy: local, ambientIntensity: 0, maxDistance: 3)
            let result: RenderedImage?
            if renderer.renderMode == .realtime {
                result = await renderer.renderAccumulatedImage(scene: scene, camera: camera, size: size, frames: 2)
            } else {
                result = await renderer.renderPathTracerImage(scene: scene, camera: camera, size: size,
                    options: RenderImageOptions(supersampleFactor: 1), onSampleProgress: nil)
            }
            let image = try XCTUnwrap(result)
            return Int(image.rgba8Pixels[(16 * image.width + 16) * 4])
        }
        for mode in [RendererMode.realtime, .pathTracer] {
            renderer.renderMode = mode
            sunLight.participatesInVolumetrics = true
            lampLight.participatesInVolumetrics = false
            let forward = try await center(0.5)
            let isotropic = try await center(0)
            let backward = try await center(-0.5)
            XCTAssertGreaterThan(forward, isotropic, "\(mode)")
            XCTAssertGreaterThan(isotropic, backward, "\(mode)")
            let sunWithOverride = try await center(0.5, local: -0.5)
            XCTAssertEqual(sunWithOverride, forward, accuracy: 1, "\(mode)")

            sunLight.participatesInVolumetrics = false
            lampLight.participatesInVolumetrics = true
            let inherited = try await center(0.5)
            let overridden = try await center(-0.5, local: 0.5)
            let reversed = try await center(0.5, local: -0.5)
            XCTAssertEqual(overridden, inherited, accuracy: 2, "\(mode)")
            XCTAssertGreaterThan(overridden, reversed, "\(mode)")
        }
    }

    /// Two metres of air in front of an unlit wall have the same optical depth whether the
    /// camera is at the box or well outside it. A foreground hit must exclude the whole box.
    func testVolumetricBoundsKeepDistantMediumAndRejectOccludedAndMissedRays() async throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Metal device unavailable") }
        let scene = Scene(environment: SceneEnvironment(background: .color(.zero), ambientLight: .none))
        let black = BasicMaterial(color: .zero)
        black.lightingEnabled = false
        scene.addMesh(name: "Wall", mesh: Primitives.cube(size: 4), material: black,
                      position: Vector3(0, 0, -6), castsShadows: false)
        let renderer = try MetalRenderer()
        renderer.pathTracerSettings.samplingBudget = .fixedSamples(2)
        renderer.bloom.isEnabled = false
        let size = CGSize(width: 32, height: 32)
        func center(from z: Float, x: Float = 0, depth: Float = -3,
                    mask: SIMD32<UInt32>? = nil) async throws -> Int {
            let camera = scene.addCamera(position: Vector3(0, 0, z), lookAt: Vector3(0, 0, -4), fov: 40)
            let bounds = AxisAlignedBoundingBox(min: Vector3(x - 4, -4, depth), max: Vector3(x + 4, 4, depth + 2))
            renderer.volumetric = RendererVolumetricSettings(
                isEnabled: true, scattering: 0.3, ambientColor: Vector3(1, 1, 1), ambientIntensity: 1,
                maxDistance: 2, worldBounds: bounds, footprintMask: mask)
            let result: RenderedImage?
            if renderer.renderMode == .realtime {
                result = await renderer.renderAccumulatedImage(scene: scene, camera: camera, size: size, frames: 2)
            } else {
                result = await renderer.renderPathTracerImage(scene: scene, camera: camera, size: size,
                    options: RenderImageOptions(supersampleFactor: 1), onSampleProgress: nil)
            }
            let image = try XCTUnwrap(result)
            return Int(image.rgba8Pixels[(16 * image.width + 16) * 4])
        }
        for mode in [RendererMode.realtime, .pathTracer] {
            renderer.renderMode = mode
            let near = try await center(from: -1)
            let far = try await center(from: 15)
            let miss = try await center(from: 15, x: 8)
            let hidden = try await center(from: 15, depth: -8)
            let outside = try await center(from: 15, mask: SIMD32(repeating: 0xff))
            let inside = try await center(from: 15, mask: SIMD32(repeating: 0x00ffff00))
            XCTAssertLessThan(outside, 5, "\(mode)")
            XCTAssertEqual(inside, near, accuracy: 3, "\(mode)")
            XCTAssertGreaterThan(near, 40, "\(mode)")
            XCTAssertEqual(far, near, accuracy: 3, "\(mode)")
            XCTAssertLessThan(miss, 5, "\(mode)")
            XCTAssertLessThan(hidden, 5, "\(mode)")
        }
    }

    // MARK: - encode helper

    private func encodeVolumetrics(
        harness: Harness,
        sceneClearDepth: Double,
        jitterStrength: Float,
        heightFalloff: Float = 0,
        height: Float = 0
    ) throws -> (scatter: MTLTexture, depth: MTLTexture) {
        let volumetric = RendererVolumetricSettings(
            isEnabled: true,
            scattering: 1,
            absorption: 0,
            anisotropy: 0,
            ambientColor: Vector3(0.5, 0.25, 0.125),
            ambientIntensity: 1,
            maxDistance: 60,
            sampleCount: 16,
            heightFalloff: heightFalloff,
            height: height,
            jitterStrength: jitterStrength
        )
        let options = MetalForwardRenderPass.RenderOptions(
            debugViewMode: .shaded,
            exposure: 0,
            toneMappingMode: .none,
            fog: RendererFogSettings(),
            volumetric: volumetric,
            specularAntialiasing: RendererSpecularAntialiasingSettings(),
            atmosphere: RendererAtmosphereSettings(),
            foregroundLayer: RendererForegroundLayerSettings(),
            shadowSettings: RendererShadowSettings(),
            viewportGrid: nil,
            isWireframeModeEnabled: false
        )
        let environment = MetalForwardRenderPass.EnvironmentBindings(
            equirectTexture: nil,
            environmentCubeTexture: nil,
            environmentIsCube: false,
            intensity: 1,
            irradianceTexture: nil,
            prefilteredTexture: nil,
            brdfLUTTexture: nil,
            hasDiffuseIBL: false,
            hasSpecularIBL: false,
            maxSpecularMip: 0,
            atmosphereTransmittanceLUT: nil
        )
        // Identity view-projection + camera at the origin keep depth-to-world reconstruction
        // analytic: uv -> ndc -> world = (ndc.x, ndc.y, deviceDepth).
        let frameUniforms = harness.forwardPass.makeFrameUniforms(
            snapshot: harness.snapshot,
            viewProjection: matrix_identity_float4x4,
            cameraPosition: .zero,
            time: 0,
            shadowFrame: .disabled,
            environment: environment,
            shadows: emptyShadowBindings(),
            options: options
        )

        let device = harness.device
        let sceneDepth = try XCTUnwrap(makeTexture(
            device, fullSize, fullSize, .depth32Float, usage: [.renderTarget, .shaderRead]))
        let scatter = try XCTUnwrap(makeTexture(
            device, reducedSize, reducedSize, .rgba16Float, usage: [.renderTarget, .shaderRead]))
        let marchedDepth = try XCTUnwrap(makeTexture(
            device, reducedSize, reducedSize, .r32Float, usage: [.renderTarget, .shaderRead]))

        let cmd = try XCTUnwrap(harness.queue.makeCommandBuffer())
        // Fill the "resolved opaque depth" with a constant device depth via a clear-only pass.
        let clear = MTLRenderPassDescriptor()
        clear.depthAttachment.texture = sceneDepth
        clear.depthAttachment.loadAction = .clear
        clear.depthAttachment.storeAction = .store
        clear.depthAttachment.clearDepth = sceneClearDepth
        try XCTUnwrap(cmd.makeRenderCommandEncoder(descriptor: clear)).endEncoding()

        harness.volumetricPass.encode(
            sceneDepth: sceneDepth,
            directionalShadowTexture: nil,
            pointShadowCubeArray: nil,
            spotShadowDepthArray: nil,
            lightBuffer: harness.lightBuffer,
            frameUniforms: frameUniforms,
            inverseViewProjection: matrix_identity_float4x4,
            colorTarget: scatter,
            depthTarget: marchedDepth,
            commandBuffer: cmd
        )
        cmd.commit()
        cmd.waitUntilCompleted()
        return (scatter, marchedDepth)
    }

    // MARK: - helpers

    private func emptyShadowBindings() -> MetalForwardRenderPass.ShadowBindings {
        MetalForwardRenderPass.ShadowBindings(
            directionalDepthTexture: nil,
            pointShadowCubeArray: nil,
            pointShadowSlices: [],
            spotShadowDepthArray: nil,
            spotShadowSlices: [],
            spotShadowViewProjections: [],
            spotShadowTexelSize: 0,
            spotShadowNormalOffset: 0
        )
    }

    private func makeTexture(
        _ device: MTLDevice, _ w: Int, _ h: Int, _ format: MTLPixelFormat, usage: MTLTextureUsage
    ) -> MTLTexture? {
        let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: format, width: w, height: h, mipmapped: false)
        d.usage = usage
        d.storageMode = .private
        return device.makeTexture(descriptor: d)
    }

    private func readPixelRGBA16F(
        _ tex: MTLTexture, _ x: Int, _ y: Int, device: MTLDevice, queue: MTLCommandQueue
    ) -> (Float, Float, Float, Float) {
        let bytesPerRow = tex.width * 4 * MemoryLayout<Float16>.stride
        let buffer = device.makeBuffer(length: bytesPerRow * tex.height, options: .storageModeShared)!
        blit(tex, into: buffer, bytesPerRow: bytesPerRow, queue: queue)
        let ptr = buffer.contents().bindMemory(to: Float16.self, capacity: tex.width * tex.height * 4)
        let i = (y * tex.width + x) * 4
        return (Float(ptr[i]), Float(ptr[i + 1]), Float(ptr[i + 2]), Float(ptr[i + 3]))
    }

    private func readPixelR32F(
        _ tex: MTLTexture, _ x: Int, _ y: Int, device: MTLDevice, queue: MTLCommandQueue
    ) -> Float {
        let bytesPerRow = tex.width * MemoryLayout<Float>.stride
        let buffer = device.makeBuffer(length: bytesPerRow * tex.height, options: .storageModeShared)!
        blit(tex, into: buffer, bytesPerRow: bytesPerRow, queue: queue)
        let ptr = buffer.contents().bindMemory(to: Float.self, capacity: tex.width * tex.height)
        return ptr[y * tex.width + x]
    }

    private func blit(_ tex: MTLTexture, into buffer: MTLBuffer, bytesPerRow: Int, queue: MTLCommandQueue) {
        let cmd = queue.makeCommandBuffer()!
        let blit = cmd.makeBlitCommandEncoder()!
        blit.copy(from: tex, sourceSlice: 0, sourceLevel: 0, sourceOrigin: MTLOrigin(x: 0, y: 0, z: 0),
                  sourceSize: MTLSize(width: tex.width, height: tex.height, depth: 1),
                  to: buffer, destinationOffset: 0, destinationBytesPerRow: bytesPerRow,
                  destinationBytesPerImage: bytesPerRow * tex.height)
        blit.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()
    }

    private func makeAtomicBaseLibrary(device: MTLDevice) throws -> MTLLibrary {
        for bundle in [Bundle(for: MetalVolumetricPassTests.self), Bundle.main] {
            if let url = bundle.url(forResource: "Atomic_AtomicBase", withExtension: "bundle"),
               let resourceBundle = Bundle(url: url),
               let library = try? device.makeDefaultLibrary(bundle: resourceBundle) {
                return library
            }
            if let library = try? device.makeDefaultLibrary(bundle: bundle) {
                return library
            }
        }
        throw XCTSkip("AtomicBase Metal library unavailable")
    }
}

import Metal
import XCTest
import simd
@testable import AtomicBase

/// Analytic correctness harness for the volumetric single-scattering march, deterministic and
/// screenshot-free: for a homogeneous medium with ambient-only in-scatter (no lights, no height
/// falloff) the integral has a closed form —
///
///     transmittance(D) = exp(-σ_t·D)
///     inScatter(D)     = ambient·σ_s/σ_t · (1 − exp(-σ_t·D))
///
/// so the marched output can be compared against ground truth to a tight tolerance at every pixel.
/// With the energy-conserving per-step form (Frostbite / Hillaire SIGGRAPH 2015), the homogeneous
/// case is *exact* for any sample count — the tolerance below pins that; the rectangle rule it
/// replaced overshot by >10% on long marches.
@MainActor
final class VolumetricIntegralCorrectnessTests: XCTestCase {
    private let size = 32

    private struct Output {
        let scatter: [SIMD4<Float>]  // rgb premultiplied in-scatter, a = coverage (1 - transmittance)
    }

    private func runMarch(
        marchDistance: Float,
        sampleCount: Float,
        scattering: Float,
        absorption: Float,
        ambient: SIMD3<Float>,
        surfaceViewZ: Float
    ) throws -> Output {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal device unavailable") }
        let queue = try XCTUnwrap(device.makeCommandQueue())
        let library = try makeAtomicBaseLibrary(device: device)
        let pass = try MetalVolumetricPass(device: device, library: library)

        // Empty scene + camera: the frame uniforms are built through the renderer's own helper so
        // the volumetric block is packed exactly as production packs it.
        let scene = Scene(environment: SceneEnvironment(background: .color(.zero), ambientLight: .none))
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 0), lookAt: Vector3(0, 0, -1), fov: 60)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        camera.setAspect(width: Float(size), height: Float(size))
        let projection = camera.projectionMatrix
        let a = projection[2, 2], b = projection[2, 3]

        // Flat depth: every pixel sees a surface at `surfaceViewZ` metres.
        let depthDescriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .depth32Float, width: size, height: size, mipmapped: false)
        depthDescriptor.usage = [.renderTarget, .shaderRead]
        depthDescriptor.storageMode = .private
        let depth = try XCTUnwrap(device.makeTexture(descriptor: depthDescriptor))
        var depthValues = [Float](repeating: b / surfaceViewZ - a, count: size * size)
        let bytesPerRow = size * MemoryLayout<Float>.stride
        let staging = try XCTUnwrap(device.makeBuffer(
            bytes: &depthValues, length: bytesPerRow * size, options: .storageModeShared))
        let uploadCmd = try XCTUnwrap(queue.makeCommandBuffer())
        let upload = try XCTUnwrap(uploadCmd.makeBlitCommandEncoder())
        upload.copy(from: staging, sourceOffset: 0, sourceBytesPerRow: bytesPerRow,
                    sourceBytesPerImage: bytesPerRow * size,
                    sourceSize: MTLSize(width: size, height: size, depth: 1),
                    to: depth, destinationSlice: 0, destinationLevel: 0,
                    destinationOrigin: MTLOrigin(x: 0, y: 0, z: 0))
        upload.endEncoding()
        uploadCmd.commit()
        uploadCmd.waitUntilCompleted()

        let colorDescriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .rgba16Float, width: size, height: size, mipmapped: false)
        colorDescriptor.usage = [.renderTarget, .shaderRead]
        colorDescriptor.storageMode = .private
        let color = try XCTUnwrap(device.makeTexture(descriptor: colorDescriptor))
        let marchedDepthDescriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .r32Float, width: size, height: size, mipmapped: false)
        marchedDepthDescriptor.usage = [.renderTarget, .shaderRead]
        marchedDepthDescriptor.storageMode = .private
        let marchedDepth = try XCTUnwrap(device.makeTexture(descriptor: marchedDepthDescriptor))

        let snapshot = RenderFrameSnapshot.make(scene: scene, camera: camera)
        let viewProjection = (camera.projectionMatrix * camera.viewMatrix).metalSIMD
        let resourceCache = MetalResourceCache(device: device)
        let forwardPass = MetalForwardRenderPass(
            device: device,
            materialBinder: MetalMaterialBinder(resourceCache: resourceCache),
            resourceCache: resourceCache,
            frameSlotCount: 3
        )
        let environment = MetalForwardRenderPass.EnvironmentBindings(
            equirectTexture: nil, environmentCubeTexture: nil, environmentIsCube: false,
            intensity: 1, irradianceTexture: nil, prefilteredTexture: nil, brdfLUTTexture: nil,
            hasDiffuseIBL: false, hasSpecularIBL: false, maxSpecularMip: 0,
            atmosphereTransmittanceLUT: nil
        )
        let shadows = MetalForwardRenderPass.ShadowBindings(
            directionalDepthTexture: nil, pointShadowCubeArray: nil, pointShadowSlices: [],
            spotShadowDepthArray: nil, spotShadowSlices: [], spotShadowViewProjections: [],
            spotShadowTexelSize: 0, spotShadowNormalOffset: 0
        )
        let volumetric = RendererVolumetricSettings(
            isEnabled: true, scattering: scattering, absorption: absorption,
            ambientColor: Vector3(ambient.x, ambient.y, ambient.z), ambientIntensity: 1,
            maxDistance: marchDistance, sampleCount: Int(sampleCount), heightFalloff: 0)
        let options = MetalForwardRenderPass.RenderOptions(
            debugViewMode: .shaded, exposure: 0, toneMappingMode: .none,
            fog: RendererFogSettings(), volumetric: volumetric,
            specularAntialiasing: RendererSpecularAntialiasingSettings(),
            atmosphere: RendererAtmosphereSettings(),
            foregroundLayer: RendererForegroundLayerSettings(),
            shadowSettings: RendererShadowSettings(), viewportGrid: nil,
            isWireframeModeEnabled: false
        )
        let frame = forwardPass.makeFrameUniforms(
            snapshot: snapshot, viewProjection: viewProjection, cameraPosition: Vector3(0, 0, 0),
            time: 0, shadowFrame: .disabled, environment: environment, shadows: shadows,
            options: options
        )
        let lightBuffer = try XCTUnwrap(device.makeBuffer(length: 256, options: .storageModeShared))

        let cmd = try XCTUnwrap(queue.makeCommandBuffer())
        pass.encode(
            sceneDepth: depth,
            directionalShadowTexture: nil,
            pointShadowCubeArray: nil,
            spotShadowDepthArray: nil,
            lightBuffer: lightBuffer,
            frameUniforms: frame,
            inverseViewProjection: simd_inverse(viewProjection),
            colorTarget: color,
            depthTarget: marchedDepth,
            commandBuffer: cmd
        )
        cmd.commit()
        cmd.waitUntilCompleted()

        let outBytesPerRow = size * MemoryLayout<SIMD4<Float16>>.stride
        let buffer = try XCTUnwrap(device.makeBuffer(length: outBytesPerRow * size, options: .storageModeShared))
        let readCmd = try XCTUnwrap(queue.makeCommandBuffer())
        let blit = try XCTUnwrap(readCmd.makeBlitCommandEncoder())
        blit.copy(from: color, sourceSlice: 0, sourceLevel: 0, sourceOrigin: MTLOrigin(x: 0, y: 0, z: 0),
                  sourceSize: MTLSize(width: size, height: size, depth: 1),
                  to: buffer, destinationOffset: 0, destinationBytesPerRow: outBytesPerRow,
                  destinationBytesPerImage: outBytesPerRow * size)
        blit.endEncoding()
        readCmd.commit()
        readCmd.waitUntilCompleted()
        let pointer = buffer.contents().bindMemory(to: SIMD4<Float16>.self, capacity: size * size)
        let scatter = (0..<(size * size)).map { index -> SIMD4<Float> in
            let v = pointer[index]
            return SIMD4<Float>(Float(v.x), Float(v.y), Float(v.z), Float(v.w))
        }
        return Output(scatter: scatter)
    }

    private func makeAtomicBaseLibrary(device: MTLDevice) throws -> MTLLibrary {
        for bundle in [Bundle(for: VolumetricIntegralCorrectnessTests.self), Bundle.main] {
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

    /// The homogeneous ambient-only integral against its closed form. The energy-conserving
    /// per-step integration makes this exact up to fp16 storage and the (small) per-pixel march
    /// length variation, so the tolerance is tight; the rectangle rule it replaced measured
    /// ~12% high on this setup.
    func testHomogeneousMediumMatchesClosedForm() throws {
        let scattering: Float = 0.06
        let absorption: Float = 0.02
        let extinction = scattering + absorption
        let ambient = SIMD3<Float>(1, 0.8, 0.6)
        let marchDistance: Float = 24
        let surfaceViewZ: Float = 50 // surface beyond the march: full march distance everywhere

        for sampleCount in [Float(8), 16, 32] {
            let output = try runMarch(
                marchDistance: marchDistance, sampleCount: sampleCount,
                scattering: scattering, absorption: absorption,
                ambient: ambient, surfaceViewZ: surfaceViewZ)

            // Center pixel: the ray direction is (almost) the view axis, so the marched world
            // distance ≈ marchDistance (edge pixels march the same parametric distance along a
            // tilted ray; the integral is 1D in travel distance, so the closed form holds per ray).
            let center = output.scatter[size / 2 * size + size / 2]
            let expectedTransmittance = exp(-extinction * marchDistance)
            let expectedScatter = ambient * (scattering / extinction) * (1 - expectedTransmittance)

            XCTAssertEqual(center.w, 1 - expectedTransmittance, accuracy: 0.01,
                           "coverage at \(sampleCount) samples")
            XCTAssertEqual(center.x, expectedScatter.x, accuracy: 0.015, "R at \(sampleCount) samples")
            XCTAssertEqual(center.y, expectedScatter.y, accuracy: 0.015, "G at \(sampleCount) samples")
            XCTAssertEqual(center.z, expectedScatter.z, accuracy: 0.015, "B at \(sampleCount) samples")
        }
    }

    /// Sample-count invariance for the homogeneous case: with per-step analytic integration the
    /// result must not drift as the step count changes (piecewise-constant density is integrated
    /// exactly per step). Guards against reintroducing step-size-dependent energy error — the
    /// source of visible banding drift when quality settings change.
    func testHomogeneousResultIsSampleCountInvariant() throws {
        let output8 = try runMarch(
            marchDistance: 24, sampleCount: 8, scattering: 0.06, absorption: 0.02,
            ambient: SIMD3<Float>(1, 1, 1), surfaceViewZ: 50)
        let output32 = try runMarch(
            marchDistance: 24, sampleCount: 32, scattering: 0.06, absorption: 0.02,
            ambient: SIMD3<Float>(1, 1, 1), surfaceViewZ: 50)
        let center8 = output8.scatter[size / 2 * size + size / 2]
        let center32 = output32.scatter[size / 2 * size + size / 2]
        XCTAssertEqual(center8.x, center32.x, accuracy: 0.01)
        XCTAssertEqual(center8.w, center32.w, accuracy: 0.01)
    }

    /// A surface inside the medium clamps the march: the coverage behind a wall at 6 m in the same
    /// fog must match the closed form for D = 6, not the full march distance.
    func testSurfaceClampsTheMarch() throws {
        let scattering: Float = 0.06
        let absorption: Float = 0.02
        let extinction = scattering + absorption
        let output = try runMarch(
            marchDistance: 24, sampleCount: 32, scattering: scattering, absorption: absorption,
            ambient: SIMD3<Float>(1, 1, 1), surfaceViewZ: 6)
        let center = output.scatter[size / 2 * size + size / 2]
        XCTAssertEqual(center.w, 1 - exp(-extinction * 6), accuracy: 0.01)
    }
}

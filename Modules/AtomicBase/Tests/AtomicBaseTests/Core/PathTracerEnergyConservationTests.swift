import CoreGraphics
import Metal
import XCTest
@testable import AtomicBase

/// Analytic energy checks for the path tracer: scenes whose converged answer is known exactly.
///
/// The furnace is a white plane in an even environment of radiance 0.1 seen from above, with no lamps or
/// ambient fill. Whatever share of light the plane reflects, transmits or scatters, the light leaving it
/// toward the camera is the environment's 0.1 again: any other value is energy the integrator invented or
/// lost. Each estimator (light sampling on or off, any depth) must converge to it.
@MainActor
final class PathTracerEnergyConservationTests: XCTestCase {
    /// Linear radiance of the even environment.
    private static let environmentRadiance: Float = 0.1
    /// Side of the rendered square, pixels.
    private static let side = 48
    /// Relative error the furnace may show: Monte-Carlo noise at the sample counts below plus 8-bit
    /// quantization of a 0.1 radiance (one sRGB code there is about 2.5%, averaged out over the patch).
    private static let tolerance = 0.03

    // MARK: - Furnace

    func testFurnaceConservesEnergyAcrossTransmission() async throws {
        for transmission: Float in [0, 0.01, 0.5, 0.99, 1] {
            let radiance = try await furnace(transmission: transmission)
            assertSeesTheEnvironment(radiance, "transmission \(transmission): the plane must send back the environment it sees")
        }
    }

    func testFurnaceConservesEnergyOnTheHardwareBackend() async throws {
        guard let device = MTLCreateSystemDefaultDevice(), device.supportsRaytracing else {
            throw XCTSkip("No hardware ray tracing")
        }
        for transmission: Float in [0, 0.5, 1] {
            let radiance = try await furnace(transmission: transmission, backend: .hardware)
            assertSeesTheEnvironment(radiance, "transmission \(transmission) on Metal RT")
        }
    }

    /// The `.bsdfOnly` diagnostic turns light sampling off, the environment's included: an escaping
    /// continuation then carries the environment's whole weight.
    func testBSDFOnlyKeepsTheWholeEnvironment() async throws {
        for environmentSampling in [true, false] {
            let radiance = try await furnace(transmission: 0, lightSampling: .bsdfOnly,
                                             environmentImportanceSampling: environmentSampling)
            assertSeesTheEnvironment(radiance, "bsdfOnly, environment importance sampling \(environmentSampling)")
        }
    }

    /// A one-vertex path never traces its continuation, so the environment sample at that vertex must
    /// take the whole weight instead of sharing it with a partner that never runs.
    func testSingleVertexPathGathersTheWholeEnvironment() async throws {
        for mis in [RendererMISMode.balance, .binaryLobeSplit] {
            let radiance = try await furnace(transmission: 0, maxBounces: 1, mis: mis)
            assertSeesTheEnvironment(radiance, "maxBounces 1, \(mis)")
        }
    }

    // MARK: - Textured emitters

    /// Light sampling reads an emitter's radiance where it samples it, emission texture included: a panel
    /// whose emission map is black lights nothing, and a white map lights as much as the hits find.
    func testEmissionTextureShapesSampledLight() async throws {
        let dark = try await floorUnderPanel(emissionMap: 0, lightSampling: .nee)
        XCTAssertLessThan(dark, 0.002, "a black emission map emits nothing, sampled or hit")

        let sampled = try await floorUnderPanel(emissionMap: 255, lightSampling: .nee)
        let hit = try await floorUnderPanel(emissionMap: 255, lightSampling: .bsdfOnly)
        XCTAssertGreaterThan(sampled, 0.05, "a white emission map lights the floor")
        XCTAssertEqual(sampled, hit, accuracy: hit * 0.05, "light sampling and hits must agree on a white map")
    }

    // MARK: - Scenes

    /// specularStrength 0 is Lambert: in the furnace a grey matte plane sends back exactly its albedo times the
    /// environment, at a grazing view too. Schlick's rise to a mirror at grazing (f90 = 1 for F0 = 0) dimmed
    /// it there by a fifth at 75° (and made matte walls in the reference Cornell box 5% dark).
    func testMatteIsLambertAtGrazingViews() async throws {
        let albedo: Float = 0.5
        for viewAngle: Float in [0, 75] {
            let radiance = try await furnacePlane(albedo: albedo, metallic: 0, specularStrength: 0, roughness: 1,
                                                  viewAngleDegrees: viewAngle)
            let expected = Double(albedo * Self.environmentRadiance)
            XCTAssertEqual(radiance, expected, accuracy: expected * Self.tolerance, "view \(viewAngle)°")
        }
    }

    /// glTF's metallic mixes a dielectric and a metal BRDF, so the light a surface sends back is linear in
    /// metallic: half metal is the mean of the two ends. Dimming the diffuse by the mixed F0's Fresnel made
    /// half metal ~15% darker than that.
    func testHalfMetalIsTheMeanOfDielectricAndMetal() async throws {
        func plane(_ metallic: Float) async throws -> Double {
            try await furnacePlane(albedo: 0.6, metallic: metallic, specularStrength: 0.5, roughness: 0.36,
                                   viewAngleDegrees: 30)
        }
        let dielectric = try await plane(0)
        let metal = try await plane(1)
        let half = try await plane(0.5)
        let mean = (dielectric + metal) / 2

        XCTAssertEqual(half, mean, accuracy: mean * Self.tolerance)
    }

    private func assertSeesTheEnvironment(_ radiance: Double, _ message: String,
                                          file: StaticString = #filePath, line: UInt = #line) {
        let expected = Double(Self.environmentRadiance)
        XCTAssertEqual(radiance, expected, accuracy: expected * Self.tolerance, message, file: file, line: line)
    }

    /// Mean linear red of the furnace plane's middle.
    private func furnace(
        transmission: Float,
        backend: RayTracingBackend = .compute,
        maxBounces: Int = 2,
        mis: RendererMISMode = .balance,
        lightSampling: RendererLightSampling = .nee,
        environmentImportanceSampling: Bool = true
    ) async throws -> Double {
        let level = Self.environmentRadiance
        let environment = Vector3(level, level, level)
        let scene = Scene(environment: SceneEnvironment(
            background: .color(environment, colorEncoding: .linear),
            ambientLight: .none,
            lighting: SceneEnvironmentLighting(color: Vector3(1, 1, 1), colorEncoding: .linear,
                                               intensity: Self.environmentRadiance)))
        let material = BasicMaterial(color: Vector3(1, 1, 1), colorEncoding: .linear)
        material.surface.roughness = 0.04
        material.surface.specularStrength = 0
        material.transmission = transmission
        material.ior = 1.5
        scene.addMesh(name: "Plane", mesh: Primitives.plane(width: 10, depth: 10), material: material)
        let camera = scene.addCamera(position: Vector3(0, 3, 0.001), lookAt: .zero, fov: 25, near: 0.01, far: 50)

        let settings = RendererPathTracerSettings(
            maxBounces: maxBounces,
            denoiseStrength: 0,
            upscalerMode: .native,
            samplingBudget: .fixedSamples(64),
            lightSampling: lightSampling,
            misMode: mis,
            environmentImportanceSampling: environmentImportanceSampling,
            pathTracerDisplayTransform: RendererToneMappingMode.none
        )
        let image = try await render(scene: scene, camera: camera, settings: settings, backend: backend)
        return meanLinearRed(image, in: 8..<40)
    }

    /// Mean linear red of an opaque plane's middle in the furnace, seen `viewAngleDegrees` from its normal.
    private func furnacePlane(albedo: Float, metallic: Float, specularStrength: Float, roughness: Float,
                              viewAngleDegrees: Float) async throws -> Double {
        let level = Self.environmentRadiance
        let scene = Scene(environment: SceneEnvironment(
            background: .color(Vector3(level, level, level), colorEncoding: .linear),
            ambientLight: .none,
            lighting: SceneEnvironmentLighting(color: Vector3(1, 1, 1), colorEncoding: .linear,
                                               intensity: level)))
        let material = BasicMaterial(color: Vector3(albedo, albedo, albedo), colorEncoding: .linear)
        material.surface.roughness = roughness
        material.surface.metallic = metallic
        material.surface.specularStrength = specularStrength
        // Large enough that a narrow grazing view meets only the plane.
        scene.addMesh(name: "Plane", mesh: Primitives.plane(width: 400, depth: 400), material: material)
        let angle = viewAngleDegrees * .pi / 180
        let distance: Float = 3
        let camera = scene.addCamera(position: Vector3(0, distance * cos(angle), distance * sin(angle) + 0.001),
                                     lookAt: .zero, fov: 10, near: 0.01, far: 500)

        let settings = RendererPathTracerSettings(
            maxBounces: 2,
            denoiseStrength: 0,
            upscalerMode: .native,
            samplingBudget: .fixedSamples(128),
            pathTracerDisplayTransform: RendererToneMappingMode.none
        )
        let image = try await render(scene: scene, camera: camera, settings: settings, backend: .compute)
        return meanLinearRed(image, in: 16..<32)
    }

    /// With a single vertex the continuation cannot find the lamp. The glossy NEE estimate must
    /// still agree with an independent two-vertex BSDF estimate, also when the partner is enabled.
    func testGlossyEmitterEnergyWithAndWithoutContinuation() async throws {
        for metallic: Float in [0.5, 1] {
            let reference = try await floorUnderPanel(emissionMap: 255, lightSampling: .bsdfOnly,
                                                       metallic: metallic, depth: 2)
            XCTAssertGreaterThan(reference, 0.02)
            for depth in [1, 2] {
                let sampled = try await floorUnderPanel(emissionMap: 255, lightSampling: .nee,
                                                        metallic: metallic, depth: depth)
                XCTAssertEqual(sampled, reference, accuracy: reference * 0.1, "metal=\(metallic), depth=\(depth)")
            }
        }
    }

    /// Mean linear red of a white floor under a 0.6 m emissive panel whose emission map is `emissionMap` grey,
    /// in an otherwise black scene.
    private func floorUnderPanel(emissionMap: UInt8, lightSampling: RendererLightSampling,
                                 metallic: Float = 0, depth: Int = 3) async throws -> Double {
        let scene = Scene(environment: SceneEnvironment(
            background: .color(.zero, colorEncoding: .linear), ambientLight: .none))
        let floor = BasicMaterial(color: Vector3(1, 1, 1), colorEncoding: .linear)
        floor.surface.metallic = metallic
        floor.surface.roughness = metallic > 0 ? 0.35 : 1
        floor.surface.specularStrength = 0
        scene.addMesh(name: "Floor", mesh: Primitives.plane(width: 10, depth: 10), material: floor)

        let map = TextureReference.generated(
            TextureAsset(width: 8, height: 8, pixelFormat: .rgba8Unorm,
                         bytes: Array(repeating: [emissionMap, emissionMap, emissionMap, 255], count: 64).flatMap { $0 }),
            colorEncoding: .linear)
        let panel = TextureMaterial(color: .zero, colorEncoding: .linear, emissionTexture: map,
                                    emissionColor: Vector3(1, 1, 1), emissionStrength: 1)
        // The panel faces the floor.
        scene.addMesh(name: "Panel", mesh: Primitives.plane(width: 0.6, depth: 0.6), material: panel,
                      position: Vector3(0.6, 0.65, 0), rotation: Vector3(.pi, 0, 0))
        let camera = scene.addCamera(position: Vector3(0, 3, 0.001), lookAt: .zero, fov: 25, near: 0.01, far: 50)

        let settings = RendererPathTracerSettings(
            maxBounces: depth,
            denoiseStrength: 0,
            upscalerMode: .native,
            samplingBudget: .fixedSamples(256),
            lightSampling: lightSampling,
            environmentImportanceSampling: false,
            pathTracerDisplayTransform: RendererToneMappingMode.none
        )
        let image = try await render(scene: scene, camera: camera, settings: settings, backend: .compute)
        return meanLinearRed(image, in: 20..<28)
    }

    private func render(scene: Scene, camera: Node, settings: RendererPathTracerSettings,
                        backend: RayTracingBackend) async throws -> RenderedImage {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Metal device unavailable") }
        let renderer = try MetalRenderer()
        renderer.renderMode = .pathTracer
        renderer.pathTracerBackend = backend
        renderer.toneMappingMode = .none
        renderer.exposure = 0
        renderer.bloom = RendererBloomSettings(isEnabled: false)
        renderer.colorGrading = RendererColorGradeSettings(isEnabled: false)
        renderer.pathTracerSettings = settings
        let size = CGSize(width: Self.side, height: Self.side)
        let image = await renderer.renderImage(scene: scene, camera: camera, size: size, supersampleFactor: 1)
        return try XCTUnwrap(image)
    }

    /// Mean of the red channel over the square `range` × `range`, each pixel decoded from sRGB first.
    private func meanLinearRed(_ image: RenderedImage, in range: Range<Int>) -> Double {
        var sum = 0.0
        for y in range {
            for x in range {
                let code = Double(image.rgba8Pixels[(y * image.width + x) * 4]) / 255
                sum += code <= 0.04045 ? code / 12.92 : pow((code + 0.055) / 1.055, 2.4)
            }
        }
        return sum / Double(range.count * range.count)
    }
}

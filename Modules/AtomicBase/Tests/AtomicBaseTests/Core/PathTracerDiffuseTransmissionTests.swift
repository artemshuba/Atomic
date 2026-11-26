import Metal
import XCTest
@testable import AtomicBase

/// Diffuse transmission in the path tracer (`SurfaceProperties.diffuseTransmission`): a thin translucent
/// sheet between a point light and the floor lets the light through, scattered, and a sheet modelled with a
/// thickness lets it through once, as one sheet does.
@MainActor
final class PathTracerDiffuseTransmissionTests: XCTestCase {
    /// The fabric's share in the tests: half, a thin linen.
    private static let share: Float = 0.5

    func testAnOpaqueSheetShadesTheFloorAndATranslucentOneLetsTheLightThrough() async throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Metal unavailable") }
        let opaque = try await floorBrightness(sheet: .box, transmission: 0)
        let translucent = try await floorBrightness(sheet: .box, transmission: Self.share)

        XCTAssertLessThan(opaque, 4, "nothing passes an opaque sheet")
        XCTAssertGreaterThan(translucent, 25, "the light passes the fabric")
    }

    func testASheetWithAThicknessPassesTheLightOnceAsOneSheetDoes() async throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Metal unavailable") }
        let box = try await floorBrightness(sheet: .box, transmission: Self.share)
        let plane = try await floorBrightness(sheet: .twoSidedPlane, transmission: Self.share)

        XCTAssertEqual(box, plane, accuracy: plane * 0.2)
    }

    /// A glowing sheet that lets light through is lit through by its lights in the path tracer: its glow, the
    /// raster's stand-in for that, would light it twice, so it is no emitter here.
    func testTheGlowOfASheetThatLetsLightThroughIsLeftOut() throws {
        let scene = Scene(environment: SceneEnvironment(background: .color(Vector3(0, 0, 0)), ambientLight: .none))
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 4), lookAt: .zero, fov: 60)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        for (index, transmission) in [Float(0), Self.share].enumerated() {
            let fabric = BasicMaterial(color: Vector3(0.8, 0.8, 0.8), colorEncoding: .linear)
            fabric.emissionColor = Vector3(1, 0.9, 0.7)
            fabric.emissionStrength = 2
            fabric.surface.diffuseTransmission = transmission
            scene.addMesh(name: "Shade\(index)", mesh: Primitives.quad(size: 0.5), material: fabric,
                          position: Vector3(Float(index), 0, 0))
        }

        let lights = MetalPathTracerPass.packEmissiveLights(from: SceneRenderSnapshot.make(scene: scene, camera: camera))

        XCTAssertEqual(lights.count, 2, "only the opaque sheet's two triangles emit")
    }

    private enum Sheet {
        /// A closed slab 1 cm thick, drawn one-sided: a lampshade's wall.
        case box
        /// One plane drawn from both sides.
        case twoSidedPlane
    }

    /// Mean green (0–255) of the floor under a point light 1 m up with a 2 m sheet 40 cm under the light.
    private func floorBrightness(sheet: Sheet, transmission: Float) async throws -> Float {
        let scene = Scene(environment: SceneEnvironment(background: .color(Vector3(0, 0, 0)),
                                                        ambientLight: .color(Vector3(0, 0, 0))))
        let white = BasicMaterial(color: Vector3(0.8, 0.8, 0.8), colorEncoding: .linear,
                                  specularStrength: 0, roughness: 1)
        scene.addMesh(name: "Floor", mesh: Primitives.plane(width: 6, depth: 6), material: white)

        let fabric = BasicMaterial(color: Vector3(0.8, 0.8, 0.8), colorEncoding: .linear,
                                   specularStrength: 0, roughness: 1,
                                   cullMode: sheet == .box ? .back : .none)
        fabric.surface.diffuseTransmission = transmission
        switch sheet {
        case .box:
            scene.addMesh(name: "Sheet", mesh: Primitives.cube(size: 1), material: fabric,
                          position: Vector3(0, 0.6, 0), scale: Vector3(2, 0.01, 2))
        case .twoSidedPlane:
            scene.addMesh(name: "Sheet", mesh: Primitives.plane(width: 2, depth: 2), material: fabric,
                          position: Vector3(0, 0.6, 0))
        }
        scene.addLight(name: "Lamp", type: .point, intensity: 3, range: 5, sourceRadius: 0.03,
                       castsShadows: true, position: Vector3(0, 1, 0))
        let camera = scene.addCamera(position: Vector3(0, 0.4, 0.01), lookAt: Vector3(0, 0, 0), fov: 30)

        let renderer = try MetalRenderer()
        renderer.renderMode = .pathTracer
        renderer.pathTracerBackend = .compute
        renderer.pathTracerSettings = RendererPathTracerSettings(
            maxBounces: 3, denoiseStrength: 0, upscalerMode: .native,
            samplingBudget: .fixedSamples(128), lightSampling: .nee)
        let rendered = await renderer.renderImage(scene: scene, camera: camera,
                                                  size: CGSize(width: 32, height: 32), supersampleFactor: 1)
        let image = try XCTUnwrap(rendered)
        var total: Float = 0
        var count: Float = 0
        for y in 8..<24 {
            for x in 8..<24 {
                total += Float(image.rgba8Pixels[(y * image.width + x) * 4 + 1])
                count += 1
            }
        }
        return total / count
    }
}

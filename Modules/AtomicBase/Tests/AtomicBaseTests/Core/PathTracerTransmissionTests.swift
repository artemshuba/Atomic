import CoreGraphics
import Foundation
import Metal
import XCTest
@testable import AtomicBase

/// Transmissive surfaces in the GPU path tracer.
@MainActor
final class PathTracerTransmissionTests: XCTestCase {
    /// A clear glass sphere in a dark room stays dark. The scene has no lights and a black background,
    /// only a uniform ambient fill: an opaque white diffuse sphere would render at `albedo × ambient`,
    /// a `transmission = 1` sphere has no diffuse lobe and so nothing for the fill to light — every
    /// path through it ends on the black environment. The integrator used to add the ambient fill at
    /// every glass interface without scaling it by `(1 − transmission)`, and a clear sphere rendered
    /// as a bright milky ball (measured 0.85 of full white here; the benchmark's glass spheres read as
    /// frosted-opaque in every path-traced view).
    func testClearGlassInADarkRoomStaysDark() async throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Metal device unavailable") }
        let scene = Scene(environment: .init(background: .color(Vector3(0, 0, 0)),
                                             ambientLight: .color(Vector3(0.5, 0.5, 0.5))))
        let camera = scene.addCamera(position: Vector3(0, 0, 3), lookAt: Vector3(0, 0, 0), fov: 40)
        let glass = BasicMaterial(color: Vector3(1, 1, 1), roughness: 0.02, transmission: 1)
        glass.surface.ior = 1.5
        scene.addMesh(name: "Glass", mesh: Primitives.sphere(radius: 0.8, latitudeSegments: 32, longitudeSegments: 64),
                      material: glass, position: Vector3(0, 0, 0))
        // Control: an opaque white sphere beside it must be lit by the fill, so the assertion below
        // measures the transmission term and not a broken ambient.
        scene.addMesh(name: "Opaque", mesh: Primitives.sphere(radius: 0.3, latitudeSegments: 24, longitudeSegments: 48),
                      material: BasicMaterial(color: Vector3(1, 1, 1), roughness: 1), position: Vector3(1.25, 0, 0))

        let size = CGSize(width: 160, height: 120)
        let configuration = RenderConfiguration(
            renderMode: .pathTracer, pathTracerBackend: .hardware, pathTracerMaximumDimension: 160,
            pathTracerSettings: RendererPathTracerSettings(
                maxBounces: 8, denoiseStrength: 0, upscalerMode: .native,
                samplingBudget: .convergeTo(samples: 64), pathTracerDisplayTransform: RendererToneMappingMode.none))
        let renderer = try MetalRenderer(configuration: configuration)
        defer { renderer.teardown() }
        var image: RenderedImage?
        for _ in 0..<80 {
            await Task.yield()
            image = renderer.renderPathTracerPreviewImageForTesting(scene: scene, camera: camera, size: size)
        }
        let pixels = try XCTUnwrap(image).rgba8Pixels
        let width = image!.width

        func meanLuminance(x0: Int, x1: Int, y0: Int, y1: Int) -> Float {
            var sum: Float = 0; var count: Float = 0
            for y in y0..<y1 { for x in x0..<x1 {
                let i = (y * width + x) * 4
                sum += (Float(pixels[i]) * 0.2126 + Float(pixels[i + 1]) * 0.7152 + Float(pixels[i + 2]) * 0.0722) / 255
                count += 1
            } }
            return sum / count
        }
        // Glass sphere centre (projects to the image centre) and the opaque control sphere to its right.
        let glassCentre = meanLuminance(x0: 70, x1: 90, y0: 50, y1: 70)
        let controlCentre = meanLuminance(x0: 134, x1: 146, y0: 54, y1: 66)

        XCTAssertGreaterThan(controlCentre, 0.3, "the opaque control sphere must be lit by the ambient fill (\(controlCentre))")
        XCTAssertLessThan(glassCentre, 0.08, "clear glass over a black world must stay dark (\(glassCentre))")
    }
}

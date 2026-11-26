import CoreGraphics
import Foundation
import Metal
import XCTest
@testable import AtomicBase

/// Reflections in a polished surface in the GPU path tracer.
@MainActor
final class PathTracerPolishReflectionTests: XCTestCase {
    /// How bright the panel is, so its reflection saturates at any coat's Fresnel.
    private static let panelStrength: Float = 40

    /// A clear coat at the roughness floor mirrors a bright panel and ends where the panel's reflection ends; a
    /// rough surface smears it on toward the camera. The floor (0.04) is there for highlights; as a reflection
    /// lobe it smeared a polished floor's mirror image by centimetres a metre, so a lacquered floor or polished tile
    /// showed a glow instead of what stood on it.
    func testAPolishedCoatMirrorsAndARoughSurfaceDoesNot() async throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Metal device unavailable") }
        let coat = BasicMaterial(color: Vector3(0.02, 0.02, 0.02), specularStrength: 0, roughness: 1)
        coat.clearcoat = 1
        coat.clearcoatRoughness = SurfaceProperties.minimumRoughness
        let rough = BasicMaterial(color: Vector3(0.02, 0.02, 0.02), specularStrength: 1, roughness: 0.2)

        let mirrored = try await glowNearTheCamera(floor: coat)
        let smeared = try await glowNearTheCamera(floor: rough)

        XCTAssertLessThan(mirrored, 0.35, "a polished coat's reflection ends with the panel (\(mirrored))")
        XCTAssertGreaterThan(smeared, 0.6, "roughness 0.2 still smears its reflection (\(smeared))")
    }

    /// The mean luminance of the floor nearest the camera, below the panel's mirror image: dark for a mirror,
    /// lit by the reflection's tail for a rough surface.
    private func glowNearTheCamera(floor: BasicMaterial) async throws -> Float {
        let scene = Scene(environment: .init(background: .color(Vector3(0, 0, 0)), ambientLight: .none))
        let camera = scene.addCamera(position: Vector3(0, 0.6, 2.5), lookAt: Vector3(0, 0.1, -1.5), fov: 50)
        scene.addMesh(name: "Floor", mesh: Primitives.plane(width: 12, depth: 12), material: floor)
        let panel = BasicMaterial(color: Vector3(1, 1, 1), specularStrength: 0, roughness: 1)
        panel.emissionColor = Vector3(1, 1, 1)
        panel.emissionStrength = Self.panelStrength
        scene.addMesh(name: "Panel", mesh: Primitives.cube(size: 1), material: panel, position: Vector3(0, 1.2, -2.5),
                      scale: Vector3(2, 1.6, 0.05))

        let size = CGSize(width: 200, height: 125)
        let configuration = RenderConfiguration(
            renderMode: .pathTracer, pathTracerBackend: .hardware, pathTracerMaximumDimension: 200,
            pathTracerSettings: RendererPathTracerSettings(
                maxBounces: 4, denoiseStrength: 0, upscalerMode: .native,
                samplingBudget: .convergeTo(samples: 64), pathTracerDisplayTransform: RendererToneMappingMode.none))
        let renderer = try MetalRenderer(configuration: configuration)
        defer { renderer.teardown() }
        var image: RenderedImage?
        for _ in 0..<80 {
            await Task.yield()
            image = renderer.renderPathTracerPreviewImageForTesting(scene: scene, camera: camera, size: size)
        }
        let rendered = try XCTUnwrap(image)
        let pixels = rendered.rgba8Pixels
        let width = rendered.width
        // The mirror image of the panel's top edge lies about ten rows above the bottom of the frame.
        var sum: Float = 0
        var count: Float = 0
        for y in (rendered.height - 6)..<rendered.height {
            for x in (width / 2 - 10)..<(width / 2 + 10) {
                let i = (y * width + x) * 4
                sum += (Float(pixels[i]) * 0.2126 + Float(pixels[i + 1]) * 0.7152 + Float(pixels[i + 2]) * 0.0722) / 255
                count += 1
            }
        }
        return sum / count
    }
}

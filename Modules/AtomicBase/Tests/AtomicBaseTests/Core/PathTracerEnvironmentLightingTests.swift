import CoreGraphics
import Foundation
import Metal
import XCTest
@testable import AtomicBase

/// The scene's environment lighting term in the GPU path tracer.
@MainActor
final class PathTracerEnvironmentLightingTests: XCTestCase {
    /// `SceneEnvironment.lighting` is the constant stand-in for image-based lighting: the raster forward
    /// pass adds it to every surface's diffuse irradiance. The path tracer ignored it and lit its
    /// bounces with the *background* colour instead, so a scene with a dark backdrop and an authored
    /// 0.1 indirect fill rendered noticeably darker in the path tracer than in the viewport — the
    /// benchmark's grey plinths at roughly a third of their raster brightness. Now escaped light-transport
    /// rays gather the authored term: an unoccluded floor comes out at `albedo × lighting` in both paths,
    /// while the camera ray that misses still shows the backdrop.
    func testEnvironmentLightingMatchesTheRasterFill() async throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Metal device unavailable") }
        let background = Vector3(0.02, 0.03, 0.05)
        var environment = SceneEnvironment(background: .color(background), ambientLight: .none)
        environment.lighting = SceneEnvironmentLighting(color: Vector3(1, 0.9, 0.8), colorEncoding: .linear, intensity: 0.4)
        let scene = Scene(environment: environment)
        let camera = scene.addCamera(position: Vector3(0, 5, 0.01), lookAt: Vector3(0, 0, 0), fov: 60)
        let floor = BasicMaterial(color: Vector3(0.5, 0.5, 0.5), roughness: 1)
        floor.colorEncoding = .linear
        // A floor smaller than the view so the corners of the image see the backdrop.
        scene.addMesh(name: "Floor", mesh: Primitives.plane(width: 3, depth: 3), material: floor)
        let size = CGSize(width: 160, height: 160)
        camera.getComponent(CameraComponent.self)?.aspect = 1

        func linear(_ v: UInt8) -> Float {
            let c = Float(v) / 255
            return c <= 0.04045 ? c / 12.92 : pow((c + 0.055) / 1.055, 2.4)
        }
        func patch(_ pixels: [UInt8], width: Int, x0: Int, x1: Int, y0: Int, y1: Int) -> SIMD3<Float> {
            var sum = SIMD3<Float>(0, 0, 0); var count: Float = 0
            for y in y0..<y1 { for x in x0..<x1 {
                let i = (y * width + x) * 4
                sum += SIMD3<Float>(linear(pixels[i]), linear(pixels[i + 1]), linear(pixels[i + 2])); count += 1
            } }
            return sum / count
        }

        let raster = try MetalRenderer()
        raster.antiAliasing = RendererAntiAliasingSettings(mode: .msaa(4))
        let rasterResult = await raster.renderAccumulatedImage(scene: scene, camera: camera, size: size, frames: 4)
        let rasterImage = try XCTUnwrap(rasterResult)
        raster.teardown()

        let configuration = RenderConfiguration(
            renderMode: .pathTracer, pathTracerBackend: .hardware, pathTracerMaximumDimension: 160,
            pathTracerSettings: RendererPathTracerSettings(
                maxBounces: 4, denoiseStrength: 0, upscalerMode: .native,
                samplingBudget: .convergeTo(samples: 128), pathTracerDisplayTransform: RendererToneMappingMode.none))
        let pt = try MetalRenderer(configuration: configuration)
        defer { pt.teardown() }
        var ptImage: RenderedImage?
        for _ in 0..<160 {
            await Task.yield()
            ptImage = pt.renderPathTracerPreviewImageForTesting(scene: scene, camera: camera, size: size)
        }
        let ptPixels = try XCTUnwrap(ptImage).rgba8Pixels

        let rasterFloor = patch(rasterImage.rgba8Pixels, width: rasterImage.width, x0: 70, x1: 90, y0: 70, y1: 90)
        let ptFloor = patch(ptPixels, width: 160, x0: 70, x1: 90, y0: 70, y1: 90)
        let ptSky = patch(ptPixels, width: 160, x0: 2, x1: 10, y0: 2, y1: 10)

        // albedo 0.5 × (1, 0.9, 0.8) × 0.4 = (0.20, 0.18, 0.16); the raster is the reference.
        XCTAssertEqual(rasterFloor.x, 0.20, accuracy: 0.02, "raster fill (\(rasterFloor))")
        for channel in 0..<3 {
            XCTAssertEqual(ptFloor[channel], rasterFloor[channel], accuracy: 0.015,
                           "path-traced environment fill must match the raster fill (\(ptFloor) vs \(rasterFloor))")
        }
        // The camera ray still shows the backdrop (an sRGB-encoded colour, decoded like the raster does),
        // not the lighting term.
        let expectedSky = ColorEncoding.sRGB.decodeToLinear(background)
        XCTAssertEqual(ptSky.z, expectedSky.z, accuracy: 0.003, "camera misses show the background (\(ptSky))")
        XCTAssertLessThan(ptSky.x, 0.05, "the environment light must not paint the backdrop (\(ptSky))")
    }
}

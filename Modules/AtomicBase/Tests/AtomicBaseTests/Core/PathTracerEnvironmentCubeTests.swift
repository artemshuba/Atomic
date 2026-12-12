import CoreGraphics
import Metal
import XCTest
@testable import AtomicBase

/// The host's environment cube behind a procedural-sky background: the path tracer shows it as the raster sky
/// does, and lights the scene with it.
@MainActor
final class PathTracerEnvironmentCubeTests: XCTestCase {
    /// Side of the rendered square, pixels.
    private static let side = 64
    /// Edge of each cube face, texels.
    private static let faceSize = 16
    /// Cube face index of −Z, the one painted green.
    private static let greenFace = 5

    func testPathTracerShowsTheEnvironmentCube() async throws {
        for mode in [RendererMode.realtime, .pathTracer] {
            let towardGreen = try await centrePixel(mode: mode, cameraZ: 4)
            let towardRed = try await centrePixel(mode: mode, cameraZ: -4)
            XCTAssertGreaterThan(towardGreen.green, 200, "\(mode): looking down −Z shows the green face")
            XCTAssertLessThan(towardGreen.red, 40, "\(mode): looking down −Z shows the green face")
            XCTAssertGreaterThan(towardRed.red, 200, "\(mode): looking down +Z shows a red face")
            XCTAssertLessThan(towardRed.green, 40, "\(mode): looking down +Z shows a red face")
        }
    }

    func testPathTracerGathersTheEnvironmentCube() async throws {
        let floor = try await floorColour()
        XCTAssertGreaterThan(floor.red, floor.green + 40, "a white floor under a mostly red sky turns red")
    }

    // MARK: - Scene

    private struct Pixel {
        var red: Int
        var green: Int
    }

    /// A cube that is red on every face but −Z, which is green.
    private func makeCube(device: MTLDevice) throws -> MTLTexture {
        let descriptor = MTLTextureDescriptor.textureCubeDescriptor(
            pixelFormat: .rgba32Float, size: Self.faceSize, mipmapped: false)
        descriptor.usage = .shaderRead
        descriptor.storageMode = .shared
        let texture = try XCTUnwrap(device.makeTexture(descriptor: descriptor))
        let texels = Self.faceSize * Self.faceSize
        for face in 0..<6 {
            let colour = face == Self.greenFace ? SIMD4<Float>(0, 1, 0, 1) : SIMD4<Float>(1, 0, 0, 1)
            Array(repeating: colour, count: texels).withUnsafeBytes { bytes in
                texture.replace(region: MTLRegionMake2D(0, 0, Self.faceSize, Self.faceSize), mipmapLevel: 0,
                                slice: face, withBytes: bytes.baseAddress!,
                                bytesPerRow: Self.faceSize * MemoryLayout<SIMD4<Float>>.stride,
                                bytesPerImage: texels * MemoryLayout<SIMD4<Float>>.stride)
            }
        }
        return texture
    }

    private func makeRenderer(mode: RendererMode) throws -> MetalRenderer {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Metal device unavailable") }
        let renderer = try MetalRenderer()
        renderer.renderMode = mode
        renderer.pathTracerBackend = .compute
        renderer.toneMappingMode = .none
        renderer.exposure = 0
        renderer.bloom = RendererBloomSettings(isEnabled: false)
        renderer.colorGrading = RendererColorGradeSettings(isEnabled: false)
        renderer.pathTracerSettings = RendererPathTracerSettings(
            maxBounces: 2, denoiseStrength: 0, upscalerMode: .native, samplingBudget: .fixedSamples(64),
            pathTracerDisplayTransform: RendererToneMappingMode.none)
        try renderer.setEnvironmentCubemap(makeCube(device: renderer.device), sourceURL: nil)
        return renderer
    }

    /// The colour at the picture's centre, looking at the origin from (0, 0, `cameraZ`) past nothing.
    private func centrePixel(mode: RendererMode, cameraZ: Float) async throws -> Pixel {
        let renderer = try makeRenderer(mode: mode)
        let scene = Scene(environment: SceneEnvironment(background: .proceduralSky(ProceduralSky())))
        let camera = scene.addCamera(position: Vector3(0, 0, cameraZ), lookAt: .zero, fov: 30)
        return try await centre(of: renderer, scene: scene, camera: camera)
    }

    /// The colour of a white floor seen from above under the cube.
    private func floorColour() async throws -> Pixel {
        let renderer = try makeRenderer(mode: .pathTracer)
        let scene = Scene(environment: SceneEnvironment(background: .proceduralSky(ProceduralSky()),
                                                        ambientLight: .none))
        let floor = BasicMaterial(color: Vector3(1, 1, 1), colorEncoding: .linear)
        floor.surface.specularStrength = 0
        floor.surface.roughness = 1
        scene.addMesh(name: "Floor", mesh: Primitives.plane(width: 10, depth: 10), material: floor)
        let camera = scene.addCamera(position: Vector3(0, 3, 0.001), lookAt: .zero, fov: 20, near: 0.01, far: 50)
        return try await centre(of: renderer, scene: scene, camera: camera)
    }

    private func centre(of renderer: MetalRenderer, scene: Scene, camera: Node) async throws -> Pixel {
        let size = CGSize(width: Self.side, height: Self.side)
        let rendered = await renderer.renderImage(scene: scene, camera: camera, size: size, supersampleFactor: 1)
        let image = try XCTUnwrap(rendered)
        let index = (Self.side / 2 * image.width + Self.side / 2) * 4
        return Pixel(red: Int(image.rgba8Pixels[index]), green: Int(image.rgba8Pixels[index + 1]))
    }
}

import Metal
import MetalKit
import XCTest
@testable import AtomicBase

/// Covers host-supplied cubemap environments: API validation, IBL building from
/// cube faces, per-direction background sampling, and HDR pixel-format acceptance.
@MainActor
final class EnvironmentCubemapTests: XCTestCase {
    private enum Channel { case red, green, blue }

    func testSetEnvironmentCubemapRejectsNonCubeTexture() throws {
        let renderer = try MetalRenderer()
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .rgba16Float, width: 4, height: 2, mipmapped: false)
        descriptor.usage = [.shaderRead]
        let equirect = try XCTUnwrap(renderer.device.makeTexture(descriptor: descriptor))

        XCTAssertThrowsError(try renderer.setEnvironmentCubemap(equirect, sourceURL: nil)) { error in
            guard case MetalRendererError.environmentTextureNotCube(let type) = error else {
                return XCTFail("expected environmentTextureNotCube, got \(error)")
            }
            XCTAssertEqual(type, .type2D)
        }
        XCTAssertNil(renderer.environmentTexture, "a rejected non-cube texture must not be applied")
    }

    func testCubemapEnvironmentBuildsIBLFromFaces() async throws {
        let renderer = try MetalRenderer()
        let cube = try makeCubeTexture(
            device: renderer.device,
            faceSize: 16,
            pixelFormat: .rgba16Float,
            faceColors: Array(repeating: SIMD4<Float>(0.5, 0.5, 0.5, 1), count: 6))
        try renderer.setEnvironmentCubemap(cube, sourceURL: nil)

        _ = await renderer.renderImage(
            scene: skyScene(),
            camera: skyCamera(at: Vector3(0, 0, 4)).camera,
            size: CGSize(width: 32, height: 32),
            supersampleFactor: 1)

        // `.ready` means the cube resampled into the environment cube and the irradiance + prefiltered
        // specular + BRDF LUT all built — the full IBL chain consumed the cube source.
        XCTAssertEqual(renderer.environmentIBLPreparationState, .ready)
    }

    func testCubemapBackgroundIsSampledPerViewDirection() async throws {
        let renderer = try MetalRenderer()
        // -Z face red, +Z face green, side faces dark. Red/green can only come from the cube — the
        // default procedural sky is a blue/white gradient — so a red/green background proves the cube
        // is the backdrop, and two opposite cameras hitting different faces proves per-direction sampling.
        var faces = Array(repeating: SIMD4<Float>(0.02, 0.02, 0.02, 1), count: 6)
        faces[4] = SIMD4<Float>(0, 1, 0, 1) // +Z
        faces[5] = SIMD4<Float>(1, 0, 0, 1) // -Z
        let cube = try makeCubeTexture(
            device: renderer.device, faceSize: 16, pixelFormat: .rgba16Float, faceColors: faces)
        try renderer.setEnvironmentCubemap(cube, sourceURL: nil)

        let forward = try await renderBackgroundCenter(renderer, cameraPosition: Vector3(0, 0, 4))
        let backward = try await renderBackgroundCenter(renderer, cameraPosition: Vector3(0, 0, -4))

        XCTAssertTrue(forward == .red || forward == .green,
                      "looking down -Z should sample a coloured cube face, got \(forward)")
        XCTAssertTrue(backward == .red || backward == .green,
                      "looking down +Z should sample a coloured cube face, got \(backward)")
        XCTAssertNotEqual(forward, backward,
                          "opposite view directions must sample different cube faces")
    }

    func testRgba32FloatCubemapIsAccepted() async throws {
        let renderer = try MetalRenderer()
        let cube = try makeCubeTexture(
            device: renderer.device,
            faceSize: 8,
            pixelFormat: .rgba32Float,
            faceColors: Array(repeating: SIMD4<Float>(0.3, 0.6, 0.9, 1), count: 6))
        try renderer.setEnvironmentCubemap(cube, sourceURL: nil)

        _ = await renderer.renderImage(
            scene: skyScene(),
            camera: skyCamera(at: Vector3(0, 0, 4)).camera,
            size: CGSize(width: 32, height: 32),
            supersampleFactor: 1)

        XCTAssertEqual(renderer.environmentIBLPreparationState, .ready,
                       "an rgba32Float cube must be a valid HDR environment source")
    }

    func testProceduralSkyCubeEnvironmentWithUntexturedMaterialRendersWithoutSlotLeak() async throws {
        // Regression (a host app, AtomicBase 0.6.0): the sky pass binds the environment cube at fragment
        // slot 1; a BasicMaterial draw left its material texture slots untouched, so `f_main` saw the
        // cube in `texture2d specularTexture [[texture(1)]]` and crashed under Metal API validation.
        // The binder now lays a 2D placeholder over the standard material slots before each draw.
        // Run with `MTL_DEBUG_LAYER=1` to exercise the validation path that originally crashed.
        let renderer = try MetalRenderer()
        let cube = try makeCubeTexture(
            device: renderer.device, faceSize: 16, pixelFormat: .rgba16Float,
            faceColors: Array(repeating: SIMD4<Float>(0.5, 0.5, 0.5, 1), count: 6))
        try renderer.setEnvironmentCubemap(cube, sourceURL: nil)

        let scene = skyScene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 4), lookAt: Vector3(0, 0, 0), fov: 60)
        scene.addMesh(name: "Untextured", mesh: Primitives.cube(), material: BasicMaterial())

        let image = await renderer.renderImage(
            scene: scene,
            camera: cameraNode,
            size: CGSize(width: 48, height: 48),
            supersampleFactor: 1)
        XCTAssertNotNil(
            image,
            "procedural-sky cube environment + an untextured BasicMaterial must render without leaking "
            + "the environment cube into an f_main texture2d material slot")
    }

    // MARK: - Helpers

    private func skyScene() -> Scene {
        Scene(environment: SceneEnvironment(background: .proceduralSky(ProceduralSky())))
    }

    private func skyCamera(at position: Vector3) -> (scene: Scene, camera: Node) {
        let scene = skyScene()
        let camera = scene.addCamera(position: position, lookAt: Vector3(0, 0, 0), fov: 60)
        return (scene, camera)
    }

    /// Renders the cube background and returns the dominant channel of the centre pixel.
    private func renderBackgroundCenter(_ renderer: MetalRenderer, cameraPosition: Vector3) async throws -> Channel {
        let setup = skyCamera(at: cameraPosition)
        let size = 48
        let __pt4 = await renderer.renderImage(
            scene: setup.scene,
            camera: setup.camera,
            size: CGSize(width: size, height: size),
            supersampleFactor: 1)
        let image = try XCTUnwrap(__pt4)
        let idx = ((size / 2) * image.width + size / 2) * 4
        let r = Int(image.rgba8Pixels[idx])
        let g = Int(image.rgba8Pixels[idx + 1])
        let b = Int(image.rgba8Pixels[idx + 2])
        if r >= g, r >= b { return .red }
        if g >= r, g >= b { return .green }
        return .blue
    }

    private func makeCubeTexture(
        device: MTLDevice,
        faceSize: Int,
        pixelFormat: MTLPixelFormat,
        faceColors: [SIMD4<Float>]
    ) throws -> MTLTexture {
        precondition(faceColors.count == 6, "a cubemap needs exactly 6 faces")
        let descriptor = MTLTextureDescriptor.textureCubeDescriptor(
            pixelFormat: pixelFormat, size: faceSize, mipmapped: false)
        descriptor.usage = [.shaderRead]
        descriptor.storageMode = .shared
        let texture = try XCTUnwrap(device.makeTexture(descriptor: descriptor))

        let texelCount = faceSize * faceSize
        for face in 0..<6 {
            let color = faceColors[face]
            switch pixelFormat {
            case .rgba16Float:
                var pixels = [Float16](repeating: 0, count: texelCount * 4)
                for texel in 0..<texelCount {
                    pixels[texel * 4 + 0] = Float16(color.x)
                    pixels[texel * 4 + 1] = Float16(color.y)
                    pixels[texel * 4 + 2] = Float16(color.z)
                    pixels[texel * 4 + 3] = Float16(color.w)
                }
                replaceFace(texture, face: face, faceSize: faceSize, pixels: pixels)
            case .rgba32Float:
                var pixels = [Float](repeating: 0, count: texelCount * 4)
                for texel in 0..<texelCount {
                    pixels[texel * 4 + 0] = color.x
                    pixels[texel * 4 + 1] = color.y
                    pixels[texel * 4 + 2] = color.z
                    pixels[texel * 4 + 3] = color.w
                }
                replaceFace(texture, face: face, faceSize: faceSize, pixels: pixels)
            default:
                XCTFail("unsupported test cube format \(pixelFormat)")
            }
        }
        return texture
    }

    private func replaceFace<T>(_ texture: MTLTexture, face: Int, faceSize: Int, pixels: [T]) {
        let bytesPerRow = faceSize * 4 * MemoryLayout<T>.stride
        pixels.withUnsafeBytes { raw in
            texture.replace(
                region: MTLRegionMake2D(0, 0, faceSize, faceSize),
                mipmapLevel: 0,
                slice: face,
                withBytes: raw.baseAddress!,
                bytesPerRow: bytesPerRow,
                bytesPerImage: bytesPerRow * faceSize)
        }
    }
}

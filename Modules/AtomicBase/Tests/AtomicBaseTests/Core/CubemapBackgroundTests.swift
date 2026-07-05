import CoreGraphics
import ImageIO
import Metal
import XCTest
@testable import AtomicBase

/// Scene-authored cubemap background (`SceneBackground.cubemap`): the renderer loads the referenced cube
/// and uses it as the environment cubemap (skybox + IBL), and clears it when the scene switches away.
@MainActor
final class CubemapBackgroundTests: XCTestCase {
    private lazy var dir: URL = {
        let d = URL(fileURLWithPath: NSTemporaryDirectory()).appendingPathComponent("atomic-bgcube-\(UUID().uuidString)")
        try? FileManager.default.createDirectory(at: d, withIntermediateDirectories: true)
        return d
    }()
    // `async` so the override inherits the class's `@MainActor` isolation and can touch `dir`.
    override func tearDown() async throws { try? FileManager.default.removeItem(at: dir); try await super.tearDown() }

    private func cubeStrip(_ rgb: (CGFloat, CGFloat, CGFloat)) throws -> URL {
        let url = dir.appendingPathComponent("bg_\(UUID().uuidString).png")
        try writeSolidPNG(width: 32, height: 32 * 6, rgb: rgb, to: url) // 1:6 vertical strip → 6 faces
        return url
    }

    func testCubemapBackgroundLoadsAsEnvironment() async throws {
        let renderer = try MetalRenderer()
        let scene = Scene(environment: SceneEnvironment(background: .cubemap(url: try cubeStrip((0, 0.8, 0.9)))))
        let camera = scene.addCamera(position: Vector3(0, 0, 3), lookAt: .zero, fov: 60)
        _ = await renderer.renderImage(scene: scene, camera: camera, size: CGSize(width: 8, height: 8), supersampleFactor: 1)
        XCTAssertEqual(renderer.environmentTexture?.textureType, .typeCube)
    }

    func testSwitchingAwayFromCubemapClearsEnvironment() async throws {
        let renderer = try MetalRenderer()
        let scene = Scene(environment: SceneEnvironment(background: .cubemap(url: try cubeStrip((0, 0.8, 0.9)))))
        let camera = scene.addCamera(position: Vector3(0, 0, 3), lookAt: .zero, fov: 60)
        _ = await renderer.renderImage(scene: scene, camera: camera, size: CGSize(width: 8, height: 8), supersampleFactor: 1)
        XCTAssertNotNil(renderer.environmentTexture)

        scene.environment.background = .color(Vector3(0, 0, 0))
        _ = await renderer.renderImage(scene: scene, camera: camera, size: CGSize(width: 8, height: 8), supersampleFactor: 1)
        XCTAssertNil(renderer.environmentTexture, "switching away from a renderer-loaded cubemap clears it")
    }

    func testCubemapBackgroundRendersAsSky() async throws {
        let renderer = try MetalRenderer()
        // Solid-cyan cube: every view direction samples cyan → the background fills with cyan.
        let scene = Scene(environment: SceneEnvironment(background: .cubemap(url: try cubeStrip((0.0, 0.85, 0.95)))))
        let camera = scene.addCamera(position: Vector3(0, 0, 3), lookAt: .zero, fov: 60)
        let __pt1 = await renderer.renderImage(scene: scene, camera: camera, size: CGSize(width: 48, height: 48), supersampleFactor: 1)
        let image = try XCTUnwrap(__pt1)
        // A corner pixel is uncovered background → the cube's cyan.
        let idx = ((2 * image.width) + 2) * 4
        let r = Int(image.rgba8Pixels[idx]), g = Int(image.rgba8Pixels[idx + 1]), b = Int(image.rgba8Pixels[idx + 2])
        XCTAssertGreaterThan(g, 80, "cube background renders (green channel)")
        XCTAssertGreaterThan(b, 80, "cube background renders (blue channel)")
        XCTAssertGreaterThan(g, r + 20, "cyan, not red/grey")
    }

    private func writeSolidPNG(width: Int, height: Int, rgb: (CGFloat, CGFloat, CGFloat), to url: URL) throws {
        let ctx = try XCTUnwrap(CGContext(data: nil, width: width, height: height, bitsPerComponent: 8,
                                          bytesPerRow: width * 4, space: CGColorSpaceCreateDeviceRGB(),
                                          bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue))
        ctx.setFillColor(red: rgb.0, green: rgb.1, blue: rgb.2, alpha: 1)
        ctx.fill(CGRect(x: 0, y: 0, width: width, height: height))
        let image = try XCTUnwrap(ctx.makeImage())
        let dest = try XCTUnwrap(CGImageDestinationCreateWithURL(url as CFURL, "public.png" as CFString, 1, nil))
        CGImageDestinationAddImage(dest, image, nil)
        XCTAssertTrue(CGImageDestinationFinalize(dest))
    }
}

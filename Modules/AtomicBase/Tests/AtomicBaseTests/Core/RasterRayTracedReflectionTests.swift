import CoreGraphics
import ImageIO
import Metal
import MetalKit
import UniformTypeIdentifiers
import XCTest
@testable import AtomicBase

/// SSR ray-traced miss fallback.
///
/// The discriminating fixture is the case screen-space marching cannot represent by construction:
/// a mirror wall reflecting an emissive cube **behind the camera**. The march projects its ray
/// behind the camera (`clip.w <= 0`) and misses; the hardware fallback traces the shared
/// acceleration structure and finds the cube. Everything here skips on devices without hardware
/// ray tracing (`MTLDevice.supportsRaytracing`) — the fallback is documented as inert there.
@MainActor
final class RasterRayTracedReflectionTests: XCTestCase {
    private final class DrawDriver: NSObject, MTKViewDelegate {
        var onDraw: (() -> Void)?
        func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {}
        func draw(in view: MTKView) { onDraw?() }
    }

    private var window: NSWindow?

    override func tearDown() async throws {
        window?.contentView = nil
        window = nil
        try await super.tearDown()
    }

    private func requireRaytracingDevice() throws -> MTLDevice {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal device unavailable") }
        guard device.supportsRaytracing else { throw XCTSkip("Device lacks hardware ray tracing") }
        return device
    }

    // MARK: - Fixture

    /// A mirror metal wall (black without reflections: metals have no diffuse and the scene has no
    /// light/IBL) facing the camera head-on, and a red emissive cube behind the camera. Any red on
    /// the wall is reflected off-screen content — unreachable for the march, hit by the fallback.
    private func makeOffscreenReflectorScene() -> (Scene, Node) {
        let scene = Scene(environment: SceneEnvironment(
            background: .color(Vector3(0, 0, 0), colorEncoding: .linear)))
        let cameraNode = scene.addCamera(position: Vector3(0, 2, 9), lookAt: Vector3(0, 2, -5), fov: 60)
        let wall = scene.addMesh(
            name: "MirrorWall",
            mesh: Primitives.cube(size: 1),
            material: BasicMaterial(color: Vector3(0.5, 0.5, 0.5), roughness: 0, metallic: 1))
        wall.position = Vector3(0, 2, -5)
        wall.scale = Vector3(16, 16, 0.2)
        let red = scene.addMesh(
            name: "RedBehindCamera",
            mesh: Primitives.cube(size: 3),
            material: BasicMaterial(color: Vector3(1, 0, 0), isEmissive: true, lightingEnabled: false))
        red.position = Vector3(0, 2, 20)
        return (scene, cameraNode)
    }

    private func ssrSettings(rayTracedFallback: Bool) -> RendererScreenSpaceReflectionSettings {
        RendererScreenSpaceReflectionSettings(
            isEnabled: true,
            intensity: 1,
            maxRayDistance: 60,
            thickness: 2,
            maxRoughness: 0.9,
            edgeFade: 0.05,
            stepCount: 128,
            isRayTracedFallbackEnabled: rayTracedFallback)
    }

    private func renderOffscreenReflector(rayTracedFallback: Bool, size: Int = 96) async throws -> RenderedImage {
        let renderer = try MetalRenderer()
        renderer.screenSpaceReflection = ssrSettings(rayTracedFallback: rayTracedFallback)
        let (scene, camera) = makeOffscreenReflectorScene()
        let image = await renderer.renderImage(
            scene: scene, camera: camera,
            size: CGSize(width: size, height: size), supersampleFactor: 1)
        return try XCTUnwrap(image)
    }

    /// Red-dominant pixels in the central half of the frame — the reflected cube's footprint on
    /// the mirror wall (the wall fills the view; the cube itself is behind the camera).
    private func centralRedCoverage(_ image: RenderedImage) -> Int {
        var count = 0
        for y in (image.height / 4)..<(3 * image.height / 4) {
            for x in (image.width / 4)..<(3 * image.width / 4) {
                let index = (y * image.width + x) * 4
                let r = Int(image.rgba8Pixels[index])
                let g = Int(image.rgba8Pixels[index + 1])
                let b = Int(image.rgba8Pixels[index + 2])
                if r > 20, r > g + 8, r > b + 8 { count += 1 }
            }
        }
        return count
    }

    // MARK: - Settings

    /// The fallback is an explicit opt-in and round-trips through sanitize.
    func testFallbackOffByDefaultAndSanitizes() {
        XCTAssertFalse(RendererScreenSpaceReflectionSettings().isRayTracedFallbackEnabled)
        XCTAssertTrue(
            RendererScreenSpaceReflectionSettings(isRayTracedFallbackEnabled: true)
                .sanitized().isRayTracedFallbackEnabled)
    }

    // MARK: - Offscreen still path

    /// The reason this slice exists: geometry behind the camera reflects only with the fallback.
    /// Off keeps the march-only behavior (no red — the march ray leaves the projection and fades).
    func testFallbackReflectsGeometryBehindCamera() async throws {
        _ = try requireRaytracingDevice()
        let without = try await renderOffscreenReflector(rayTracedFallback: false)
        let with = try await renderOffscreenReflector(rayTracedFallback: true)
        let withoutCoverage = centralRedCoverage(without)
        let withCoverage = centralRedCoverage(with)
        XCTAssertEqual(withoutCoverage, 0,
                       "the march cannot reflect behind-camera geometry; off must stay reflection-free")
        XCTAssertGreaterThan(withCoverage, 30,
                             "the RT fallback should reflect the behind-camera cube on the mirror wall")
    }

    /// Golden `ssr_rt_offscreen_reflection`: the offscreen-reflector fixture with the fallback on.
    /// Deterministic (offscreen still: no TAA, no jitter — sharp fallback rays).
    func testFallbackGolden() async throws {
        _ = try requireRaytracingDevice()
        let image = try await renderOffscreenReflector(rayTracedFallback: true, size: 128)
        try assertMatchesGolden(image.rgba8Pixels, width: image.width, height: image.height,
                                named: "ssr_rt_offscreen_reflection")
    }

    // MARK: - Live path

    private func makeLiveView(device: MTLDevice) -> MTKView {
        let rect = NSRect(x: 0, y: 0, width: 256, height: 256)
        let view = MTKView(frame: rect, device: device)
        view.isPaused = true
        view.enableSetNeedsDisplay = false
        view.autoResizeDrawable = false
        view.drawableSize = CGSize(width: 256, height: 256)
        let host = NSWindow(contentRect: rect, styleMask: [.borderless], backing: .buffered, defer: false)
        host.contentView = view
        window = host
        return view
    }

    private func renderLiveFrames(
        _ count: Int, renderer: MetalRenderer, view: MTKView, driver: DrawDriver, scene: Scene
    ) -> RendererStats {
        var stats = RendererStats()
        for _ in 0..<count {
            let frameDone = expectation(description: "frame")
            driver.onDraw = { [weak renderer] in
                renderer?.render(scene: scene, cameraOverride: nil) { _ in frameDone.fulfill() }
            }
            view.draw()
            wait(for: [frameDone], timeout: 15)
            stats = renderer.stats
        }
        return stats
    }

    /// On the live TAA path the fallback and the stage-1b temporal stabilizer run together: the
    /// trace (march + RT misses) feeds the history chain, and both stats report engagement.
    func testFallbackEngagesWithTemporalChain() throws {
        let device = try requireRaytracingDevice()
        let view = makeLiveView(device: device)

        let renderer = try MetalRenderer()
        renderer.antiAliasing = RendererAntiAliasingSettings(mode: .temporal)
        renderer.screenSpaceReflection = ssrSettings(rayTracedFallback: true)
        try renderer.attachTo(view: view)
        renderer.updateDrawableSize(to: view.drawableSize)
        renderer.collectsPassTimings = true
        let driver = DrawDriver()
        view.delegate = driver

        let (scene, _) = makeOffscreenReflectorScene()
        let stats = renderLiveFrames(8, renderer: renderer, view: view, driver: driver, scene: scene)

        XCTAssertEqual(stats.frameStatus, .rendered)
        XCTAssertTrue(stats.usedTemporalAntiAliasing)
        XCTAssertTrue(stats.usedScreenSpaceReflectionTemporal,
                      "the stabilized chain must keep running with the fallback active")
        XCTAssertTrue(stats.usedRayTracedReflectionFallback,
                      "a TAA + SSR + fallback frame must prepare and bind the RT resources")
        let names = Set(stats.passTimingsMilliseconds.map(\.name))
        XCTAssertTrue(names.contains("ssr"), "ssr pass must stay visible in timings; got \(names)")
    }

    /// Fallback disabled on the live path: the stat stays false and frames render normally — the
    /// march-only pipeline variant is untouched by the stage-2 wiring.
    func testFallbackOffReportsInactive() throws {
        let device = try requireRaytracingDevice()
        let view = makeLiveView(device: device)

        let renderer = try MetalRenderer()
        renderer.screenSpaceReflection = ssrSettings(rayTracedFallback: false)
        try renderer.attachTo(view: view)
        renderer.updateDrawableSize(to: view.drawableSize)
        let driver = DrawDriver()
        view.delegate = driver

        let (scene, _) = makeOffscreenReflectorScene()
        let stats = renderLiveFrames(4, renderer: renderer, view: view, driver: driver, scene: scene)

        XCTAssertEqual(stats.frameStatus, .rendered)
        XCTAssertFalse(stats.usedRayTracedReflectionFallback)
    }

    // MARK: - Golden helpers (the GoldenImageRegressionTests protocol)

    private func goldenDirectoryURL() -> URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .appendingPathComponent("../Resources/GoldenImages")
            .standardizedFileURL
    }

    private func assertMatchesGolden(
        _ rgba8: [UInt8], width: Int, height: Int, named name: String,
        file: StaticString = #filePath, line: UInt = #line
    ) throws {
        let referenceURL = goldenDirectoryURL().appendingPathComponent("\(name).png")
        if ProcessInfo.processInfo.environment["ATOMIC_RECORD_GOLDEN_IMAGES"] == "1" {
            try FileManager.default.createDirectory(at: goldenDirectoryURL(), withIntermediateDirectories: true)
            try pngData(rgba8, width: width, height: height).write(to: referenceURL, options: .atomic)
            throw XCTSkip("Recorded golden image: \(referenceURL.path)")
        }
        guard FileManager.default.fileExists(atPath: referenceURL.path) else {
            XCTFail("Missing golden image \(name).png. Record with ATOMIC_RECORD_GOLDEN_IMAGES=1 "
                    + "swift test --filter RasterRayTracedReflectionTests, review, and commit.",
                    file: file, line: line)
            return
        }
        let reference = try decodePNG(at: referenceURL)
        guard reference.width == width, reference.height == height else {
            XCTFail("Golden \(name) size \(reference.width)x\(reference.height) != rendered \(width)x\(height); re-record.",
                    file: file, line: line)
            return
        }
        var totalError = 0.0
        var badPixels = 0
        let pixelCount = width * height
        for pixel in 0..<pixelCount {
            let base = pixel * 4
            var worst = 0
            for channel in 0..<3 {
                let diff = abs(Int(rgba8[base + channel]) - Int(reference.pixels[base + channel]))
                worst = max(worst, diff)
                totalError += Double(diff)
            }
            if worst > 24 { badPixels += 1 }
        }
        let meanError = totalError / Double(pixelCount * 3)
        let badFraction = Double(badPixels) / Double(pixelCount)
        XCTAssertLessThan(meanError, 1.5,
                          "RT reflection golden \(name): mean per-channel error \(meanError) too high",
                          file: file, line: line)
        XCTAssertLessThan(badFraction, 0.01,
                          "RT reflection golden \(name): \(badPixels) pixels deviate by > 24",
                          file: file, line: line)
    }

    private func pngData(_ rgba8: [UInt8], width: Int, height: Int) throws -> Data {
        let colorSpace = CGColorSpace(name: CGColorSpace.sRGB)!
        var pixels = rgba8
        let context = try XCTUnwrap(CGContext(
            data: &pixels, width: width, height: height, bitsPerComponent: 8,
            bytesPerRow: width * 4, space: colorSpace,
            bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue))
        let image = try XCTUnwrap(context.makeImage())
        let data = NSMutableData()
        let destination = try XCTUnwrap(CGImageDestinationCreateWithData(
            data as CFMutableData, UTType.png.identifier as CFString, 1, nil))
        CGImageDestinationAddImage(destination, image, nil)
        CGImageDestinationFinalize(destination)
        return data as Data
    }

    private func decodePNG(at url: URL) throws -> (pixels: [UInt8], width: Int, height: Int) {
        let source = try XCTUnwrap(CGImageSourceCreateWithURL(url as CFURL, nil))
        let image = try XCTUnwrap(CGImageSourceCreateImageAtIndex(source, 0, nil))
        let width = image.width
        let height = image.height
        var pixels = [UInt8](repeating: 0, count: width * height * 4)
        let colorSpace = CGColorSpace(name: CGColorSpace.sRGB)!
        let context = try XCTUnwrap(CGContext(
            data: &pixels, width: width, height: height, bitsPerComponent: 8,
            bytesPerRow: width * 4, space: colorSpace,
            bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue))
        context.draw(image, in: CGRect(x: 0, y: 0, width: width, height: height))
        return (pixels, width, height)
    }
}

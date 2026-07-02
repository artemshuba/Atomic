import CoreGraphics
import Foundation
import ImageIO
import UniformTypeIdentifiers
import XCTest
@testable import AtomicBase

/// Pixel-level visual regression for the offscreen raster paths (`renderImage`), replacing the
/// manual "look at the viewport / compare screenshots by eye" step.
///
/// References live in `Tests/AtomicBaseTests/Resources/GoldenImages/`. To (re)record them after an
/// *intentional* visual change:
///
///     ATOMIC_RECORD_GOLDEN_IMAGES=1 swift test --filter GoldenImageRegressionTests
///
/// then review the changed PNGs (they are the review artifact) and commit them.
///
/// Comparison is tolerant to tiny GPU/driver variation (mean per-channel error and a bad-pixel
/// budget) but fails loudly on real look changes; on failure the actual image and a difference
/// heat map are written to a temp directory and attached to the test log.
@MainActor
final class GoldenImageRegressionTests: XCTestCase {
    // MARK: - Cases

    func testGoldenKitchenSinkForward() throws {
        let renderer = try makeRenderer()
        let (scene, camera) = makeKitchenSinkScene()
        let image = try XCTUnwrap(renderer.renderImage(
            scene: scene, camera: camera, size: CGSize(width: 320, height: 240), supersampleFactor: 1))
        try assertMatchesGolden(image, named: "kitchen_sink_forward")
    }

    func testGoldenKitchenSinkPostProcessed() throws {
        let renderer = try makeRenderer()
        renderer.bloom.isEnabled = true
        let (scene, camera) = makeKitchenSinkScene()
        let image = try XCTUnwrap(renderer.renderImage(
            scene: scene, camera: camera, size: CGSize(width: 320, height: 240),
            options: RenderImageOptions(supersampleFactor: 1, includesPostProcessing: true)))
        try assertMatchesGolden(image, named: "kitchen_sink_post")
    }

    func testGoldenTransparencyAndEmission() throws {
        let renderer = try makeRenderer()
        let (scene, camera) = makeTransparencyEmissionScene()
        let image = try XCTUnwrap(renderer.renderImage(
            scene: scene, camera: camera, size: CGSize(width: 320, height: 240), supersampleFactor: 1))
        try assertMatchesGolden(image, named: "transparency_emission_forward")
    }

    func testGoldenProceduralSkyBackground() throws {
        let renderer = try makeRenderer()
        let scene = Scene(environment: SceneEnvironment(
            background: .proceduralSky(ProceduralSky()),
            ambientLight: .color(Vector3(0.05, 0.05, 0.06))
        ))
        let camera = scene.addCamera(position: Vector3(0, 0.5, 4), lookAt: Vector3(0, 0.6, 0), fov: 70)
        scene.addLight(type: .directional, intensity: 1, rotation: Vector3(-0.7, 0.4, 0))
        scene.addMesh(
            name: "Anchor",
            mesh: Primitives.sphere(radius: 0.5),
            material: BasicMaterial(color: Vector3(0.7, 0.7, 0.72)),
            position: Vector3(0, 0.2, 0)
        )
        let image = try XCTUnwrap(renderer.renderImage(
            scene: scene, camera: camera, size: CGSize(width: 320, height: 240), supersampleFactor: 1))
        try assertMatchesGolden(image, named: "procedural_sky_forward")
    }

    // MARK: - Path-tracer goldens
    //
    // PT is Monte Carlo, so determinism requires pinning everything that affects sampling:
    // a fixed sample budget (never `.timeBudget`), hash-based RNG keyed on (pixel, sample) —
    // which the shader already uses — denoise off, native presentation (no MetalFX), and one
    // backend (`.compute`, available on every Metal device; `.hardware` intersects with
    // different arithmetic and would need its own references).

    func testGoldenPathTracerKitchenSink() throws {
        let renderer = try makePathTracerRenderer()
        let (scene, camera) = makeKitchenSinkScene()
        let image = try XCTUnwrap(renderer.renderImage(
            scene: scene, camera: camera, size: CGSize(width: 192, height: 144), supersampleFactor: 1))
        try assertMatchesGolden(image, named: "pt_kitchen_sink_compute")
    }

    func testGoldenPathTracerTransparencyAndEmission() throws {
        let renderer = try makePathTracerRenderer()
        let (scene, camera) = makeTransparencyEmissionScene()
        let image = try XCTUnwrap(renderer.renderImage(
            scene: scene, camera: camera, size: CGSize(width: 192, height: 144), supersampleFactor: 1))
        try assertMatchesGolden(image, named: "pt_transparency_emission_compute")
    }

    private func makePathTracerRenderer() throws -> MetalRenderer {
        let renderer = try makeRenderer()
        renderer.renderMode = .pathTracer
        renderer.pathTracerBackend = .compute
        renderer.pathTracerSettings = RendererPathTracerSettings(
            maxBounces: 4,
            denoiseStrength: 0,
            upscalerMode: .native,
            samplingBudget: .fixedSamples(48),
            lightSampling: .nee
        )
        return renderer
    }

    // MARK: - Fixture scenes (deterministic: procedural content only, no file assets, time = 0)

    private func makeRenderer() throws -> MetalRenderer {
        guard MTLCreateSystemDefaultDevice() != nil else {
            throw XCTSkip("Metal device unavailable")
        }
        return try MetalRenderer()
    }

    private func makeKitchenSinkScene() -> (Scene, Node) {
        let scene = Scene(environment: SceneEnvironment(
            background: .color(Vector3(0.02, 0.03, 0.05)),
            ambientLight: .color(Vector3(0.05, 0.05, 0.06))
        ))
        let camera = scene.addCamera(position: Vector3(0, 1.6, 5.5), lookAt: Vector3(0, 0.4, 0), fov: 55)
        scene.addLight(type: .directional, intensity: 1, rotation: Vector3(-0.9, 0.6, 0))
        scene.addLight(type: .point, color: Vector3(1, 0.85, 0.7), intensity: 0.8, range: 12, position: Vector3(2.5, 2, 2))

        // PBR ladder: roughness left->right, dielectric front / metal back.
        for column in 0..<4 {
            for row in 0..<2 {
                let material = BasicMaterial(color: Vector3(0.7, 0.45, 0.35))
                material.roughness = 0.1 + 0.25 * Float(column)
                material.metallic = row == 1 ? 1.0 : 0.0
                scene.addMesh(
                    name: "Sphere\(column)_\(row)",
                    mesh: Primitives.sphere(radius: 0.42),
                    material: material,
                    position: Vector3(Float(column) * 1.1 - 1.65, 0.42, Float(row) * -1.4)
                )
            }
        }
        scene.addMesh(
            name: "Floor",
            mesh: Primitives.cube(size: 1),
            material: BasicMaterial(color: Vector3(0.35, 0.35, 0.38)),
            position: Vector3(0, -0.05, 0),
            scale: Vector3(12, 0.1, 12),
            castsShadows: false
        )
        return (scene, camera)
    }

    private func makeTransparencyEmissionScene() -> (Scene, Node) {
        let scene = Scene(environment: SceneEnvironment(
            background: .color(Vector3(0.01, 0.01, 0.02)),
            ambientLight: .color(Vector3(0.04, 0.04, 0.05))
        ))
        let camera = scene.addCamera(position: Vector3(0, 1.2, 4.6), lookAt: Vector3(0, 0.5, 0), fov: 55)
        scene.addLight(type: .directional, intensity: 0.9, rotation: Vector3(-0.8, 0.5, 0))

        let glass = BasicMaterial(color: Vector3(0.9, 0.95, 1.0))
        glass.surface.transmission = 0.85
        glass.surface.ior = 1.45
        glass.roughness = 0.05
        scene.addMesh(
            name: "Glass",
            mesh: Primitives.sphere(radius: 0.5),
            material: glass,
            position: Vector3(-0.8, 0.5, 0.6)
        )

        let emissive = BasicMaterial(
            color: Vector3(0.05, 0.05, 0.05),
            emissionColor: Vector3(1.0, 0.55, 0.2),
            emissionStrength: 4
        )
        scene.addMesh(
            name: "Emissive",
            mesh: Primitives.cube(size: 0.7),
            material: emissive,
            position: Vector3(0.9, 0.35, -0.4),
            rotation: Vector3(0, 0.6, 0)
        )

        scene.addMesh(
            name: "Backdrop",
            mesh: Primitives.cube(size: 1),
            material: BasicMaterial(color: Vector3(0.4, 0.42, 0.45)),
            position: Vector3(0, 0.75, -1.8),
            scale: Vector3(6, 1.5, 0.2)
        )
        scene.addMesh(
            name: "Floor",
            mesh: Primitives.cube(size: 1),
            material: BasicMaterial(color: Vector3(0.3, 0.3, 0.33)),
            position: Vector3(0, -0.05, 0),
            scale: Vector3(10, 0.1, 10),
            castsShadows: false
        )
        return (scene, camera)
    }

    // MARK: - Golden comparison

    /// Mean per-channel absolute difference budget (0-255 scale).
    private static let meanErrorBudget = 1.5
    /// A pixel is "bad" when any RGB channel differs by more than this.
    private static let badPixelChannelThreshold = 12
    /// Fraction of bad pixels tolerated (sub-pixel edge/rasterization wiggle).
    private static let badPixelFractionBudget = 0.005

    private func goldenDirectoryURL() -> URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()          // Core
            .deletingLastPathComponent()          // AtomicBaseTests
            .appendingPathComponent("Resources/GoldenImages", isDirectory: true)
    }

    private func assertMatchesGolden(
        _ image: RenderedImage,
        named name: String,
        file: StaticString = #filePath,
        line: UInt = #line
    ) throws {
        let referenceURL = goldenDirectoryURL().appendingPathComponent("\(name).png")

        if ProcessInfo.processInfo.environment["ATOMIC_RECORD_GOLDEN_IMAGES"] == "1" {
            try FileManager.default.createDirectory(
                at: goldenDirectoryURL(), withIntermediateDirectories: true)
            try pngData(from: image).write(to: referenceURL, options: .atomic)
            throw XCTSkip("Recorded golden image: \(referenceURL.path)")
        }

        guard FileManager.default.fileExists(atPath: referenceURL.path) else {
            XCTFail(
                "Missing golden image \(name).png. Record it with "
                    + "ATOMIC_RECORD_GOLDEN_IMAGES=1 swift test --filter GoldenImageRegressionTests, "
                    + "review, and commit.",
                file: file, line: line)
            return
        }

        let reference = try decodePNG(at: referenceURL)
        guard reference.width == image.width, reference.height == image.height else {
            XCTFail(
                "Golden \(name) size \(reference.width)x\(reference.height) != rendered \(image.width)x\(image.height); re-record.",
                file: file, line: line)
            return
        }

        var totalError = 0.0
        var badPixels = 0
        let pixelCount = image.width * image.height
        var diffPixels = [UInt8](repeating: 255, count: pixelCount * 4)
        for pixel in 0..<pixelCount {
            let base = pixel * 4
            var worst = 0
            for channel in 0..<3 {
                let diff = abs(Int(image.rgba8Pixels[base + channel]) - Int(reference.rgba8Pixels[base + channel]))
                totalError += Double(diff)
                worst = max(worst, diff)
            }
            if worst > Self.badPixelChannelThreshold {
                badPixels += 1
            }
            // Heat map: amplified worst-channel difference in red.
            let heat = UInt8(min(worst * 8, 255))
            diffPixels[base] = heat
            diffPixels[base + 1] = 0
            diffPixels[base + 2] = 0
        }
        let meanError = totalError / Double(pixelCount * 3)
        let badFraction = Double(badPixels) / Double(pixelCount)

        if meanError > Self.meanErrorBudget || badFraction > Self.badPixelFractionBudget {
            let dumpDirectory = FileManager.default.temporaryDirectory
                .appendingPathComponent("atomic-golden-failures", isDirectory: true)
            try? FileManager.default.createDirectory(at: dumpDirectory, withIntermediateDirectories: true)
            let actualURL = dumpDirectory.appendingPathComponent("\(name).actual.png")
            let diffURL = dumpDirectory.appendingPathComponent("\(name).diff.png")
            try? pngData(from: image).write(to: actualURL, options: .atomic)
            try? pngData(from: RenderedImage(width: image.width, height: image.height, rgba8Pixels: diffPixels))
                .write(to: diffURL, options: .atomic)
            XCTFail(
                "Golden \(name) mismatch: mean error \(String(format: "%.3f", meanError)) "
                    + "(budget \(Self.meanErrorBudget)), bad pixels \(String(format: "%.3f", badFraction * 100))% "
                    + "(budget \(Self.badPixelFractionBudget * 100)%). Actual: \(actualURL.path) Diff: \(diffURL.path). "
                    + "If the change is intentional, re-record with ATOMIC_RECORD_GOLDEN_IMAGES=1 and commit.",
                file: file, line: line)
        }
    }

    // MARK: - PNG I/O

    private func pngData(from image: RenderedImage) throws -> Data {
        var pixels = image.rgba8Pixels
        let data = CFDataCreate(nil, &pixels, pixels.count)!
        let provider = CGDataProvider(data: data)!
        let cgImage = CGImage(
            width: image.width,
            height: image.height,
            bitsPerComponent: 8,
            bitsPerPixel: 32,
            bytesPerRow: image.width * 4,
            space: CGColorSpaceCreateDeviceRGB(),
            bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.premultipliedLast.rawValue),
            provider: provider,
            decode: nil,
            shouldInterpolate: false,
            intent: .defaultIntent
        )!
        let output = NSMutableData()
        let destination = CGImageDestinationCreateWithData(output, UTType.png.identifier as CFString, 1, nil)!
        CGImageDestinationAddImage(destination, cgImage, nil)
        guard CGImageDestinationFinalize(destination) else {
            throw NSError(domain: "GoldenImageRegressionTests", code: 1, userInfo: [
                NSLocalizedDescriptionKey: "PNG encode failed"
            ])
        }
        return output as Data
    }

    private func decodePNG(at url: URL) throws -> RenderedImage {
        guard let source = CGImageSourceCreateWithURL(url as CFURL, nil),
              let cgImage = CGImageSourceCreateImageAtIndex(source, 0, nil) else {
            throw NSError(domain: "GoldenImageRegressionTests", code: 2, userInfo: [
                NSLocalizedDescriptionKey: "PNG decode failed for \(url.path)"
            ])
        }
        let width = cgImage.width
        let height = cgImage.height
        var pixels = [UInt8](repeating: 0, count: width * height * 4)
        let context = CGContext(
            data: &pixels,
            width: width,
            height: height,
            bitsPerComponent: 8,
            bytesPerRow: width * 4,
            space: CGColorSpaceCreateDeviceRGB(),
            bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
        )!
        context.draw(cgImage, in: CGRect(x: 0, y: 0, width: width, height: height))
        return RenderedImage(width: width, height: height, rgba8Pixels: pixels)
    }
}

import CoreGraphics
import Foundation
import Metal
import XCTest
@testable import AtomicBase

/// Budget/progress/cancellation regression coverage for the progressive path-tracer still API
/// (`renderPathTracerImage(...onSampleProgress:)`). These are the tests that would have caught the
/// 1-spp still bug — the goldens survived it because they were recorded *with* the bug — plus the
/// per-sample progress and cancellation contract.
///
/// All renders use small sizes and the portable `.compute` backend (available on every Metal device)
/// with native presentation, so results are deterministic and cheap.
@MainActor
final class PathTracerStillBudgetTests: XCTestCase {
    // MARK: - Determinism

    func testFixedBudgetIsDeterministicAcrossRenders() async throws {
        let (scene, camera) = try makeScene()
        let renderer = try makeRenderer(samples: 8)

        let __pt54 = await renderer.renderImage(
            scene: scene, camera: camera, size: size, supersampleFactor: 1)
        let first = try XCTUnwrap(__pt54)
        let __pt55 = await renderer.renderImage(
            scene: scene, camera: camera, size: size, supersampleFactor: 1)
        let second = try XCTUnwrap(__pt55)

        XCTAssertEqual(first.width, second.width)
        XCTAssertEqual(first.height, second.height)
        // Same budget + scene + backend → byte-identical pixels (hash-based RNG keyed on pixel/sample).
        XCTAssertEqual(first.rgba8Pixels, second.rgba8Pixels)
    }

    // MARK: - Budget efficacy (the 1-spp regression guard)

    func testHigherBudgetChangesTheImage() async throws {
        let (scene, camera) = try makeScene()

        let oneRenderer = try makeRenderer(samples: 1)
        let oneSampleImage = await oneRenderer.renderImage(
            scene: scene, camera: camera, size: size, supersampleFactor: 1)
        let oneSample = try XCTUnwrap(oneSampleImage)
        let eightRenderer = try makeRenderer(samples: 8)
        let eightSamplesImage = await eightRenderer.renderImage(
            scene: scene, camera: camera, size: size, supersampleFactor: 1)
        let eightSamples = try XCTUnwrap(eightSamplesImage)

        XCTAssertEqual(oneSample.rgba8Pixels.count, eightSamples.rgba8Pixels.count)
        // The whole point of honoring the budget: 8 spp must differ from 1 spp. Equality here means the
        // still is ignoring the budget again (the original 1-spp bug).
        XCTAssertNotEqual(
            oneSample.rgba8Pixels, eightSamples.rgba8Pixels,
            "fixedSamples(1) and fixedSamples(8) produced identical pixels — the still is ignoring the budget")
        // And the convergence should measurably reduce Monte Carlo noise (fewer speckled pixels).
        XCTAssertLessThan(
            noiseEstimate(eightSamples), noiseEstimate(oneSample),
            "8 spp should be less noisy than 1 spp")
    }

    func testStillResolveDenoiseAppliesAfterEarlySampleWindow() async throws {
        let (scene, camera) = try makeScene()

        let rawRenderer = try makeRenderer(samples: 128, denoiseStrength: 0)
        let rawImage = await rawRenderer.renderImage(
            scene: scene, camera: camera, size: size, supersampleFactor: 1)
        let raw = try XCTUnwrap(rawImage)
        let denoisedRenderer = try makeRenderer(samples: 128, denoiseStrength: 1)
        let denoisedImage = await denoisedRenderer.renderImage(
            scene: scene, camera: camera, size: size, supersampleFactor: 1)
        let denoised = try XCTUnwrap(denoisedImage)

        // The legacy resolve filter used to shut itself off after sample index 95, so a high-sample still
        // with denoiseStrength 1 was byte-identical to denoiseStrength 0. Stills now keep that final
        // edge-aware resolve active while the live preview retains the early-window policy.
        XCTAssertNotEqual(
            raw.rgba8Pixels,
            denoised.rgba8Pixels,
            "high-sample still denoiseStrength must affect the final resolve")
    }

    // MARK: - Progress callback

    func testProgressCallbackFiresPerSampleWithMonotonicCounts() async throws {
        let (scene, camera) = try makeScene()
        let targetSamples = 6
        let renderer = try makeRenderer(samples: targetSamples)

        var counts: [Int] = []
        var targets: [Int?] = []
        let image = await renderer.renderPathTracerImage(
            scene: scene, camera: camera, size: size, options: RenderImageOptions()
        ) { progress in
            counts.append(progress.sampleCount)
            targets.append(progress.targetSamples)
            return true
        }
        XCTAssertNotNil(image)

        // One callback per accumulated sample, counts strictly increasing 1...target.
        XCTAssertEqual(counts, Array(1...targetSamples))
        // The target is reported for a convergeTo budget so a host can show a determinate fraction.
        XCTAssertEqual(targets, Array(repeating: targetSamples, count: targetSamples))
    }

    func testProgressFractionReachesOne() async throws {
        let (scene, camera) = try makeScene()
        let renderer = try makeRenderer(samples: 4)

        var lastFraction: Double?
        _ = await renderer.renderPathTracerImage(
            scene: scene, camera: camera, size: size, options: RenderImageOptions()
        ) { progress in
            lastFraction = progress.fraction
            return true
        }
        XCTAssertEqual(try XCTUnwrap(lastFraction), 1.0, accuracy: 0.0001)
    }

    // MARK: - Cancellation

    func testCancellationStopsEarlyAndReturnsPartialImage() async throws {
        let (scene, camera) = try makeScene()
        let renderer = try makeRenderer(samples: 32)

        var observed: [Int] = []
        let cancelAfter = 3
        let image = await renderer.renderPathTracerImage(
            scene: scene, camera: camera, size: size, options: RenderImageOptions()
        ) { progress in
            observed.append(progress.sampleCount)
            // Return false once we have accumulated `cancelAfter` samples: cancel before the next.
            return progress.sampleCount < cancelAfter
        }

        // Stopped exactly at the cancel point — no samples beyond it were accumulated.
        XCTAssertEqual(observed.last, cancelAfter)
        XCTAssertLessThan(observed.count, 32)
        // A cancelled render still yields the current-accumulation (partial) image.
        let partial = try XCTUnwrap(image)
        XCTAssertEqual(partial.width, Int(size.width))
        XCTAssertEqual(partial.height, Int(size.height))
    }

    func testCancellationBeforeFirstSampleReturnsNil() async throws {
        let (scene, camera) = try makeScene()
        let renderer = try makeRenderer(samples: 8)

        // Cancelling on the very first callback still yields the first accumulated sample (the callback
        // fires *after* the sample lands), so the image is the 1-spp partial — never nil for a valid
        // scene. This documents that at least one sample always completes before a cancel is observed.
        let image = await renderer.renderPathTracerImage(
            scene: scene, camera: camera, size: size, options: RenderImageOptions()
        ) { _ in false }
        XCTAssertNotNil(image)
    }

    // MARK: - Fallback

    func testNonPathTracerModeFallsBackToRasterAndSkipsCallback() async throws {
        let (scene, camera) = try makeScene()
        let renderer = try makeRenderer(samples: 8)
        renderer.renderMode = .realtime

        var callbackFired = false
        let image = await renderer.renderPathTracerImage(
            scene: scene, camera: camera, size: size, options: RenderImageOptions()
        ) { _ in
            callbackFired = true
            return true
        }
        XCTAssertNotNil(image)
        XCTAssertFalse(callbackFired, "raster fallback must not invoke the per-sample callback")
    }

    // MARK: - Fixtures

    private let size = CGSize(width: 96, height: 72)

    private func makeRenderer(samples: Int, denoiseStrength: Float = 0) throws -> MetalRenderer {
        guard MTLCreateSystemDefaultDevice() != nil else {
            throw XCTSkip("Metal device unavailable")
        }
        let renderer = try MetalRenderer()
        renderer.renderMode = .pathTracer
        renderer.pathTracerBackend = .compute
        renderer.pathTracerSettings = RendererPathTracerSettings(
            maxBounces: 3,
            denoiseStrength: denoiseStrength,
            upscalerMode: .native,
            samplingBudget: .fixedSamples(samples),
            lightSampling: .nee
        )
        return renderer
    }

    private func makeScene() throws -> (Scene, Node) {
        guard MTLCreateSystemDefaultDevice() != nil else {
            throw XCTSkip("Metal device unavailable")
        }
        let scene = Scene(environment: SceneEnvironment(
            background: .color(Vector3(0.02, 0.03, 0.05)),
            ambientLight: .color(Vector3(0.05, 0.05, 0.06))
        ))
        let camera = scene.addCamera(position: Vector3(0, 1.4, 4.5), lookAt: Vector3(0, 0.4, 0), fov: 55)
        scene.addLight(type: .directional, intensity: 1.2, rotation: Vector3(-0.8, 0.4, 0))
        scene.addMesh(
            name: "Sphere",
            mesh: Primitives.sphere(radius: 0.5),
            material: BasicMaterial(color: Vector3(0.7, 0.45, 0.35)),
            position: Vector3(0, 0.5, 0)
        )
        scene.addMesh(
            name: "Floor",
            mesh: Primitives.cube(size: 1),
            material: BasicMaterial(color: Vector3(0.35, 0.35, 0.38)),
            position: Vector3(0, -0.05, 0),
            scale: Vector3(8, 0.1, 8),
            castsShadows: false
        )
        return (scene, camera)
    }

    /// Rough Monte Carlo noise proxy: mean absolute luma difference between horizontally adjacent
    /// pixels. Fewer samples leave more per-pixel speckle, so this drops as the budget rises.
    private func noiseEstimate(_ image: RenderedImage) -> Double {
        var total = 0.0
        var count = 0
        for y in 0..<image.height {
            for x in 1..<image.width {
                let a = luma(image, x: x, y: y)
                let b = luma(image, x: x - 1, y: y)
                total += abs(a - b)
                count += 1
            }
        }
        return count == 0 ? 0 : total / Double(count)
    }

    private func luma(_ image: RenderedImage, x: Int, y: Int) -> Double {
        let base = (y * image.width + x) * 4
        let r = Double(image.rgba8Pixels[base])
        let g = Double(image.rgba8Pixels[base + 1])
        let b = Double(image.rgba8Pixels[base + 2])
        return 0.299 * r + 0.587 * g + 0.114 * b
    }
}

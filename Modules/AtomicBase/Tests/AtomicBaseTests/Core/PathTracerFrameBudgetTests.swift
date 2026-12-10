import Metal
import XCTest
import simd
@testable import AtomicBase

/// The live path tracer's frame budget and light selection: a resting view's samples traced in slices end up
/// exactly as whole samples would, one light per vertex converges to the same picture as every light, and the
/// slicing decisions follow the measured cost.
@MainActor
final class PathTracerFrameBudgetTests: XCTestCase {
    /// Side of the rendered test images, pixels: several slice tiles across.
    private static let imageSide = 96
    /// Samples each image accumulates before the comparison.
    private static let comparedSamples = 6
    /// Slices each sample is cut into in the sliced run.
    private static let sliceCount = 3

    // MARK: - Slices

    func testSlicedSamplesEndExactlyAsWholeSamples() throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Metal unavailable") }
        let (scene, camera) = Self.makeRoom()

        let whole = try MetalRenderer()
        Self.configure(whole, sampling: .everyLight, budget: nil)
        var wholeImage: RenderedImage?
        for _ in 0..<Self.comparedSamples {
            wholeImage = whole.renderPathTracerPreviewImageForTesting(scene: scene, camera: camera, size: Self.size)
        }

        let sliced = try MetalRenderer()
        Self.configure(sliced, sampling: .everyLight, budget: 4)
        sliced.pathTracerCoordinator.sliceCountForTesting = Self.sliceCount
        var slicedImage: RenderedImage?
        var lastStats = RendererStats()
        var slicedFrames = 0
        // The first sample has no picture to start from and is traced whole; the rest take three frames each.
        for _ in 0..<(1 + (Self.comparedSamples - 1) * Self.sliceCount) {
            slicedImage = sliced.renderPathTracerPreviewImageForTesting(
                scene: scene, camera: camera, size: Self.size, observeStats: { lastStats = $0 })
            slicedFrames += lastStats.pathTracerSliceCount > 1 ? 1 : 0
        }

        XCTAssertEqual(slicedFrames, (Self.comparedSamples - 1) * Self.sliceCount, "every later sample is sliced")
        XCTAssertEqual(lastStats.pathTracerSampleCount, Self.comparedSamples)
        let expected = try XCTUnwrap(wholeImage).rgba8Pixels
        let actual = try XCTUnwrap(slicedImage).rgba8Pixels
        XCTAssertEqual(actual, expected, "a sliced sample traces every pixel once with the same seeds")
    }

    func testASliceInProgressShowsThePictureSoFar() throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Metal unavailable") }
        let (scene, camera) = Self.makeRoom()
        let sliced = try MetalRenderer()
        Self.configure(sliced, sampling: .everyLight, budget: 4)
        sliced.pathTracerCoordinator.sliceCountForTesting = Self.sliceCount

        let first = try XCTUnwrap(sliced.renderPathTracerPreviewImageForTesting(scene: scene, camera: camera,
                                                                                 size: Self.size))
        var stats = RendererStats()
        let partway = try XCTUnwrap(sliced.renderPathTracerPreviewImageForTesting(
            scene: scene, camera: camera, size: Self.size, observeStats: { stats = $0 }))

        XCTAssertEqual(stats.pathTracerSliceCount, Self.sliceCount)
        XCTAssertGreaterThanOrEqual(stats.pathTracerSampleCount, 1, "the renderer keeps driving frames")
        // Untraced tiles keep the first sample; nothing goes black while the slices come in.
        XCTAssertEqual(Self.meanGreen(partway), Self.meanGreen(first), accuracy: Self.meanGreen(first) * 0.1)
    }

    // MARK: - One light per vertex

    func testOneLightPerVertexConvergesToEveryLight() throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Metal unavailable") }
        let (scene, camera) = Self.makeRoom()
        let samples = 192

        func meanColor(_ sampling: RendererAnalyticLightSampling) throws -> SIMD3<Float> {
            let renderer = try MetalRenderer()
            Self.configure(renderer, sampling: sampling, budget: nil)
            var image: RenderedImage?
            for _ in 0..<samples {
                image = renderer.renderPathTracerPreviewImageForTesting(scene: scene, camera: camera, size: Self.size)
            }
            return Self.meanColor(try XCTUnwrap(image))
        }

        let every = try meanColor(.everyLight)
        let one = try meanColor(.oneLight)
        for channel in 0..<3 {
            XCTAssertGreaterThan(every[channel], 20, "the lights reach the room")
            XCTAssertEqual(one[channel], every[channel], accuracy: every[channel] * 0.04,
                           "channel \(channel): picking one light by its weight is unbiased")
        }
    }

    // MARK: - Decisions

    func testASliceCountKeepsEachFrameWithinTheBudget() {
        XCTAssertEqual(MetalPathTracerFrameSlicing.sliceCount(pixels: 1000, budget: 5, millisecondsPerPixel: nil), 1,
                       "nothing measured yet: whole samples")
        XCTAssertEqual(MetalPathTracerFrameSlicing.sliceCount(pixels: 1000, budget: 5, millisecondsPerPixel: 0.004), 1)
        XCTAssertEqual(MetalPathTracerFrameSlicing.sliceCount(pixels: 1000, budget: 5, millisecondsPerPixel: 0.026), 6)
        XCTAssertEqual(MetalPathTracerFrameSlicing.sliceCount(pixels: 1000, budget: 5, millisecondsPerPixel: 1),
                       MetalPathTracerFrameSlicing.maximumSliceCount)
    }

    func testAMovingFrameFitsTheBudgetInSteps() {
        let fullPixels = 1080 * 694
        // 26 ms a frame against 5 ms: about 44% of the side.
        let moving = MetalPathTracerFrameSlicing.movingDimension(
            fullDimension: 1080, fullPixels: fullPixels, budget: 5, millisecondsPerPixel: 26 / Double(fullPixels))
        XCTAssertEqual(moving, 420)
        XCTAssertEqual(moving % MetalPathTracerFrameSlicing.movingDimensionStep, 0)
        XCTAssertEqual(MetalPathTracerFrameSlicing.movingDimension(
            fullDimension: 1080, fullPixels: fullPixels, budget: 5, millisecondsPerPixel: 2 / Double(fullPixels)), 1080,
            "a frame that fits keeps the full size")
        XCTAssertEqual(MetalPathTracerFrameSlicing.movingDimension(
            fullDimension: 1080, fullPixels: fullPixels, budget: 5, millisecondsPerPixel: nil), 540,
            "half the side before anything is measured")
        XCTAssertEqual(MetalPathTracerFrameSlicing.movingDimension(
            fullDimension: 1080, fullPixels: fullPixels, budget: 1, millisecondsPerPixel: 1),
            MetalPathTracerFrameSlicing.minimumMovingDimension)
    }

    func testTheCameraRestsAfterAFewStillFrames() {
        var slicing = MetalPathTracerFrameSlicing()
        let still = matrix_identity_float4x4
        var turned = matrix_identity_float4x4
        turned.columns.3.x = 1

        slicing.noteCamera(viewProjection: still)
        XCTAssertFalse(slicing.isCameraMoving, "the first frame has nothing to have moved from")
        slicing.noteCamera(viewProjection: turned)
        XCTAssertTrue(slicing.isCameraMoving)
        for _ in 1..<MetalPathTracerFrameSlicing.restingFrameCount {
            slicing.noteCamera(viewProjection: turned)
            XCTAssertTrue(slicing.isCameraMoving)
        }
        slicing.noteCamera(viewProjection: turned)
        XCTAssertFalse(slicing.isCameraMoving)
    }

    func testASampleInProgressStartsOverWhenTheAccumulationDoes() {
        var slicing = MetalPathTracerFrameSlicing()
        XCTAssertTrue(slicing.beginSample(4, restarts: false, sliceCount: 3))
        XCTAssertFalse(slicing.finishSlice())
        XCTAssertFalse(slicing.beginSample(4, restarts: false, sliceCount: 5), "the sample in progress goes on")
        XCTAssertEqual(slicing.sliceCount, 3)
        XCTAssertEqual(slicing.nextSlice, 1)

        XCTAssertTrue(slicing.beginSample(0, restarts: true, sliceCount: 2), "an edit starts a new sample")
        XCTAssertEqual(slicing.nextSlice, 0)
        XCTAssertFalse(slicing.finishSlice())
        XCTAssertTrue(slicing.finishSlice())
    }

    // MARK: - Scene

    private static var size: CGSize { CGSize(width: imageSide, height: imageSide) }

    /// A floor and a box lit by three coloured lamps and a sun, seen from above at an angle.
    private static func makeRoom() -> (Scene, Node) {
        let scene = Scene(environment: SceneEnvironment(background: .color(Vector3(0.05, 0.05, 0.06)),
                                                        ambientLight: .color(Vector3(0, 0, 0))))
        let white = BasicMaterial(color: Vector3(0.8, 0.8, 0.8), colorEncoding: .linear,
                                  specularStrength: 0.5, roughness: 0.6)
        scene.addMesh(name: "Floor", mesh: Primitives.plane(width: 6, depth: 6), material: white)
        scene.addMesh(name: "Box", mesh: Primitives.box(width: 1, height: 1, depth: 1), material: white,
                      position: Vector3(0.4, 0.5, -0.3))
        scene.addLight(name: "Red", type: .point, color: Vector3(1, 0.3, 0.2), intensity: 4, range: 6,
                       sourceRadius: 0.05, castsShadows: true, position: Vector3(-1.2, 1.5, 0.6))
        scene.addLight(name: "Green", type: .point, color: Vector3(0.3, 1, 0.4), intensity: 3, range: 6,
                       sourceRadius: 0.05, castsShadows: true, position: Vector3(1.4, 1.2, 1.0))
        scene.addLight(name: "Blue", type: .point, color: Vector3(0.3, 0.4, 1), intensity: 5, range: 6,
                       sourceRadius: 0.05, castsShadows: true, position: Vector3(0.2, 2.0, -1.6))
        let sun = scene.addLight(name: "Sun", type: .directional, color: Vector3(1, 0.95, 0.9), intensity: 1.5,
                                 castsShadows: true, position: Vector3(2, 4, 1))
        sun.lookAt(target: Vector3(0, 0, 0))
        let camera = scene.addCamera(position: Vector3(0, 4, 3.5), lookAt: Vector3(0, 0, 0), fov: 45)
        return (scene, camera)
    }

    private static func configure(_ renderer: MetalRenderer, sampling: RendererAnalyticLightSampling,
                                  budget: Double?) {
        renderer.renderMode = .pathTracer
        renderer.pathTracerBackend = .automatic
        var settings = RendererPathTracerSettings(maxBounces: 3, denoiseStrength: 0, upscalerMode: .native,
                                                  samplingBudget: .convergeTo(samples: 1024), lightSampling: .nee)
        settings.analyticLightSampling = sampling
        settings.frameBudgetMilliseconds = budget
        renderer.pathTracerSettings = settings
    }

    private static func meanGreen(_ image: RenderedImage) -> Float {
        meanColor(image).y
    }

    /// Mean of each channel over the image, 0–255.
    private static func meanColor(_ image: RenderedImage) -> SIMD3<Float> {
        var total = SIMD3<Float>(repeating: 0)
        let pixels = image.width * image.height
        for index in 0..<pixels {
            total += SIMD3<Float>(Float(image.rgba8Pixels[index * 4]), Float(image.rgba8Pixels[index * 4 + 1]),
                                  Float(image.rgba8Pixels[index * 4 + 2]))
        }
        return total / Float(pixels)
    }
}

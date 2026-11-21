import AppKit
import ImageIO
import Metal
import MetalKit
import UniformTypeIdentifiers
import XCTest
@testable import AtomicBase

/// How screen-space GI shares occlusion with the rest of the raster lighting.
///
/// - AO hands occlusion over to SSGI: where the gather hit geometry, the forward pass already
///   replaced that share of the ambient irradiance with the measured bounce, so the post composite's
///   AO must not darken it again.
/// - SSGI occludes the environment reflection: a mirror-like floor in a room corner must stop
///   reflecting the sky where the gather sees walls.
/// - The gather hemispheres around the velocity pass's interpolated vertex normals instead of
///   normals rebuilt from depth, which shaded tessellated curves in facets.
///
/// The fixture is a room corner — floor, back wall, left wall — where gather confidence runs from
/// near 1 in the corner to near 0 on the open floor. Assertions select pixels by the frame's own
/// SSGI confidence and normals rather than by hand-placed screen rectangles.
@MainActor
final class ScreenSpaceGIOcclusionTests: XCTestCase {
    private final class DrawDriver: NSObject, MTKViewDelegate {
        var onDraw: ((MTKView) -> Void)?
        func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {}
        func draw(in view: MTKView) { onDraw?(view) }
    }

    /// One rendered frame: the drawable as linear RGB, plus SSGI's confidence and the decoded world
    /// normals when SSGI ran.
    private struct Frame {
        /// The drawable as stored: RGBA8, sRGB-encoded, top-left origin.
        let rgba8: [UInt8]
        let color: [SIMD3<Float>]
        let confidence: [Float]?
        let normals: [SIMD3<Float>]?
        let width: Int
        let height: Int
    }

    /// Frames per render: enough for TAA and the SSGI history to settle.
    private static let settleFrames = 24

    /// Viewport size in pixels.
    private static let viewportSize: CGFloat = 256

    /// Gather confidence above which a pixel counts as "SSGI sees geometry here".
    private static let confidentHit: Float = 0.4

    /// Gather confidence below which a pixel counts as open (SSGI sees the environment).
    private static let openHemisphere: Float = 0.1

    private var window: NSWindow?

    override func tearDown() async throws {
        window?.contentView = nil
        window = nil
        try await super.tearDown()
    }

    // MARK: - AO handoff

    /// Before the handoff the composite multiplied the frame by AO whether or not SSGI had already
    /// occluded the ambient there, so AO darkened confident pixels exactly as much with SSGI on as off.
    /// Now AO darkens only the share SSGI missed: `ao' = 1 - (1 - ao)(1 - confidence)`.
    func testAmbientOcclusionDoesNotDarkenWhereScreenSpaceGIHit() throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Metal device unavailable") }
        let scene = makeCornerScene(floor: BasicMaterial(color: Vector3(0.7, 0.7, 0.7)), specular: 0)

        let giWithAO = try render(scene, screenSpaceGI: true, ambientOcclusion: true)
        let giWithoutAO = try render(scene, screenSpaceGI: true, ambientOcclusion: false)
        let plainWithAO = try render(scene, screenSpaceGI: false, ambientOcclusion: true)
        let plainWithoutAO = try render(scene, screenSpaceGI: false, ambientOcclusion: false)

        let confidence = try XCTUnwrap(giWithAO.confidence)
        let confident = mask(giWithAO) { confidence[$0] > Self.confidentHit }
        XCTAssertGreaterThan(confident.count, 500, "the corner must give SSGI confident hits")
        let meanConfidence = confident.reduce(Float(0)) { $0 + confidence[$1] } / Float(confident.count)

        let darkeningWithGI = 1 - meanLuminance(giWithAO, confident) / meanLuminance(giWithoutAO, confident)
        let darkeningWithoutGI = 1 - meanLuminance(plainWithAO, confident) / meanLuminance(plainWithoutAO, confident)
        print("""
        [SSGI AO handoff] confident pixels \(confident.count), mean confidence \(meanConfidence); \
        AO darkening with SSGI \(darkeningWithGI), without \(darkeningWithoutGI)
        """)

        XCTAssertGreaterThan(darkeningWithoutGI, 0.05, "AO must darken the corner when SSGI is off")
        XCTAssertLessThan(darkeningWithGI, darkeningWithoutGI * (1 - meanConfidence * 0.5),
                          "AO must not darken again where SSGI already occluded the ambient "
                              + "(with SSGI \(darkeningWithGI), without \(darkeningWithoutGI))")
    }

    // MARK: - Specular occlusion

    /// A metallic floor has no diffuse term, so SSGI's diffuse injection cannot change it: any
    /// difference between SSGI on and off is the reflection. Before specular occlusion the floor
    /// mirrored the blue environment as brightly in the corner as in the open.
    func testScreenSpaceGIOccludesEnvironmentReflection() throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Metal device unavailable") }
        let mirrorFloor = BasicMaterial(color: Vector3(0.9, 0.9, 0.9), roughness: 0.35, metallic: 1)
        let scene = makeCornerScene(floor: mirrorFloor, specular: 1.5)

        let with = try render(scene, screenSpaceGI: true, ambientOcclusion: false)
        let without = try render(scene, screenSpaceGI: false, ambientOcclusion: false)

        let confidence = try XCTUnwrap(with.confidence)
        let normals = try XCTUnwrap(with.normals)
        let floorCorner = mask(with) { normals[$0].y > 0.9 && confidence[$0] > Self.confidentHit }
        let floorOpen = mask(with) { normals[$0].y > 0.9 && confidence[$0] < Self.openHemisphere }
        XCTAssertGreaterThan(floorCorner.count, 300, "the floor must reach into the corner")
        XCTAssertGreaterThan(floorOpen.count, 300, "the floor must also lie in the open")

        let cornerRatio = meanBlueExcess(with, floorCorner) / meanBlueExcess(without, floorCorner)
        let openRatio = meanBlueExcess(with, floorOpen) / meanBlueExcess(without, floorOpen)
        print("[SSGI specular occlusion] sky reflection kept: corner \(cornerRatio), open floor \(openRatio)")

        XCTAssertLessThan(cornerRatio, 0.75, "the corner floor must stop mirroring the sky (kept \(cornerRatio))")
        XCTAssertGreaterThan(openRatio, 0.9, "the open floor must keep its sky reflection (kept \(openRatio))")
    }

    // MARK: - Normals

    /// The gather's normals are the interpolated vertex normals: on a coarse sphere they follow the
    /// true sphere normal within a few degrees, where a normal rebuilt from depth follows each flat
    /// facet (up to half a facet's angle — 11° here — off).
    func testGatherNormalsFollowTheSmoothSurface() throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Metal device unavailable") }
        let radius: Float = 0.5
        let cameraDistance: Float = 3
        let fieldOfView: Float = 40
        let scene = Scene(environment: SceneEnvironment(
            background: .color(Vector3(0, 0, 0)), ambientLight: .color(Vector3(0.2, 0.2, 0.2))))
        scene.addCamera(position: Vector3(0, 0, cameraDistance), lookAt: Vector3(0, 0, 0), fov: fieldOfView)
        scene.addLight(type: .directional, intensity: 2, rotation: Vector3(-0.8, 0.4, 0))
        scene.addMesh(name: "CoarseSphere",
                      mesh: Primitives.sphere(radius: radius, latitudeSegments: 8, longitudeSegments: 16),
                      material: BasicMaterial(color: Vector3(0.7, 0.7, 0.7)), position: Vector3(0, 0, 0))

        let frame = try render(scene, screenSpaceGI: true, ambientOcclusion: false)
        let normals = try XCTUnwrap(frame.normals, "the velocity pass must write normals while SSGI runs")

        // Analytic ray–sphere normal per pixel, inside the disc away from its rim.
        let tanHalf = tan(fieldOfView * .pi / 360)
        let camera = SIMD3<Float>(0, 0, cameraDistance)
        var errorSum: Float = 0
        var count: Float = 0
        for y in 0..<frame.height {
            for x in 0..<frame.width {
                let ndc = SIMD2<Float>((Float(x) + 0.5) / Float(frame.width) * 2 - 1,
                                       1 - (Float(y) + 0.5) / Float(frame.height) * 2)
                let direction = simd_normalize(SIMD3<Float>(ndc.x * tanHalf, ndc.y * tanHalf, -1))
                let b = simd_dot(camera, direction)
                let discriminant = b * b - (simd_dot(camera, camera) - radius * radius)
                // Keep well inside the silhouette, where the coarse polygon covers the sphere's disc.
                guard discriminant > radius * radius * 0.25 else { continue }
                let hit = camera + direction * (-b - discriminant.squareRoot())
                let truth = simd_normalize(hit)
                let stored = normals[y * frame.width + x]
                errorSum += acos(max(-1, min(1, simd_dot(truth, stored)))) * 180 / .pi
                count += 1
            }
        }
        let meanError = errorSum / count
        print("[SSGI normals] coarse sphere: mean angle to the true normal \(meanError)° over \(Int(count)) pixels")
        XCTAssertGreaterThan(count, 2000)
        XCTAssertLessThan(meanError, 3, "gather normals must follow the smooth surface, not its facets")
    }

    // MARK: - Golden

    /// Golden `ssgi_corner_occlusion`: the corner with a satin metal floor under SSGI + GTAO — the
    /// three changes together (AO handoff, specular occlusion, vertex normals) as one image.
    /// Re-record after an intentional change with
    /// `ATOMIC_RECORD_GOLDEN_IMAGES=1 swift test --filter ScreenSpaceGIOcclusionTests`.
    func testCornerOcclusionGolden() throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Metal device unavailable") }
        let satinFloor = BasicMaterial(color: Vector3(0.75, 0.7, 0.62), roughness: 0.4, metallic: 0.5)
        let frame = try render(makeCornerScene(floor: satinFloor, specular: 1), screenSpaceGI: true, ambientOcclusion: true)
        try assertMatchesGolden(frame.rgba8, width: frame.width, height: frame.height, named: "ssgi_corner_occlusion")
    }

    // MARK: - Fixture

    /// A room corner lit by a low sun and a blue environment: floor (y = 0), back wall facing +z at
    /// z = -2, left wall facing +x at x = -2. `specular` is the environment reflection intensity.
    private func makeCornerScene(floor: BasicMaterial, specular: Float) -> Scene {
        let scene = Scene(environment: SceneEnvironment(
            background: .color(Vector3(0.2, 0.35, 0.8)),
            ambientLight: .color(Vector3(0.12, 0.12, 0.12)),
            imageBasedLighting: SceneImageBasedLighting(
                diffuseColor: Vector3(0.6, 0.75, 1.0), specularColor: Vector3(0.25, 0.45, 1.0),
                colorEncoding: .linear, diffuseIntensity: 0.3, specularIntensity: specular)
        ))
        scene.addCamera(position: Vector3(1.6, 1.5, 2.2), lookAt: Vector3(-1.3, 0.3, -1.3), fov: 60)
        scene.addLight(type: .directional, intensity: 2.0, rotation: Vector3(-0.7, 0.6, 0))
        let wall = BasicMaterial(color: Vector3(0.8, 0.78, 0.74))
        scene.addMesh(name: "Floor", mesh: Primitives.cube(size: 1), material: floor,
                      position: Vector3(0, -0.05, 0), scale: Vector3(4.2, 0.1, 4.2), castsShadows: false)
        scene.addMesh(name: "BackWall", mesh: Primitives.cube(size: 1), material: wall,
                      position: Vector3(0, 1.3, -2.1), scale: Vector3(4.2, 2.6, 0.2))
        scene.addMesh(name: "LeftWall", mesh: Primitives.cube(size: 1), material: wall,
                      position: Vector3(-2.1, 1.3, 0), scale: Vector3(0.2, 2.6, 4.2))
        return scene
    }

    // MARK: - Rendering

    private func render(_ scene: Scene, screenSpaceGI: Bool, ambientOcclusion: Bool) throws -> Frame {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let view = makeLiveView(device: device)
        let renderer = try MetalRenderer()
        defer { renderer.teardown() }
        renderer.antiAliasing = RendererAntiAliasingSettings(mode: .temporal)
        renderer.toneMappingMode = .none
        renderer.ambientOcclusion = RendererAmbientOcclusionSettings(
            isEnabled: ambientOcclusion, intensity: 1.5, worldRadius: 0.6, technique: .gtao)
        renderer.globalIllumination = RendererGlobalIlluminationSettings(
            screenSpaceGI: RendererScreenSpaceGISettings(isEnabled: screenSpaceGI, intensity: 1, radius: 2, quality: .high))
        try renderer.attachTo(view: view)
        renderer.updateDrawableSize(to: view.drawableSize)
        let driver = DrawDriver()
        view.delegate = driver

        var drawable: (any CAMetalDrawable)?
        for _ in 0..<Self.settleFrames {
            drawable = try renderFrame(renderer: renderer, scene: scene, view: view, driver: driver)
        }
        XCTAssertEqual(renderer.stats.usedScreenSpaceGI, screenSpaceGI)

        let rgba8 = try readRGBA8(XCTUnwrap(drawable).texture)
        let color = rgba8Linear(rgba8)
        let confidence = try renderer.screenSpaceGIInjectionTextureForTesting().map { try readHalf4($0).map(\.w) }
        let normals = try renderer.screenSpaceGINormalTextureForTesting().map(readNormals)
        let size = Int(Self.viewportSize)
        return Frame(rgba8: rgba8, color: color, confidence: confidence, normals: normals, width: size, height: size)
    }

    private func makeLiveView(device: MTLDevice) -> MTKView {
        let rect = NSRect(x: 0, y: 0, width: Self.viewportSize, height: Self.viewportSize)
        let view = MTKView(frame: rect, device: device)
        view.isPaused = true
        view.enableSetNeedsDisplay = false
        view.autoResizeDrawable = false
        view.framebufferOnly = false // allow blitting the drawable for pixel readback
        view.drawableSize = CGSize(width: Self.viewportSize, height: Self.viewportSize)
        let host = NSWindow(contentRect: rect, styleMask: [.borderless], backing: .buffered, defer: false)
        host.contentView = view
        window = host
        return view
    }

    /// Drives one live frame and waits until the GPU has finished it. (The window is never on
    /// screen, so the drawable is never presented; its contents are still readable.)
    private func renderFrame(
        renderer: MetalRenderer, scene: Scene, view: MTKView, driver: DrawDriver
    ) throws -> any CAMetalDrawable {
        let frameDone = expectation(description: "frame completed")
        var renderedDrawable: (any CAMetalDrawable)?
        driver.onDraw = { [weak renderer] drawingView in
            guard let renderer, let drawable = drawingView.currentDrawable else {
                XCTFail("renderer or drawable unavailable during draw")
                frameDone.fulfill()
                return
            }
            renderedDrawable = drawable
            renderer.render(scene: scene, cameraOverride: nil) { _ in frameDone.fulfill() }
        }
        view.draw()
        wait(for: [frameDone], timeout: 30)
        return try XCTUnwrap(renderedDrawable)
    }

    // MARK: - Readback

    private func readBytes(_ texture: MTLTexture, bytesPerPixel: Int) throws -> Data {
        let device = texture.device
        let bytesPerRow = texture.width * bytesPerPixel
        let length = bytesPerRow * texture.height
        let queue = try XCTUnwrap(device.makeCommandQueue())
        let buffer = try XCTUnwrap(device.makeBuffer(length: length, options: .storageModeShared))
        let commands = try XCTUnwrap(queue.makeCommandBuffer())
        let blit = try XCTUnwrap(commands.makeBlitCommandEncoder())
        blit.copy(
            from: texture, sourceSlice: 0, sourceLevel: 0, sourceOrigin: MTLOrigin(x: 0, y: 0, z: 0),
            sourceSize: MTLSize(width: texture.width, height: texture.height, depth: 1),
            to: buffer, destinationOffset: 0, destinationBytesPerRow: bytesPerRow,
            destinationBytesPerImage: length)
        blit.endEncoding()
        commands.commit()
        commands.waitUntilCompleted()
        return Data(bytes: buffer.contents(), count: length)
    }

    /// The 8-bit drawable as RGBA8, whatever its channel order.
    private func readRGBA8(_ texture: MTLTexture) throws -> [UInt8] {
        let bytes = try readBytes(texture, bytesPerPixel: 4)
        let swapsRedAndBlue = texture.pixelFormat == .bgra8Unorm || texture.pixelFormat == .bgra8Unorm_srgb
        var rgba8 = [UInt8](repeating: 255, count: bytes.count)
        for pixel in 0..<(texture.width * texture.height) {
            let base = pixel * 4
            rgba8[base] = bytes[base + (swapsRedAndBlue ? 2 : 0)]
            rgba8[base + 1] = bytes[base + 1]
            rgba8[base + 2] = bytes[base + (swapsRedAndBlue ? 0 : 2)]
        }
        return rgba8
    }

    /// RGBA8 sRGB decoded to linear RGB.
    private func rgba8Linear(_ rgba8: [UInt8]) -> [SIMD3<Float>] {
        func linear(_ byte: UInt8) -> Float {
            let encoded = Float(byte) / 255
            return encoded <= 0.04045 ? encoded / 12.92 : pow((encoded + 0.055) / 1.055, 2.4)
        }
        return stride(from: 0, to: rgba8.count, by: 4).map { base in
            SIMD3<Float>(linear(rgba8[base]), linear(rgba8[base + 1]), linear(rgba8[base + 2]))
        }
    }

    private func readHalf4(_ texture: MTLTexture) throws -> [SIMD4<Float>] {
        let bytes = try readBytes(texture, bytesPerPixel: 8)
        return bytes.withUnsafeBytes { raw in
            let halves = raw.bindMemory(to: Float16.self)
            return (0..<(texture.width * texture.height)).map { pixel in
                SIMD4<Float>(Float(halves[pixel * 4]), Float(halves[pixel * 4 + 1]),
                             Float(halves[pixel * 4 + 2]), Float(halves[pixel * 4 + 3]))
            }
        }
    }

    /// The octahedral `rg16Snorm` normals decoded to unit vectors (`Velocity.metal`).
    private func readNormals(_ texture: MTLTexture) throws -> [SIMD3<Float>] {
        let bytes = try readBytes(texture, bytesPerPixel: 4)
        return bytes.withUnsafeBytes { raw in
            let values = raw.bindMemory(to: Int16.self)
            return (0..<(texture.width * texture.height)).map { pixel in
                let e = SIMD2<Float>(max(-1, Float(values[pixel * 2]) / 32767),
                                     max(-1, Float(values[pixel * 2 + 1]) / 32767))
                var n = SIMD3<Float>(e.x, e.y, 1 - abs(e.x) - abs(e.y))
                if n.z < 0 {
                    let signs = SIMD2<Float>(n.x >= 0 ? 1 : -1, n.y >= 0 ? 1 : -1)
                    n.x = (1 - abs(e.y)) * signs.x
                    n.y = (1 - abs(e.x)) * signs.y
                }
                return simd_normalize(n)
            }
        }
    }

    // MARK: - Measures

    private func mask(_ frame: Frame, _ predicate: (Int) -> Bool) -> [Int] {
        (0..<(frame.width * frame.height)).filter(predicate)
    }

    private func meanLuminance(_ frame: Frame, _ pixels: [Int]) -> Float {
        pixels.reduce(Float(0)) { sum, pixel in
            sum + simd_dot(frame.color[pixel], SIMD3<Float>(0.2126, 0.7152, 0.0722))
        } / Float(max(pixels.count, 1))
    }

    /// Mean blue minus red: how much of the blue environment a pixel reflects.
    private func meanBlueExcess(_ frame: Frame, _ pixels: [Int]) -> Float {
        pixels.reduce(Float(0)) { sum, pixel in sum + frame.color[pixel].z - frame.color[pixel].x }
            / Float(max(pixels.count, 1))
    }

    // MARK: - Golden helpers (the GoldenImageRegressionTests protocol: same directory + record env var)

    private func goldenDirectoryURL() -> URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .appendingPathComponent("../Resources/GoldenImages")
            .standardizedFileURL
    }

    /// Mean per-channel error below 1.5 and under 1 % of pixels off by more than 24 — the
    /// GoldenImageRegressionTests tolerance.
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
                    + "swift test --filter ScreenSpaceGIOcclusionTests, review, and commit.",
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
        XCTAssertLessThan(meanError, 1.5, "golden \(name): mean per-channel error \(meanError) too high",
                          file: file, line: line)
        XCTAssertLessThan(Double(badPixels) / Double(pixelCount), 0.01,
                          "golden \(name): \(badPixels) pixels deviate by > 24", file: file, line: line)
    }

    private func pngData(_ rgba8: [UInt8], width: Int, height: Int) throws -> Data {
        let colorSpace = try XCTUnwrap(CGColorSpace(name: CGColorSpace.sRGB))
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
        var pixels = [UInt8](repeating: 0, count: image.width * image.height * 4)
        let colorSpace = try XCTUnwrap(CGColorSpace(name: CGColorSpace.sRGB))
        let context = try XCTUnwrap(CGContext(
            data: &pixels, width: image.width, height: image.height, bitsPerComponent: 8,
            bytesPerRow: image.width * 4, space: colorSpace,
            bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue))
        context.draw(image, in: CGRect(x: 0, y: 0, width: image.width, height: image.height))
        return (pixels, image.width, image.height)
    }
}

import AppKit
import Metal
import MetalKit
import XCTest
@testable import AtomicBase

/// Screen-space GI reaches host surface shaders (`atomic_shade_surface`), not only `f_main`.
///
/// The red-wall bounce fixture of `RasterScreenSpaceGITests`, with the floor drawn by a host surface
/// shader instead of a `BasicMaterial`. The same scene renders twice under TAA, with SSGI off and on; the
/// rendered floor next to the wall must turn redder with SSGI on, while the far floor barely changes.
/// Before the surface ABI carried texture 26 the host floor kept its ambient/IBL; only the wall at the
/// region's edge changed.
@MainActor
final class SurfaceShaderScreenSpaceGITests: XCTestCase {
    private final class DrawDriver: NSObject, MTKViewDelegate {
        var onDraw: ((MTKView) -> Void)?
        func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {}
        func draw(in view: MTKView) { onDraw?(view) }
    }

    /// Frames per render: enough for TAA and the SSGI history to settle.
    private static let settleFrames = 24

    /// Viewport size in pixels.
    private static let viewportSize: CGFloat = 256

    private static let shaderID = "atomic.test.surface.ssgi.floor"

    /// SSGI intensity, raised above the physical 1 so the bounce stands well clear of TAA noise.
    private static let bounceIntensity: Float = 4

    /// Smallest rise in red excess (0-255) beside the wall that counts as receiving the bounce. Measured
    /// at intensity 4: +10.8 with the host injection, +2.6 with the host path opted out (the region's edge
    /// catches the wall, a `BasicMaterial` that itself brightens under SSGI).
    private static let minimumBounce: Float = 6

    /// A neutral grey host surface: everything the engine lights, nothing of its own.
    private static let floorFragment = """
    fragment float4 f_surface_ssgi_floor(ShaderMaterialVertex in [[stage_in]],
        constant ShaderMaterialParameters& params [[buffer(5)]]
        ATOMIC_SURFACE_LIGHTING_BINDINGS) {
        AtomicSurface s;
        s.baseColor = params.vector0.rgb;
        s.opacity = 1.0;
        s.normal = in.normal;
        s.roughness = 0.8;
        s.metallic = 0.0;
        s.specular = 0.5;
        s.clearcoat = 0.0;
        s.clearcoatRoughness = 0.1;
        s.ambientOcclusion = 1.0;
        s.emission = float3(0.0);
        return atomic_shade_surface(s, in ATOMIC_SURFACE_LIGHTING_ARGS);
    }
    """

    private var window: NSWindow?

    override func tearDown() async throws {
        window?.contentView = nil
        window = nil
        try await super.tearDown()
    }

    func testOpaqueSurfaceShaderReceivesScreenSpaceBounce() throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Metal device unavailable") }

        let without = try renderFloor(screenSpaceGI: false)
        let with = try renderFloor(screenSpaceGI: true)

        // Floor next to the wall (lower left of frame) and far from it (lower right), as in the
        // `BasicMaterial` fixture. Red excess over green measures the bounce.
        let nearWithout = redExcess(without, x0: 0.05, x1: 0.30, y0: 0.60, y1: 0.90)
        let nearWith = redExcess(with, x0: 0.05, x1: 0.30, y0: 0.60, y1: 0.90)
        let farWithout = redExcess(without, x0: 0.75, x1: 0.98, y0: 0.60, y1: 0.90)
        let farWith = redExcess(with, x0: 0.75, x1: 0.98, y0: 0.60, y1: 0.90)

        XCTAssertGreaterThan(nearWith - nearWithout, Self.minimumBounce,
                             "the host floor beside the red wall must turn redder with SSGI on "
                                 + "(red excess \(nearWithout) -> \(nearWith))")
        XCTAssertGreaterThan(nearWith - nearWithout, (farWith - farWithout) * 1.5,
                             "the bounce must be stronger beside the wall (near \(nearWith - nearWithout), "
                                 + "far \(farWith - farWithout))")
        print("[SSGI surface shader] red excess near wall \(nearWithout) -> \(nearWith), far \(farWithout) -> \(farWith)")
    }

    // MARK: - Rendering

    private struct Frame {
        let pixels: [UInt8]
        let width: Int
        let height: Int
    }

    private func renderFloor(screenSpaceGI: Bool) throws -> Frame {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let view = makeLiveView(device: device)

        let renderer = try MetalRenderer()
        renderer.antiAliasing = RendererAntiAliasingSettings(mode: .temporal)
        renderer.globalIllumination = RendererGlobalIlluminationSettings(
            screenSpaceGI: RendererScreenSpaceGISettings(
                isEnabled: screenSpaceGI, intensity: Self.bounceIntensity, radius: 5, quality: .high))
        try renderer.attachTo(view: view)
        renderer.updateDrawableSize(to: view.drawableSize)

        let source = try ShaderMaterialABISource.surfaceHeader() + "\n" + Self.floorFragment
        let library = try renderer.device.makeLibrary(source: source, options: nil)
        try renderer.registerShaderMaterial(MetalShaderMaterialDefinition(
            shaderID: Self.shaderID, fragmentFunctionName: "f_surface_ssgi_floor", library: library))

        let driver = DrawDriver()
        view.delegate = driver
        let scene = makeBounceScene()
        var drawable: (any CAMetalDrawable)?
        for _ in 0..<Self.settleFrames {
            drawable = try renderFrame(renderer: renderer, scene: scene, view: view, driver: driver)
        }

        XCTAssertEqual(renderer.stats.usedScreenSpaceGI, screenSpaceGI)
        return try readback(XCTUnwrap(drawable))
    }

    /// Red wall (x = -1.5, facing +x) beside a floor drawn by the host surface shader.
    private func makeBounceScene() -> Scene {
        let scene = Scene(environment: SceneEnvironment(
            background: .color(Vector3(0.02, 0.02, 0.025)),
            ambientLight: .color(Vector3(0.15, 0.15, 0.15))
        ))
        scene.addCamera(position: Vector3(2.5, 2.0, 5.0), lookAt: Vector3(-0.5, 0.4, 0), fov: 55)
        scene.addLight(type: .directional, intensity: 2.2, rotation: Vector3(-0.9, 0.35, 0))
        scene.addMesh(
            name: "RedWall",
            mesh: Primitives.cube(size: 1),
            material: BasicMaterial(color: Vector3(0.85, 0.04, 0.04)),
            position: Vector3(-1.6, 1.0, -1.0),
            scale: Vector3(0.2, 2.2, 6.0)
        )
        scene.addMesh(
            name: "SurfaceShaderFloor",
            mesh: Primitives.cube(size: 1),
            material: ShaderMaterial(
                shaderID: Self.shaderID,
                parameters: ShaderMaterialParameters([SIMD4<Float>(0.62, 0.62, 0.62, 1)]),
                fallbackSurface: SurfaceProperties(
                    baseColor: Vector3(0.62, 0.62, 0.62), roughness: 0.8, metallic: 0, specularStrength: 0.5)),
            position: Vector3(1.5, -0.06, -1.0),
            scale: Vector3(6.5, 0.12, 8.0),
            castsShadows: false
        )
        return scene
    }

    private func makeLiveView(device: MTLDevice) -> MTKView {
        let rect = NSRect(x: 0, y: 0, width: Self.viewportSize, height: Self.viewportSize)
        let view = MTKView(frame: rect, device: device)
        view.isPaused = true
        view.enableSetNeedsDisplay = false
        view.autoResizeDrawable = false
        view.framebufferOnly = false // allow blitting the presented drawable for pixel readback
        view.drawableSize = CGSize(width: Self.viewportSize, height: Self.viewportSize)
        let host = NSWindow(contentRect: rect, styleMask: [.borderless], backing: .buffered, defer: false)
        host.contentView = view
        window = host
        return view
    }

    /// Drives one live frame and waits until the GPU has finished it: `render`'s completion runs after
    /// every command the frame submitted. (The test window is never on screen, so the drawable is never
    /// presented; its contents are still readable.)
    private func renderFrame(
        renderer: MetalRenderer, scene: Scene, view: MTKView, driver: DrawDriver
    ) throws -> any CAMetalDrawable {
        let frameQueued = expectation(description: "frame completed")
        var renderedDrawable: (any CAMetalDrawable)?
        driver.onDraw = { [weak renderer] drawingView in
            guard let renderer, let drawable = drawingView.currentDrawable else {
                XCTFail("renderer or drawable unavailable during draw")
                frameQueued.fulfill()
                return
            }
            renderedDrawable = drawable
            renderer.render(scene: scene, cameraOverride: nil) { _ in frameQueued.fulfill() }
        }
        view.draw()
        wait(for: [frameQueued], timeout: 30)
        return try XCTUnwrap(renderedDrawable)
    }

    /// The rendered drawable as RGBA8, top-left origin.
    private func readback(_ drawable: any CAMetalDrawable) throws -> Frame {
        let texture = drawable.texture
        let device = texture.device
        let width = texture.width
        let height = texture.height
        let bytesPerRow = width * 4
        let queue = try XCTUnwrap(device.makeCommandQueue())
        let buffer = try XCTUnwrap(device.makeBuffer(length: bytesPerRow * height, options: .storageModeShared))
        let commands = try XCTUnwrap(queue.makeCommandBuffer())
        let blit = try XCTUnwrap(commands.makeBlitCommandEncoder())
        blit.copy(
            from: texture, sourceSlice: 0, sourceLevel: 0, sourceOrigin: MTLOrigin(x: 0, y: 0, z: 0),
            sourceSize: MTLSize(width: width, height: height, depth: 1),
            to: buffer, destinationOffset: 0, destinationBytesPerRow: bytesPerRow,
            destinationBytesPerImage: bytesPerRow * height)
        blit.endEncoding()
        commands.commit()
        commands.waitUntilCompleted()

        let raw = buffer.contents().bindMemory(to: UInt8.self, capacity: bytesPerRow * height)
        var pixels = [UInt8](repeating: 0, count: bytesPerRow * height)
        let swapsRedAndBlue = texture.pixelFormat == .bgra8Unorm || texture.pixelFormat == .bgra8Unorm_srgb
        for pixel in 0..<(width * height) {
            let base = pixel * 4
            pixels[base] = raw[base + (swapsRedAndBlue ? 2 : 0)]
            pixels[base + 1] = raw[base + 1]
            pixels[base + 2] = raw[base + (swapsRedAndBlue ? 0 : 2)]
            pixels[base + 3] = raw[base + 3]
        }
        return Frame(pixels: pixels, width: width, height: height)
    }

    /// Mean of red minus green (0-255) over a normalized screen rect.
    private func redExcess(_ frame: Frame, x0: Float, x1: Float, y0: Float, y1: Float) -> Float {
        var sum: Float = 0
        var count: Float = 0
        for y in Int(Float(frame.height) * y0)..<Int(Float(frame.height) * y1) {
            for x in Int(Float(frame.width) * x0)..<Int(Float(frame.width) * x1) {
                let base = (y * frame.width + x) * 4
                sum += Float(frame.pixels[base]) - Float(frame.pixels[base + 1])
                count += 1
            }
        }
        return count > 0 ? sum / count : 0
    }
}

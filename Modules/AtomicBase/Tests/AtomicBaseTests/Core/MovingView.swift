import AppKit
import MetalKit
import XCTest
@testable import AtomicBase

/// A live view for tests of what a busy view does while it moves: it is drawn smaller then
/// (``MetalRenderer/adaptsRasterResolution``), at a step the test sets. Temporal anti-aliasing is on, bloom is off.
@MainActor
final class MovingView {
    private final class DrawDriver: NSObject, MTKViewDelegate {
        var onDraw: ((MTKView) -> Void)?

        func draw(in view: MTKView) { onDraw?(view) }
        func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {}
    }

    /// How far the camera goes in a moving frame, metres: too little to see, enough to count as moving.
    private static let creep: Float = 0.00001

    let renderer: MetalRenderer
    private let scene: Scene
    private let view: MTKView
    private let window: NSWindow
    private let driver = DrawDriver()

    init(scene: Scene, size: CGSize) throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal device unavailable") }

        let rect = NSRect(origin: .zero, size: size)
        view = MTKView(frame: rect, device: device)
        view.isPaused = true
        view.enableSetNeedsDisplay = false
        view.autoResizeDrawable = false
        view.framebufferOnly = false
        view.drawableSize = size
        window = NSWindow(contentRect: rect, styleMask: [.borderless], backing: .buffered, defer: false)
        window.isReleasedWhenClosed = false
        window.contentView = view

        self.scene = scene
        renderer = try MetalRenderer()
        try renderer.attachTo(view: view)
        renderer.updateDrawableSize(to: size)
        renderer.usesLateDrawableAcquisition = false
        renderer.adaptsRasterResolution = true
        renderer.bloom.isEnabled = false
        renderer.antiAliasing = RendererAntiAliasingSettings(mode: .temporal)
        view.delegate = driver
    }

    /// Draws `count` frames with the camera still and returns the last one's drawable.
    func rest(frames count: Int) throws -> any CAMetalDrawable {
        var drawable: (any CAMetalDrawable)?
        for _ in 0..<count { drawable = try drawFrame() }
        return try XCTUnwrap(drawable)
    }

    /// Draws `count` frames with the camera creeping, from step `level` of the resolution on, and returns the last
    /// one's drawable.
    func move(frames count: Int, level: Int) throws -> any CAMetalDrawable {
        let camera = try XCTUnwrap(scene.activeCamera)
        renderer.resolutionMeter = RasterResolutionMeter(level: level)
        var drawable: (any CAMetalDrawable)?
        for _ in 0..<count {
            camera.position = camera.position + Vector3(Self.creep, 0, 0)
            drawable = try drawFrame()
        }
        return try XCTUnwrap(drawable)
    }

    /// The bytes of `drawable`, blue, green, red and alpha of each pixel, row by row.
    static func pixels(of drawable: any CAMetalDrawable) throws -> [UInt8] {
        try values(of: drawable.texture, bytesPerPixel: 4)
    }

    /// The values of `texture`, as they lie in its pixels, row by row.
    static func values<Value>(of texture: MTLTexture, bytesPerPixel: Int) throws -> [Value] {
        let bytesPerRow = texture.width * bytesPerPixel
        let length = bytesPerRow * texture.height
        let queue = try XCTUnwrap(texture.device.makeCommandQueue())
        let buffer = try XCTUnwrap(texture.device.makeBuffer(length: length, options: .storageModeShared))
        let commands = try XCTUnwrap(queue.makeCommandBuffer())
        let blit = try XCTUnwrap(commands.makeBlitCommandEncoder())
        blit.copy(from: texture, sourceSlice: 0, sourceLevel: 0, sourceOrigin: MTLOrigin(x: 0, y: 0, z: 0),
                  sourceSize: MTLSize(width: texture.width, height: texture.height, depth: 1),
                  to: buffer, destinationOffset: 0, destinationBytesPerRow: bytesPerRow,
                  destinationBytesPerImage: length)
        blit.endEncoding()
        commands.commit()
        commands.waitUntilCompleted()

        return Array(UnsafeRawBufferPointer(start: buffer.contents(), count: length).bindMemory(to: Value.self))
    }

    /// Draws one live frame and waits until the GPU has finished it.
    private func drawFrame() throws -> any CAMetalDrawable {
        let frameCompleted = XCTestExpectation(description: "frame completed")
        var drawable: (any CAMetalDrawable)?
        driver.onDraw = { [weak renderer, scene] view in
            drawable = view.currentDrawable
            renderer?.render(scene: scene, cameraOverride: nil) { _ in frameCompleted.fulfill() }
        }
        view.draw()

        guard XCTWaiter().wait(for: [frameCompleted], timeout: 30) == .completed else {
            throw XCTestError(.timeoutWhileWaiting)
        }
        return try XCTUnwrap(drawable)
    }
}

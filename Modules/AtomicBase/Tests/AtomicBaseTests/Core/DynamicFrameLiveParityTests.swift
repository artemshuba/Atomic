import AppKit
import MetalKit
import XCTest
@testable import AtomicBase

@MainActor
final class DynamicFrameLiveParityTests: XCTestCase {
    private final class Driver: NSObject, MTKViewDelegate {
        var draw: (() -> Void)?
        func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {}
        func draw(in view: MTKView) { draw?() }
    }

    func testStationaryDynamicPixelsMatchStillAndRemovedTextureIsPruned() async throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal unavailable") }
        let view = MTKView(frame: NSRect(x: 0, y: 0, width: 64, height: 64), device: device)
        view.isPaused = true
        view.enableSetNeedsDisplay = false
        view.autoResizeDrawable = false
        view.drawableSize = CGSize(width: 64, height: 64)
        let window = NSWindow(contentRect: view.frame, styleMask: [.borderless], backing: .buffered, defer: false)
        window.contentView = view
        defer { window.contentView = nil }
        let renderer = try MetalRenderer(configuration: RenderConfiguration(bloom: RendererBloomSettings(isEnabled: false)))
        try renderer.attachTo(view: view)
        renderer.updateDrawableSize(to: view.drawableSize)
        renderer.usesLateDrawableAcquisition = false
        renderer.collectsDetailedStats = true
        view.framebufferOnly = false
        let driver = Driver()
        view.delegate = driver

        let scene = Scene()
        let camera = scene.addCamera(position: Vector3(0, 0, 4), lookAt: .zero)
        let asset = DynamicTextureAsset(width: 1, height: 1, mipmapped: false,
                                        initialBytes: [255, 0, 0, 255])
        let material = TextureMaterial(diffuse: .dynamic(asset, colorEncoding: .linear), lightingEnabled: false)
        scene.addMesh(name: "Dynamic", mesh: Primitives.cube(), material: material)

        func livePixel() async throws -> [UInt8] {
            var lastDrawable: CAMetalDrawable?
            for _ in 0..<6 {
                let completed = expectation(description: "live frame submitted")
                driver.draw = {
                    lastDrawable = view.currentDrawable
                    renderer.render(scene: scene, cameraOverride: nil) { _ in completed.fulfill() }
                }
                view.draw()
                await fulfillment(of: [completed], timeout: 30)
                XCTAssertEqual(renderer.stats.frameStatus, .rendered)
            }
            let texture = try XCTUnwrap(lastDrawable?.texture)
            // The still uses the same renderer queue and awaits GPU completion. It both provides
            // the independent image and fences earlier live submissions before texture readback.
            let rendered = await renderer.renderImage(scene: scene, camera: camera,
                size: CGSize(width: 64, height: 64), options: RenderImageOptions(includesPostProcessing: false))
            let image = try XCTUnwrap(rendered)
            let offset = (32 * 64 + 32) * 4
            let still = Array(image.rgba8Pixels[offset..<(offset + 4)])
            let buffer = try XCTUnwrap(device.makeBuffer(length: 256, options: .storageModeShared))
            let queue = try XCTUnwrap(device.makeCommandQueue())
            let command = try XCTUnwrap(queue.makeCommandBuffer())
            let blit = try XCTUnwrap(command.makeBlitCommandEncoder())
            blit.copy(from: texture, sourceSlice: 0, sourceLevel: 0,
                      sourceOrigin: MTLOrigin(x: 32, y: 32, z: 0), sourceSize: MTLSize(width: 1, height: 1, depth: 1),
                      to: buffer, destinationOffset: 0, destinationBytesPerRow: 256, destinationBytesPerImage: 256)
            blit.endEncoding()
            await withCheckedContinuation { (continuation: CheckedContinuation<Void, Never>) in
                command.addCompletedHandler { _ in continuation.resume() }
                command.commit()
            }
            XCTAssertEqual(command.status, .completed)
            XCTAssertNil(command.error)
            let bytes = buffer.contents().assumingMemoryBound(to: UInt8.self)
            let live = [bytes[2], bytes[1], bytes[0], bytes[3]] // BGRA drawable -> RGBA
            for channel in 0..<3 {
                XCTAssertLessThanOrEqual(abs(Int(live[channel]) - Int(still[channel])), 2,
                                        "Live and offscreen center pixels must agree")
            }
            return live
        }

        let red = try await livePixel()
        XCTAssertGreaterThan(red[0], 240)
        XCTAssertLessThan(red[1], 10)
        let initialAllocationCount = renderer.stats.textureResourceCacheCount
        XCTAssertGreaterThan(initialAllocationCount, 0)
        XCTAssertTrue(asset.replaceSlice([0, 255, 0, 255]))
        let green = try await livePixel()
        XCTAssertGreaterThan(green[1], 240)
        XCTAssertLessThan(green[0], 10)
        XCTAssertEqual(renderer.stats.meshUploadCount, 0)
        XCTAssertEqual(renderer.stats.textureResourceCacheCount, initialAllocationCount)

        // No new texture upload or scene revision accompanies this public in-place removal.
        material.diffuseTexture = nil
        let white = try await livePixel()
        XCTAssertGreaterThan(white[0], 240)
        XCTAssertGreaterThan(white[1], 240)
        XCTAssertEqual(renderer.stats.textureResourceCacheCount, 0,
                       "Removing the last reference must retire its cache entry without an unrelated upload")
    }
}

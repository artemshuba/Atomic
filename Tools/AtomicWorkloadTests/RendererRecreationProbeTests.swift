import AppKit
import MetalKit
import XCTest
@testable import AtomicBase
@testable import AtomicWorkload

/// Opt-in Release evidence, separate from the default functional suite and native cadence acceptance.
@MainActor
final class RendererRecreationProbeTests: XCTestCase {
    private struct Row: Codable {
        let lifetime: Int
        let loadedFootprintBytes: UInt64?
        let retiredFootprintBytes: UInt64?
        let deviceAllocatedBytes: Int
        let retainedOwners: [String]
        let completedNativeFrames: Int
    }

    private struct Evidence: Encodable {
        let schema = "atomic.renderer-recreation@1"
        let source = "MTKView GPU completion; presentation cadence and allocation ownership unmeasured"
        let warmupLifetimes = 2
        let textureSize = 2048
        let drawableWidth = 2560
        let drawableHeight = 1440
        var rows: [Row] = []
    }

    func testInteriorRendererRecreation() async throws {
        guard let path = ProcessInfo.processInfo.environment["ATOMIC_RENDERER_RECREATION_OUTPUT"] else {
            throw XCTSkip("Set ATOMIC_RENDERER_RECREATION_OUTPUT for the bounded Release memory probe")
        }
        #if DEBUG
        throw XCTSkip("Renderer recreation memory evidence requires Release")
        #else
        let output = URL(fileURLWithPath: path)
        XCTAssertFalse(FileManager.default.fileExists(atPath: path))
        guard !FileManager.default.fileExists(atPath: path) else { return }
        let assetsRoot = output.deletingPathExtension().appendingPathExtension("assets")
        let assets = try await InteriorAssets.prepare(at: assetsRoot)
        defer { try? FileManager.default.removeItem(at: assetsRoot) }
        try await capture(assets: assets, output: output)
        #endif
    }

    private func capture(assets: InteriorAssets, output: URL) async throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        var evidence = Evidence()
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        // Warm-up is retained, and ten later lifetimes test whether return ratchets in one process.
        for lifetime in -2..<10 {
            let (owners, loaded, completed) = try await runLifetime(assets: assets, lifetime: lifetime)
            // The async frame callbacks and AppKit wrappers must drain before sampling retired owners.
            let deadline = Date().addingTimeInterval(2)
            repeat {
                try await Task.sleep(for: .milliseconds(50))
                autoreleasepool { }
            } while owners.contains(where: { $0.object != nil }) && Date() < deadline
            try await Task.sleep(for: .milliseconds(100))
            let retained = owners.filter { $0.object != nil }.map(\.name)
            let row = Row(lifetime: lifetime, loadedFootprintBytes: loaded,
                          retiredFootprintBytes: MemoryRow.footprint(), deviceAllocatedBytes: device.currentAllocatedSize,
                          retainedOwners: retained, completedNativeFrames: completed)
            evidence.rows.append(row)
            try encoder.encode(evidence).write(to: output, options: .atomic)
            XCTAssertEqual(retained, [], "Retained owners after lifetime \(lifetime)")
            XCTAssertNotNil(row.retiredFootprintBytes)
        }
    }
    private func runLifetime(assets: InteriorAssets, lifetime: Int) async throws -> ([RetiredProbeOwner], UInt64?, Int) {
        var owners: [RetiredProbeOwner] = []
        var loaded: UInt64?
        var completed = 0
        let renderer = try MetalRenderer()
        renderer.collectsDetailedStats = true
        let fixture = try InteriorFixture(assets: assets)
        owners = [RetiredProbeOwner("renderer", renderer), RetiredProbeOwner("scene", fixture.scene)]
        let view = MTKView(frame: NSRect(x: 0, y: 0, width: 960, height: 540), device: renderer.device)
        view.isPaused = true
        view.enableSetNeedsDisplay = false
        view.autoResizeDrawable = false
        view.drawableSize = CGSize(width: 2560, height: 1440)
        let window = NSWindow(contentRect: view.frame, styleMask: [.titled], backing: .buffered, defer: false)
        window.title = "Atomic — bounded renderer recreation probe"
        window.isReleasedWhenClosed = false
        window.contentView = view
        window.orderFront(nil)
        let driver = RecreationDrawDriver()
        view.delegate = driver
        try renderer.attachTo(view: view)
        renderer.updateDrawableSize(to: view.drawableSize)
        defer {
            driver.onDraw = nil
            view.delegate = nil
            renderer.teardown()
            window.contentView = nil
            window.close()
        }
        owners += [RetiredProbeOwner("view", view), RetiredProbeOwner("window", window)]
        for frame in 0..<8 {
            if frame == 4 { fixture.editForLifecycle(cycle: max(lifetime, 0), renderer: renderer) }
            let done = expectation(description: "recreation frame \(lifetime)/\(frame)")
            var outcome: RenderFrameOutcome?
            driver.onDraw = {
                renderer.render(scene: fixture.scene, cameraOverride: fixture.camera) {
                    outcome = $0
                    done.fulfill()
                }
            }
            view.draw()
            await fulfillment(of: [done], timeout: 15)
            driver.onDraw = nil
            guard outcome == .presented else {
                XCTFail("Native GPU submission failed: \(String(describing: outcome))")
                throw CocoaError(.coderInvalidValue)
            }
            completed += 1
        }
        loaded = MemoryRow.footprint()
        return (owners, loaded, completed)
    }

}

private final class RetiredProbeOwner {
    let name: String
    weak var object: AnyObject?
    init(_ name: String, _ object: AnyObject) { self.name = name; self.object = object }
}

@MainActor
private final class RecreationDrawDriver: NSObject, MTKViewDelegate {
    var onDraw: (() -> Void)?
    func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {}
    func draw(in view: MTKView) { onDraw?() }
}

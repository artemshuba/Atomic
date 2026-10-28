import Metal
import Synchronization
import XCTest
@testable import AtomicBase

final class MetalPresentationObservationTests: XCTestCase {
    private final class Drawable: NSObject, MTLDrawable {
        var handlers: [MTLDrawablePresentedHandler] = []
        var presentedTime: CFTimeInterval = 0
        let drawableID: Int = 19
        func present() {}
        func present(at presentationTime: CFTimeInterval) {}
        func present(afterMinimumDuration duration: CFTimeInterval) {}
        func addPresentedHandler(_ block: @escaping MTLDrawablePresentedHandler) { handlers.append(block) }
        func deliver(time: Double) {
            presentedTime = time
            let pending = handlers
            handlers.removeAll()
            pending.forEach { $0(self) }
        }
    }

    func testDisabledObservationInstallsNoHandler() {
        let drawable = Drawable()
        let observation: MetalPresentationObservation? = nil
        observation?.observe(drawable)
        XCTAssertEqual(drawable.handlers.count, 0)
    }

    func testAdmittedDrawableKeepsOriginalFrameAndSinkAfterReplacement() {
        let first = Mutex<[RenderPresentationSample]>([])
        let second = Mutex<[RenderPresentationSample]>([])
        let drawable = Drawable()
        var observation = MetalPresentationObservation(frameIndex: 41) { sample in
            first.withLock { $0.append(sample) }
        }
        observation.observe(drawable)
        observation = MetalPresentationObservation(frameIndex: 42) { sample in
            second.withLock { $0.append(sample) }
        }
        XCTAssertEqual(drawable.handlers.count, 1)
        drawable.deliver(time: 123.5)
        let received = first.withLock { $0 }
        XCTAssertEqual(received, [RenderPresentationSample(frameIndex: 41, drawableID: 19, rawPresentedTime: 123.5)])
        XCTAssertEqual(second.withLock { $0.count }, 0)
        // The replacement applies only to a newly admitted drawable.
        observation.observe(drawable)
        drawable.deliver(time: 0)
        XCTAssertEqual(second.withLock { $0 }, [RenderPresentationSample(frameIndex: 42, drawableID: 19, rawPresentedTime: 0)])
    }
}

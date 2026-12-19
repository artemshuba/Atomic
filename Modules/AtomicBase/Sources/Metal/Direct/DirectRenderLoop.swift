import Foundation
import QuartzCore
import Synchronization

/// The render thread of a direct view: a run loop that a Metal display link drives.
///
/// The link runs while the view has a frame to draw and is paused otherwise, so a view at rest costs
/// nothing. The thread keeps itself alive until ``stop()``.
final class DirectRenderLoop: NSObject, CAMetalDisplayLinkDelegate, @unchecked Sendable {
    /// Work handed to the thread, and the run loop that takes it once there is one.
    private struct Inbox {
        var runLoop: CFRunLoop?
        var work: [@Sendable () -> Void] = []
    }

    private let driver: DirectFrameDriver
    private let layer: CAMetalLayer
    private let inbox = Mutex(Inbox())

    // Render thread only.
    private var link: CAMetalDisplayLink?
    private var isStopped = false

    init(driver: DirectFrameDriver, layer: CAMetalLayer) {
        self.driver = driver
        self.layer = layer
        super.init()
    }

    /// Starts the thread. Call once.
    func start() {
        driver.wakeHandler = { [weak self] in self?.wake() }
        let thread = Thread { [self] in run() }
        thread.name = "Atomic.DirectView"
        thread.qualityOfService = .userInteractive
        thread.start()
        wake()
    }

    /// Asks the thread to draw if a frame is due. Any thread; returns at once.
    func wake() {
        perform { [weak self] in
            guard let self, driver.wantsFrame else { return }

            link?.isPaused = false
        }
    }

    /// Asks the display for `framesPerSecond`, its highest rate.
    func setFrameRate(_ framesPerSecond: Int) {
        let rate = Float(max(1, framesPerSecond))
        perform { [weak self] in
            self?.link?.preferredFrameRateRange = CAFrameRateRange(minimum: rate / 2, maximum: rate, preferred: rate)
        }
    }

    /// Ends the thread, after the frame it may be encoding. Any thread; returns at once.
    func stop() {
        perform { [self] in
            isStopped = true
            link?.invalidate()
            link = nil
        }
    }

    func metalDisplayLink(_ link: CAMetalDisplayLink, needsUpdate update: CAMetalDisplayLink.Update) {
        let wantsMore = driver.step(into: DirectLayerDrawable(drawable: update.drawable),
                                    presentationTime: update.targetPresentationTimestamp)
        if !wantsMore { link.isPaused = true }
    }

    /// Runs `work` on the thread, in order.
    private func perform(_ work: @escaping @Sendable () -> Void) {
        let runLoop = inbox.withLock { inbox in
            inbox.work.append(work)
            return inbox.runLoop
        }
        guard let runLoop else { return }

        CFRunLoopPerformBlock(runLoop, CFRunLoopMode.defaultMode.rawValue) { [self] in takeWork() }
        CFRunLoopWakeUp(runLoop)
    }

    private func takeWork() {
        let work = inbox.withLock { inbox in
            defer { inbox.work = [] }
            return inbox.work
        }
        work.forEach { $0() }
    }

    private func run() {
        let link = CAMetalDisplayLink(metalLayer: layer)
        link.delegate = self
        link.isPaused = true
        link.add(to: .current, forMode: .default)
        self.link = link
        // Keeps the run loop waiting while the link is paused.
        RunLoop.current.add(Port(), forMode: .default)

        inbox.withLock { $0.runLoop = CFRunLoopGetCurrent() }
        takeWork()
        while !isStopped {
            autoreleasepool { _ = RunLoop.current.run(mode: .default, before: .distantFuture) }
        }
    }
}

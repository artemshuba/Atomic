// atomic-feature: renderer.direct_views

#if os(macOS)
import AppKit
import Metal
import QuartzCore

/// An AppKit view that draws frames given as values (``DirectRenderFrame``) on a render thread of its own.
///
/// Make one with ``MetalRenderer/makeDirectRenderView(setup:source:eventHandler:)`` and ask for frames
/// with ``setNeedsFrame()``. Its ``DirectFrameSource`` then makes each frame on the render thread, at the
/// display's pace, and goes on as long as it says something moves. Once the view has its size the main
/// thread takes no part: frames keep coming while it is busy, and it never waits for them, whether the view
/// is resized, hidden, given other pipelines or closed.
///
/// The view draws while it is in a window that can be seen. Call ``retire()`` when done with it;
/// ``MetalRenderer/teardown()`` ends it too.
///
/// What it draws is the stock forward picture without post-processing: the sun's shadows only, basic and
/// fallback materials, no environment maps and no physical atmosphere. Passes of the host's
/// (``DirectRenderSetup/passes``) may change it on the way to the display.
public final class DirectRenderView: NSView {
    private let metalLayer = CAMetalLayer()
    private let driver: DirectFrameDriver
    private let loop: DirectRenderLoop
    private var occlusionObserver: (any NSObjectProtocol)?

    init(driver: DirectFrameDriver) {
        self.driver = driver
        self.loop = DirectRenderLoop(driver: driver, layer: metalLayer)
        super.init(frame: .zero)

        metalLayer.device = driver.resources.device
        metalLayer.pixelFormat = driver.resources.colorPixelFormat
        metalLayer.framebufferOnly = true
        wantsLayer = true
        layerContentsRedrawPolicy = .never
        loop.start()
    }

    @available(*, unavailable)
    required init?(coder: NSCoder) {
        fatalError("init(coder:) is not supported")
    }

    isolated deinit {
        retire()
    }

    // MARK: - Frames

    /// Asks the source for a frame at the next refresh. Any thread; requests made before it is drawn are one.
    public nonisolated func setNeedsFrame() {
        driver.setNeedsFrame()
    }

    /// Draws the following frames with `renderer`'s settings as they are now: exposure, tone mapping, sun
    /// shadows, fog. The view does not follow later changes by itself.
    public func takeSettings(from renderer: MetalRenderer) {
        driver.updateLook(renderer.directViewLook)
    }

    /// Draws the following frames with `setup`. Its pipelines are built in the background, and frames go on
    /// with the present ones until then.
    ///
    /// - Throws: When the graph of passes cannot run; the view then keeps the setup it has.
    public func use(_ setup: DirectRenderSetup, of renderer: MetalRenderer) throws(DirectPassError) {
        let passKey = try renderer.directViewPassKey(for: setup)
        driver.replacePasses { $0 = passKey }
    }

    /// Ends the view: no frame is submitted from here on, and at most an event already being delivered
    /// still arrives. What the GPU is still drawing is released when it is done. Returns at once; calling
    /// it again does nothing.
    public func retire() {
        if let occlusionObserver { NotificationCenter.default.removeObserver(occlusionObserver) }
        occlusionObserver = nil
        driver.retire()
        loop.stop()
    }

    // MARK: - The surface

    public override func makeBackingLayer() -> CALayer {
        metalLayer
    }

    public override func viewDidMoveToWindow() {
        super.viewDidMoveToWindow()
        if let occlusionObserver { NotificationCenter.default.removeObserver(occlusionObserver) }
        occlusionObserver = window.map { window in
            NotificationCenter.default.addObserver(
                forName: NSWindow.didChangeOcclusionStateNotification, object: window, queue: .main
            ) { [weak self] _ in
                MainActor.assumeIsolated { self?.updateSurface() }
            }
        }
        updateSurface()
    }

    public override func viewDidChangeBackingProperties() {
        super.viewDidChangeBackingProperties()
        updateSurface()
    }

    public override func setFrameSize(_ newSize: NSSize) {
        super.setFrameSize(newSize)
        updateSurface()
    }

    public override func viewDidHide() {
        super.viewDidHide()
        updateSurface()
    }

    public override func viewDidUnhide() {
        super.viewDidUnhide()
        updateSurface()
    }

    /// Hands the render thread the surface as it is now.
    private func updateSurface() {
        let isVisible = window?.occlusionState.contains(.visible) == true && !isHiddenOrHasHiddenAncestor
        let size = convertToBacking(bounds).size
        let width = Int(size.width.rounded(.down))
        let height = Int(size.height.rounded(.down))

        if width > 0, height > 0 {
            metalLayer.contentsScale = window?.backingScaleFactor ?? 1
            metalLayer.drawableSize = CGSize(width: width, height: height)
        }
        if let screen = window?.screen { loop.setFrameRate(screen.maximumFramesPerSecond) }
        driver.updateSurface(width: width, height: height, isVisible: isVisible)
    }
}
#endif

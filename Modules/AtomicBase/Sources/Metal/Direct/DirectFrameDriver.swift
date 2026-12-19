import Foundation
import Metal
import QuartzCore
import Synchronization

/// Takes a direct view's frames from its source to the GPU.
///
/// Other threads only leave values for it, under a short lock: the surface, the look, a request for a
/// frame, newly built passes. ``step(into:presentationTime:)`` runs on the view's render thread and picks
/// up the latest ones. Nothing here waits, for the GPU, for a drawable or for the main thread, and nothing
/// on the main thread has to happen before the next frame.
final class DirectFrameDriver: @unchecked Sendable {
    /// What a frame is drawn for. Any change makes another generation, and a frame made for an older one
    /// is not submitted.
    private struct Surface {
        var generation: UInt64 = 0
        var width = 0
        var height = 0
        /// Whether the view can be seen.
        var isVisible = false
        /// Counts the times the view came into sight: its motion starts anew each time.
        var appearance: UInt64 = 0

        var canDraw: Bool { isVisible && width > 0 && height > 0 }
    }

    /// What other threads leave for the render thread.
    private struct Mailbox {
        var surface = Surface()
        var look: DirectViewLook
        var needsFrame = false
        var isRetired = false
        /// The passes to draw the next frame with: the last generation built.
        var passes: DirectViewPasses?
        /// The last generation asked for; a build of an older one is dropped.
        var requestedPassGeneration: UInt64 = 0
        var passKey: DirectViewPassKey

        /// Whether a frame is due that can be drawn. Without passes it waits for the build, which wakes the loop.
        var wantsFrame: Bool { !isRetired && needsFrame && surface.canDraw && passes != nil }
    }

    /// The passes' building blocks, shared with the renderer.
    struct Resources: @unchecked Sendable {
        let device: MTLDevice
        let queue: MTLCommandQueue
        let library: MTLLibrary
        let cache: MetalResourceCache
        let colorPixelFormat: MTLPixelFormat
    }

    /// Called from any thread when the render loop must look at the view again.
    var wakeHandler: (@Sendable () -> Void)? {
        get { wakeStorage.withLock { $0 } }
        set { wakeStorage.withLock { $0 = newValue } }
    }

    /// Test seam: runs on the render thread after a frame is encoded and before it is submitted.
    var encodedFrameHook: (@Sendable () -> Void)? {
        get { encodedFrameHookStorage.withLock { $0 } }
        set { encodedFrameHookStorage.withLock { $0 = newValue } }
    }

    private let id = UUID()
    let resources: Resources
    private let admission: DirectFrameAdmission
    private let source: DirectFrameSource
    private let eventHandler: (@Sendable (DirectFrameEvent) -> Void)?
    private let completionPolicy: MetalCommandCompletionPolicy
    private let mailbox: Mutex<Mailbox>
    private let wakeStorage = Mutex<(@Sendable () -> Void)?>(nil)
    private let encodedFrameHookStorage = Mutex<(@Sendable () -> Void)?>(nil)

    // Render thread only.
    private var tickIndex: UInt64 = 0
    private var lastFrameID: UInt64 = 0
    /// The presentation time of the last frame asked for; nil when the next one starts its motion anew.
    private var lastPresentationTime: TimeInterval?
    private var lastAppearance: UInt64 = 0

    init(resources: Resources, admission: DirectFrameAdmission, look: DirectViewLook, passKey: DirectViewPassKey,
         completionPolicy: MetalCommandCompletionPolicy = MetalCommandCompletionPolicy(),
         source: @escaping DirectFrameSource, eventHandler: (@Sendable (DirectFrameEvent) -> Void)?) {
        self.resources = resources
        self.admission = admission
        self.source = source
        self.eventHandler = eventHandler
        self.completionPolicy = completionPolicy
        self.mailbox = Mutex(Mailbox(look: look, passKey: passKey))
        replacePasses { _ in }
    }

    // MARK: - From any thread

    /// Frames with the GPU, or being encoded.
    var leaseCount: Int { admission.leaseCount(of: id) }

    /// The generation of the passes the next frame draws with; zero before the first is built.
    var passGeneration: UInt64 { mailbox.withLock { $0.passes?.generation ?? 0 } }

    /// The passes the next frame draws with. Test seam.
    var passes: DirectViewPasses? { mailbox.withLock { $0.passes } }

    /// Asks for a frame. Requests made before it is drawn are one.
    func setNeedsFrame() {
        let isNew = mailbox.withLock { box in
            defer { box.needsFrame = true }
            return !box.needsFrame && !box.isRetired
        }
        if isNew { wake() }
    }

    /// Takes the surface as it is now and asks for a frame of it. A frame being made for the surface as it
    /// was is not submitted.
    func updateSurface(width: Int, height: Int, isVisible: Bool) {
        let changed = mailbox.withLock { box in
            guard !box.isRetired, box.surface.width != width || box.surface.height != height
                || box.surface.isVisible != isVisible else { return false }

            if isVisible, !box.surface.isVisible { box.surface.appearance += 1 }
            box.surface.width = width
            box.surface.height = height
            box.surface.isVisible = isVisible
            box.surface.generation += 1
            box.needsFrame = true
            return true
        }
        guard changed else { return }

        if !isVisible { admission.cancelTurn(of: id) }
        wake()
    }

    /// Draws the following frames with `look`.
    func updateLook(_ look: DirectViewLook) {
        mailbox.withLock { $0.look = look }
        setNeedsFrame()
    }

    /// Builds another generation of passes in the background. Frames go on with the present one until it
    /// is there; a later replacement supersedes this one.
    func replacePasses(_ change: (inout DirectViewPassKey) -> Void) {
        let request: (generation: UInt64, key: DirectViewPassKey)? = mailbox.withLock { box in
            guard !box.isRetired else { return nil }

            change(&box.passKey)
            box.requestedPassGeneration += 1
            return (box.requestedPassGeneration, box.passKey)
        }
        guard let request else { return }

        DispatchQueue.global(qos: .userInitiated).async { [weak self, resources, admission] in
            let result = Result {
                try DirectViewPasses(
                    generation: request.generation, key: request.key, device: resources.device,
                    library: resources.library, resourceCache: resources.cache,
                    colorPixelFormat: resources.colorPixelFormat, frameSlotCount: admission.viewLimit)
            }
            self?.finishBuild(result, generation: request.generation)
        }
    }

    /// Ends the view: no frame is submitted and no event is sent from here on. Frames with the GPU keep
    /// what they use and give their slots back when it is done.
    func retire() {
        let passes: DirectViewPasses? = mailbox.withLock { box in
            defer { box.passes = nil }
            box.isRetired = true
            box.needsFrame = false
            box.surface.generation += 1
            return box.passes
        }
        // Freed outside the lock.
        _ = passes
        admission.cancelTurn(of: id)
        wake()
    }

    private func finishBuild(_ result: Result<DirectViewPasses, any Error>, generation: UInt64) {
        // The passes before are handed out, to be freed outside the lock.
        let (isCurrent, replaced): (Bool, DirectViewPasses?) = mailbox.withLock { box in
            guard !box.isRetired, box.requestedPassGeneration == generation else { return (false, nil) }
            guard case .success(let passes) = result else { return (true, nil) }

            defer {
                box.passes = passes
                box.needsFrame = true
            }
            return (true, box.passes)
        }
        _ = replaced
        guard isCurrent else { return }

        if case .failure(let error) = result {
            send(.failed(RenderFailure(stage: "direct view pipelines", message: "\(error)")))
        }
        wake()
    }

    private func wake() {
        wakeHandler?()
    }

    private func send(_ event: DirectFrameEvent) {
        guard let eventHandler, !mailbox.withLock({ $0.isRetired }) else { return }

        eventHandler(event)
    }

    // MARK: - On the render thread

    /// Whether a frame is due and the surface can show it.
    var wantsFrame: Bool {
        mailbox.withLock { $0.wantsFrame }
    }

    /// Draws the frame due, if there is one, into `drawable`, for the display to show at
    /// `presentationTime`. Returns at once when it cannot, keeping the request. The result tells whether
    /// the render loop should come back at the next refresh.
    func step(into drawable: any DirectDrawable, presentationTime: TimeInterval) -> Bool {
        let box: Mailbox? = mailbox.withLock { box in
            guard box.wantsFrame else { return nil }

            // Taken here, so that a request made while the frame is being made asks for another one.
            box.needsFrame = false
            return box
        }
        guard let box, let passes = box.passes else {
            lastPresentationTime = nil
            return false
        }

        switch drawFrame(box, with: passes, into: drawable, presentationTime: presentationTime) {
        case .submitted(let isAnimating):
            if isAnimating { keepRequest() }
        case .rested:
            break
        case .postponed(let reason):
            keepRequest()
            send(.postponed(reason))
        case .failed(let failure):
            send(.failed(failure))
        }

        let wantsMore = wantsFrame
        // The motion of a view that rests starts anew with its next frame.
        if !wantsMore { lastPresentationTime = nil }
        return wantsMore
    }

    private enum Outcome {
        case submitted(isAnimating: Bool)
        case rested
        case postponed(DirectFramePostponement)
        case failed(RenderFailure)
    }

    private func keepRequest() {
        mailbox.withLock { if !$0.isRetired { $0.needsFrame = true } }
    }

    private func drawFrame(_ box: Mailbox, with passes: DirectViewPasses, into drawable: any DirectDrawable,
                           presentationTime: TimeInterval) -> Outcome {
        let surface = box.surface
        guard drawable.texture.width == surface.width, drawable.texture.height == surface.height else {
            return .postponed(.surfaceChanged)
        }
        // A lease dropped on any path below gives its slot back by itself.
        guard let lease = admission.tryBegin(view: id) else { return .postponed(.busy) }

        let tick = makeTick(for: surface, presentationTime: presentationTime)
        guard let step = source(tick) else {
            lease.abandon()
            return .rested
        }
        if let failure = failure(of: step.frame) {
            lease.abandon()
            return .failed(failure)
        }

        guard let commandBuffer = resources.queue.makeCommandBuffer() else {
            lease.abandon()
            return .postponed(.unavailable)
        }
        commandBuffer.label = "Atomic Direct View"
        guard passes.encode(step.frame, look: box.look, into: drawable.texture, frameSlot: lease.slot,
                            commandBuffer: commandBuffer) else {
            lease.abandon()
            return .postponed(.unavailable)
        }
        encodedFrameHook?()

        // The surface may have changed, or a mesh gone, while the frame was encoded. Nothing is committed yet.
        guard mailbox.withLock({ $0.surface.generation }) == surface.generation else {
            lease.abandon()
            return .postponed(.surfaceChanged)
        }
        if let failure = failure(of: step.frame) {
            lease.abandon()
            return .failed(failure)
        }

        lastFrameID += 1
        let record = DirectFrameRecord(
            frameID: lastFrameID, tickIndex: tick.index, surfaceGeneration: surface.generation,
            passGeneration: passes.generation, width: surface.width, height: surface.height,
            targetPresentationTime: presentationTime)
        submit(commandBuffer, showing: drawable, record: record, lease: lease, passes: passes)
        return .submitted(isAnimating: step.isAnimating)
    }

    private func makeTick(for surface: Surface, presentationTime: TimeInterval) -> DirectFrameTick {
        if surface.appearance != lastAppearance { lastPresentationTime = nil }
        lastAppearance = surface.appearance

        let elapsed = lastPresentationTime.map { max(0, presentationTime - $0) } ?? 0
        let tick = DirectFrameTick(
            index: tickIndex, presentationTime: presentationTime,
            elapsedTime: min(elapsed, DirectFrameTick.maximumElapsedTime), width: surface.width, height: surface.height)
        tickIndex += 1
        lastPresentationTime = presentationTime
        return tick
    }

    private func failure(of frame: DirectRenderFrame) -> RenderFailure? {
        if case .cubemap = frame.environment.background {
            return RenderFailure(stage: "direct frame", message: "Direct views do not draw environment maps yet.")
        }

        return frame.failure(isResident: resources.cache.hasValidBuffers(for:))
    }

    /// Commits the frame. Its slot returns when the GPU is done, whatever becomes of the display or of the
    /// handlers; the passes live until then.
    private func submit(_ commandBuffer: MTLCommandBuffer, showing drawable: any DirectDrawable,
                        record: DirectFrameRecord, lease: DirectFrameLease, passes: DirectViewPasses) {
        lease.submit()
        commandBuffer.addCompletedHandler { [self, completionPolicy] command in
            let failure = completionPolicy.failure(for: command, stage: "direct view")
            withExtendedLifetime(passes) { _ = lease.complete() }
            send(.completed(frameID: record.frameID, failure: failure))
        }
        drawable.present(with: commandBuffer, frameID: record.frameID) { [self] sample in
            send(.presentation(sample))
        }

        // Before the commit, so that a frame's submission is seen before its completion.
        send(.submitted(record))
        commandBuffer.commit()
    }
}

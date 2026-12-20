import AppKit
import Synchronization
import XCTest
@testable import AtomicBase

/// A direct view in a real window (Photon P1b, the prototype's part of gate B): an orbit whose camera the
/// render thread moves, under a stalled main thread, a slow encoder, resizes, new pipelines and a close.
@MainActor
final class DirectRenderViewWindowTests: XCTestCase {
    private static let timeout: TimeInterval = 20
    /// How long a window may take to come on screen before the test is skipped.
    private static let appearanceTimeout: TimeInterval = 3
    private nonisolated static let stall: TimeInterval = 0.2
    /// Under one step of an 8-bit colour, which no eye sees. The display shows no frame of a window at zero.
    private static let unseenAlpha: CGFloat = 0.005

    /// An orbit round the origin, and every camera position it was asked for.
    private final class Orbit: Sendable {
        private struct State {
            var angle: Float = 0
            var positions: [UInt64: Vector3] = [:]
        }

        private static let radiansPerSecond: Float = 1

        private let items: [DirectRenderItem]
        private let state = Mutex(State())

        init(mesh: Mesh) {
            let material = RasterMaterialSnapshot.basic(
                RenderBasicMaterialSnapshot(surface: SurfaceProperties(baseColor: Vector3(0.9, 0.4, 0.2))))
            items = [DirectRenderItem(id: 1, mesh: DirectRenderMesh(mesh), material: material)]
        }

        /// The camera position of tick `index`.
        func position(at index: UInt64) -> Vector3? {
            state.withLock { $0.positions[index] }
        }

        func step(_ tick: DirectFrameTick) -> DirectFrameStep? {
            let angle = state.withLock { state in
                state.angle += Float(tick.elapsedTime) * Self.radiansPerSecond
                state.positions[tick.index] = Vector3(sin(state.angle) * 4, 0, cos(state.angle) * 4)
                return state.angle
            }
            let camera = DirectRenderCamera(
                worldMatrix: .rotationY(angle) * .translation(Vector3(0, 0, 4)),
                projection: CameraProjection(fieldOfViewYDegrees: 60))
            let environment = SceneEnvironment(ambientLight: .color(Vector3(0.6, 0.6, 0.6)))
            return DirectFrameStep(frame: DirectRenderFrame(camera: camera, items: items, environment: environment),
                                   isAnimating: true)
        }
    }

    private struct Rig {
        let window: NSWindow
        let view: DirectRenderView
        let driver: DirectFrameDriver
        let orbit: Orbit
        let log: DirectFrameEventLog
    }

    // MARK: Helpers

    private func openWindow(on renderer: MetalRenderer, admission: DirectFrameAdmission? = nil, x: CGFloat = 80,
                            ticket: inout ResourcePreparationTicket?) async throws -> Rig {
        let mesh = Primitives.cube(size: 1)
        let preparation = renderer.prepareResources(for: ResourcePreparationRequest(meshes: [mesh]), priority: .high)
        ticket = preparation
        try await preparation.value
        let orbit = Orbit(mesh: mesh)
        let log = DirectFrameEventLog()
        let driver = try renderer.makeDirectFrameDriver(setup: DirectRenderSetup(), admission: admission,
                                                        source: { orbit.step($0) }, eventHandler: { log.record($0) })
        let view = DirectRenderView(driver: driver)
        let window = NSWindow(contentRect: NSRect(x: x, y: 80, width: 360, height: 240),
                              styleMask: [.titled, .resizable], backing: .buffered, defer: false)
        window.isReleasedWhenClosed = false
        window.contentView = view
        addTeardownBlock { @MainActor in
            view.retire()
            window.close()
        }

        try await show(window)
        return Rig(window: window, view: view, driver: driver, orbit: orbit, log: log)
    }

    /// Puts the window on screen, unseen; skips the test on a Mac whose display shows nothing.
    ///
    /// The window is all but clear and lets the mouse through: whoever works at the Mac neither sees it nor loses a
    /// click to it. It still floats, since the display shows no frame of a window that others cover.
    private func show(_ window: NSWindow) async throws {
        NSApplication.shared.setActivationPolicy(.accessory)
        window.alphaValue = Self.unseenAlpha
        window.ignoresMouseEvents = true
        window.level = .floating
        window.orderFrontRegardless()

        let deadline = Date(timeIntervalSinceNow: Self.appearanceTimeout)
        while !window.occlusionState.contains(.visible) {
            guard Date() < deadline else { throw XCTSkip("no display shows the window") }
            try await runEventLoop(for: .milliseconds(10))
        }
    }

    /// Lets `duration` pass as an app's event loop does: a window hears that it can be seen only from the
    /// events, which XCTest does not take.
    private func runEventLoop(for duration: Duration) async throws {
        let app = NSApplication.shared
        while let event = app.nextEvent(matching: .any, until: .distantPast, inMode: .default, dequeue: true) {
            app.sendEvent(event)
        }
        try await Task.sleep(for: duration)
    }

    private func wait(_ what: String, until condition: () -> Bool) async throws {
        let deadline = Date(timeIntervalSinceNow: Self.timeout)
        while !condition() {
            guard Date() < deadline else { return XCTFail("timed out waiting for \(what)") }
            try await runEventLoop(for: .milliseconds(5))
        }
    }

    /// Retires the view and waits for its last frames.
    ///
    /// A renderer torn down while a view encodes takes the meshes from under that frame. The frame is dropped
    /// before its commit, but Metal's validation sees an encoder that binds and draws nothing.
    private func end(_ rig: Rig) async throws {
        rig.view.retire()
        try await wait("the last frames") { rig.driver.leaseCount == 0 }
    }

    /// Holds the main thread as a busy interface would and returns when it did.
    private func stallMainThread(for seconds: TimeInterval = stall) -> ClosedRange<TimeInterval> {
        let start = ProcessInfo.processInfo.systemUptime
        Thread.sleep(forTimeInterval: seconds)
        return start...ProcessInfo.processInfo.systemUptime
    }

    /// The longest the main actor went without a turn while `duration` passed.
    private func longestMainThreadGap(during duration: TimeInterval) async throws -> TimeInterval {
        let end = ProcessInfo.processInfo.systemUptime + duration
        var last = ProcessInfo.processInfo.systemUptime
        var longest: TimeInterval = 0
        while last < end {
            try await runEventLoop(for: .milliseconds(2))
            let now = ProcessInfo.processInfo.systemUptime
            longest = max(longest, now - last)
            last = now
        }
        return longest
    }

    // MARK: Tests

    func testTheOrbitGoesOnWhileTheMainThreadIsStalled() async throws {
        let renderer = try MetalRenderer()
        defer { renderer.teardown() }
        var ticket: ResourcePreparationTicket?
        let rig = try await openWindow(on: renderer, ticket: &ticket)
        try await wait("a running orbit") { rig.log.completed.count > 10 }

        let stalled = stallMainThread()
        let during = rig.log.entries.filter { stalled.contains($0.time) }

        let records: [DirectFrameRecord] = during.compactMap {
            if case .submitted(let record) = $0.event { record } else { nil }
        }
        let completions = during.filter { if case .completed = $0.event { true } else { false } }
        let positions = records.compactMap { rig.orbit.position(at: $0.tickIndex) }
        // More than every frame the view may have in flight and every drawable of its layer: nothing already
        // under way can account for them.
        let buffered = 2 + 3
        XCTAssertGreaterThan(records.count, buffered, "new frames were submitted")
        XCTAssertGreaterThan(completions.count, buffered, "and their slots came back")
        XCTAssertEqual(positions.count, records.count)
        XCTAssertTrue(zip(positions, positions.dropFirst()).allSatisfy { $0 != $1 }, "each with a new camera")
        XCTAssertTrue(rig.log.entries.allSatisfy { !$0.isOnMainThread })

        // Display is another observation, judged by Metal's own times.
        let last = try XCTUnwrap(records.last).frameID
        try await wait("the display's reports") { rig.log.presentations.contains { $0.frameIndex >= last } }
        let ids = Set(records.map(\.frameID))
        let shown = rig.log.presentations.filter { ids.contains($0.frameIndex) }
        let times = shown.compactMap(\.presentedTimeSeconds).sorted()
        let longestGap = zip(times, times.dropFirst()).map { $1 - $0 }.max() ?? 0
        print("direct view under a \(Self.stall) s main-thread stall: submitted \(records.count), completed "
              + "\(completions.count), shown \(times.count) of \(shown.count) reported, longest display gap "
              + String(format: "%.1f ms", longestGap * 1000))
        XCTAssertFalse(shown.isEmpty, "no presentation evidence")
        try await end(rig)
        withExtendedLifetime(ticket) {}
    }

    func testASlowEncoderAndFullSlotsLeaveTheMainThreadFree() async throws {
        let renderer = try MetalRenderer()
        defer { renderer.teardown() }
        var tickets: [ResourcePreparationTicket?] = [nil, nil]
        let admission = DirectFrameAdmission(viewLimit: 2, capacity: 2)
        let slow = try await openWindow(on: renderer, admission: admission, ticket: &tickets[0])
        let other = try await openWindow(on: renderer, admission: admission, x: 480, ticket: &tickets[1])
        try await wait("both orbits") { slow.log.submitted.count > 5 && other.log.submitted.count > 5 }

        slow.driver.encodedFrameHook = { Thread.sleep(forTimeInterval: Self.stall) }
        let before = (slow.log.submitted.count, other.log.submitted.count)
        // In the meantime the interface does all it can to the slow view.
        try slow.view.use(DirectRenderSetup(sampleCount: 1), of: renderer)
        slow.view.takeSettings(from: renderer)
        slow.window.setContentSize(NSSize(width: 400, height: 260))
        let gap = try await longestMainThreadGap(during: 1.5)
        slow.driver.encodedFrameHook = nil

        XCTAssertLessThan(gap, Self.stall / 2, "the main thread waited for a frame")
        XCTAssertGreaterThan(slow.log.submitted.count, before.0 + 2, "the slow view goes on")
        XCTAssertGreaterThan(other.log.submitted.count, before.1 + 10, "and does not slow the other")
        try await end(slow)
        try await end(other)
        withExtendedLifetime(tickets) {}
    }

    func testResizeNewPipelinesHidingAndClosingInAnyOrder() async throws {
        let renderer = try MetalRenderer()
        defer { renderer.teardown() }
        var ticket: ResourcePreparationTicket?
        let rig = try await openWindow(on: renderer, ticket: &ticket)
        try await wait("a running orbit") { rig.log.submitted.count > 5 }

        for cycle in 0..<12 {
            rig.window.setContentSize(NSSize(width: 300 + 20 * cycle, height: 220 + 10 * cycle))
            try rig.view.use(DirectRenderSetup(sampleCount: cycle.isMultiple(of: 2) ? 1 : 4), of: renderer)
            try await runEventLoop(for: .milliseconds(30))
        }
        let size = rig.view.convertToBacking(rig.view.bounds).size
        try await wait("a frame of the last size") {
            rig.log.submitted.last.map { $0.width == Int(size.width) && $0.height == Int(size.height) } ?? false
        }

        rig.view.isHidden = true
        try await wait("the frames under way") { rig.driver.leaseCount == 0 && !rig.driver.wantsFrame }
        let hidden = rig.log.submitted.count
        try await Task.sleep(for: .milliseconds(150))
        XCTAssertLessThanOrEqual(rig.log.submitted.count, hidden + 1, "a hidden view does not draw")
        rig.view.isHidden = false
        try await wait("the orbit again") { rig.log.submitted.count > hidden + 5 }

        try await end(rig)
        let atEnd = rig.log.entries.count
        try await Task.sleep(for: .milliseconds(150))
        XCTAssertEqual(rig.log.entries.count, atEnd, "nothing after the end")
        XCTAssertTrue(rig.log.completed.allSatisfy { $0.failure == nil })
        XCTAssertTrue(rig.log.failures.isEmpty)
        withExtendedLifetime(ticket) {}
    }

    func testAViewThatRestsDrawsNothingAndADroppedOneGoesAway() async throws {
        let renderer = try MetalRenderer()
        defer { renderer.teardown() }
        let count = Mutex(0)
        var view: DirectRenderView? = try renderer.makeDirectRenderView(source: { _ in
            count.withLock { $0 += 1 }
            return DirectFrameStep(frame: DirectRenderFrame(
                camera: DirectRenderCamera(worldMatrix: .identity()), items: []))
        })
        let window = NSWindow(contentRect: NSRect(x: 80, y: 80, width: 200, height: 160), styleMask: [.titled],
                              backing: .buffered, defer: false)
        window.isReleasedWhenClosed = false
        window.contentView = view
        defer { window.close() }
        try await show(window)

        try await wait("the first frame") { count.withLock { $0 } > 0 }
        try await Task.sleep(for: .milliseconds(200))
        let atRest = count.withLock { $0 }
        try await Task.sleep(for: .milliseconds(300))
        XCTAssertEqual(count.withLock { $0 }, atRest, "a view at rest asks for nothing")
        view?.setNeedsFrame()
        try await wait("the requested frame") { count.withLock { $0 } == atRest + 1 }

        weak let gone = view
        window.contentView = nil
        view = nil
        try await wait("the view's release") { gone == nil }
    }
}

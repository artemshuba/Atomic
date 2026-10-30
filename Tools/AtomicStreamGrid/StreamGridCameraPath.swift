import AtomicBase
import Foundation

/// A leg of ``StreamGridCameraPath``.
package enum StreamGridLeg: String, CaseIterable, Sendable, Codable {
    /// Straight run along one row band, attaching cells ahead and releasing cells behind.
    case outbound
    /// Half-circle onto the neighbouring row band.
    case uTurn
    /// Straight run back over the cells the outbound leg released.
    case returnRun
    /// Teleport to the far corner and hold.
    case teleportAway
    /// Teleport back to where the return run ended and hold.
    case teleportBack
}

/// One pose on the path.
package struct StreamGridCameraSample: Sendable, Equatable {
    package let tick: Int
    package let leg: StreamGridLeg
    /// Ground point the streaming driver loads around (`y == 0`).
    package let focus: Vector3
    /// Unit horizontal direction of travel.
    package let heading: Vector3
    /// Camera position: straight above ``focus``.
    package let position: Vector3
    /// Camera up vector; travel runs left to right across the screen's wide axis.
    package let up: Vector3
    /// True on the first tick of a teleport leg: the pose jumps instead of moving continuously.
    package let isTeleport: Bool
}

/// The deterministic path of the streaming referee: a straight run, a U-turn back over the released
/// cells, a teleport away to the far corner, and a teleport back.
///
/// The path moves a ground ``StreamGridCameraSample/focus`` that drives cell loading. The camera
/// surveys it from straight above, high enough that the whole load radius is inside the view
/// (``surveyHeight``): every attached cell is drawn on the frame it attaches, so first-use costs land
/// on that frame and per-tick counter assertions are exact. The path is a pure function of the
/// configuration and the tick, so headless tests and the native window see the same poses; ticks
/// past ``tickCount`` wrap, which loops long captures.
package struct StreamGridCameraPath: Sendable {
    /// Vertical field of view of the survey camera, in degrees.
    package static let fieldOfView: Float = 70

    package let configuration: StreamGridConfiguration
    private let legs: [(leg: StreamGridLeg, ticks: Int)]

    package init(configuration: StreamGridConfiguration) {
        self.configuration = configuration
        let ticks = configuration.legTicks
        legs = [(.outbound, ticks.run), (.uTurn, ticks.turn), (.returnRun, ticks.run),
                (.teleportAway, ticks.away), (.teleportBack, ticks.back)]
    }

    /// Camera height above the focus: the narrow (vertical) half-extent of the view at ground level
    /// covers the load radius with a 10% margin.
    package var surveyHeight: Float {
        configuration.loadRadius * 1.1 / tan(Self.fieldOfView * .pi / 360)
    }

    /// Ticks in one pass of the path.
    package var tickCount: Int { legs.reduce(0) { $0 + $1.ticks } }

    /// Tick range of `leg` within one pass.
    package func ticks(of leg: StreamGridLeg) -> Range<Int> {
        var start = 0
        for entry in legs {
            if entry.leg == leg { return start..<(start + entry.ticks) }
            start += entry.ticks
        }
        return 0..<0
    }

    package func leg(at tick: Int) -> StreamGridLeg {
        let wrapped = wrap(tick)
        return legs.first { ticks(of: $0.leg).contains(wrapped) }?.leg ?? .outbound
    }

    // Row-band geometry: the outbound run follows the centre of row `rows/2 - 1`, the return run the
    // centre of the next row, between the centres of columns 1 and `columns - 2`.
    private var size: Float { configuration.cellSize }
    private var outboundZ: Float { (Float(configuration.rows / 2 - 1) + 0.5) * size }
    private var returnZ: Float { outboundZ + size }
    private var startX: Float { 1.5 * size }
    private var endX: Float { (Float(configuration.columns) - 1.5) * size }
    /// Far corner the away leg teleports to: the centre of the first row's second-to-last cell, so
    /// its load ring holds only cells no earlier leg loaded (true for ``StreamGridConfiguration/full``
    /// and ``StreamGridConfiguration/reduced``; the referee test asserts it).
    package var awayFocus: Vector3 { Vector3(endX, 0, 0.5 * size) }
    /// Where the return run ends and the back leg teleports to.
    package var returnEndFocus: Vector3 { Vector3(startX, 0, returnZ) }

    package func sample(at tick: Int) -> StreamGridCameraSample {
        let wrapped = wrap(tick)
        let leg = leg(at: wrapped)
        let range = ticks(of: leg)
        let local = wrapped - range.lowerBound
        let progress = range.count > 1 ? Float(local) / Float(range.count - 1) : 0
        let focus: Vector3
        let heading: Vector3
        switch leg {
        case .outbound:
            focus = Vector3(startX + (endX - startX) * progress, 0, outboundZ)
            heading = Vector3(1, 0, 0)
        case .uTurn:
            let radius = (returnZ - outboundZ) * 0.5
            // Interior samples only: the runs own the turn's end points.
            let angle = -Float.pi / 2 + Float.pi * (Float(local) + 1) / Float(range.count + 1)
            focus = Vector3(endX + radius * cos(angle), 0, outboundZ + radius + radius * sin(angle))
            heading = Vector3(-sin(angle), 0, cos(angle))
        case .returnRun:
            focus = Vector3(endX + (startX - endX) * progress, 0, returnZ)
            heading = Vector3(-1, 0, 0)
        case .teleportAway:
            focus = awayFocus
            heading = Vector3(-1, 0, 0)
        case .teleportBack:
            focus = returnEndFocus
            heading = Vector3(-1, 0, 0)
        }
        return StreamGridCameraSample(
            tick: wrapped, leg: leg, focus: focus, heading: heading,
            position: focus + Vector3(0, surveyHeight, 0),
            up: Vector3(heading.z, 0, -heading.x),
            isTeleport: (leg == .teleportAway || leg == .teleportBack) && local == 0)
    }

    /// Places `camera` at the sample's survey pose.
    @MainActor
    package func apply(_ sample: StreamGridCameraSample, to camera: Node) {
        camera.position = sample.position
        camera.lookAt(target: sample.focus, up: sample.up)
    }

    private func wrap(_ tick: Int) -> Int {
        let count = tickCount
        return ((tick % count) + count) % count
    }
}

import Foundation
import simd

/// Builds constant-size screen-space triangle geometry for a ``HandleSet`` in the renderer's
/// `GPUViewportIconVertex` NDC + color format (the same buffer/pipeline the projected-quad and
/// screen-line overlays use).
///
/// Pure and CPU-only: each handle projects to a pixel center via ``ScreenSpaceProjector`` and expands
/// into filled triangles sized in **pixels** (so the marker holds a constant on-screen size regardless
/// of camera distance). Handles whose anchor is behind the near plane project to `nil` and are skipped.
/// Kept separate from the draw pass so shape emission and screen-sizing are unit-testable without Metal.
enum HandleOverlayGeometry {
    /// Emits the NDC + color triangle vertices for every visible handle in `handles`, in draw order
    /// (earlier handles first, later handles composite on top — matching the pick "topmost wins" rule).
    static func makeVertices(
        handles: HandleSet,
        projector: ScreenSpaceProjector,
        drawableSize: SIMD2<Float>
    ) -> [GPUViewportIconVertex] {
        guard handles.isActive, drawableSize.x > 0, drawableSize.y > 0 else { return [] }

        var vertices: [GPUViewportIconVertex] = []
        vertices.reserveCapacity(handles.handles.count * 48)

        for handle in handles.handles {
            guard let projected = projector.project(handle.worldPosition) else { continue }
            let center = SIMD2<Float>(projected.x, projected.y)
            let renderColor = handles.renderColor(for: handle)
            // RGB carries the hover/active brightening policy; the alpha channel is the per-handle
            // opacity (orthogonal to brightening). `Handle.defaultAlpha` reproduces the previously
            // hardcoded overlay alpha, so a handle built without an explicit alpha is byte-identical.
            let color = SIMD4<Float>(renderColor.x, renderColor.y, renderColor.z, handle.alpha)
            if let halo = handles.halo {
                appendHalo(halo, under: handle.shape, center: center, sizeInPixels: handle.screenSize,
                           opacity: handle.alpha, projector: projector, anchor: handle.worldPosition,
                           drawableSize: drawableSize, vertices: &vertices)
            }
            appendShape(
                handle.shape,
                center: center,
                sizeInPixels: handle.screenSize,
                color: color,
                projector: projector,
                anchor: handle.worldPosition,
                drawableSize: drawableSize,
                vertices: &vertices
            )
        }

        return vertices
    }

    private static func appendShape(
        _ shape: HandleShape,
        center: SIMD2<Float>,
        sizeInPixels: Float,
        color: SIMD4<Float>,
        projector: ScreenSpaceProjector,
        anchor: Vector3,
        drawableSize: SIMD2<Float>,
        vertices: inout [GPUViewportIconVertex]
    ) {
        let half = max(2, sizeInPixels * 0.5)
        switch shape {
        case .dot:
            appendDisc(center: center, radius: half, color: color, drawableSize: drawableSize, vertices: &vertices)
        case .ring:
            appendRing(
                center: center,
                outerRadius: half,
                innerRadius: max(1, half * 0.6),
                color: color,
                drawableSize: drawableSize,
                vertices: &vertices
            )
        case .axisArrow(let axis):
            appendAxisArrow(
                center: center,
                sizeInPixels: sizeInPixels,
                axis: axis,
                color: color,
                projector: projector,
                anchor: anchor,
                drawableSize: drawableSize,
                vertices: &vertices
            )
        case .stretchArrow(let axis, let amount):
            appendStretchArrow(
                center: center,
                sizeInPixels: half * 2,
                axis: axis,
                amount: amount,
                color: color,
                projector: projector,
                anchor: anchor,
                drawableSize: drawableSize,
                vertices: &vertices
            )
        case .turnArrow(let pivot, let axis, let amount):
            appendTurnArrow(
                center: center,
                radius: half,
                pivot: pivot,
                axis: axis,
                amount: amount,
                color: color,
                projector: projector,
                anchor: anchor,
                drawableSize: drawableSize,
                vertices: &vertices
            )
        case .planeQuad(let normal):
            appendPlaneQuad(
                center: center,
                sizeInPixels: sizeInPixels,
                normal: normal,
                color: color,
                projector: projector,
                anchor: anchor,
                drawableSize: drawableSize,
                vertices: &vertices
            )
        }
    }

    /// `halo` under a dot, a ring or the arrows a dot or a ring stretches into: two bands past its edges, the outer
    /// one half as dark, so the rim fades out. An arrow's bands lie under the whole of it, its own fill on top.
    /// An axis arrow or a plane quad gets none. `opacity` is the handle's own, so a faint handle casts a faint rim.
    private static func appendHalo(
        _ halo: HandleHalo,
        under shape: HandleShape,
        center: SIMD2<Float>,
        sizeInPixels: Float,
        opacity: Float,
        projector: ScreenSpaceProjector,
        anchor: Vector3,
        drawableSize: SIMD2<Float>,
        vertices: inout [GPUViewportIconVertex]
    ) {
        guard halo.width > 0, halo.alpha > 0 else { return }

        let half = max(2, sizeInPixels * 0.5)
        let inner = SIMD4<Float>(halo.color.x, halo.color.y, halo.color.z, halo.alpha * opacity)
        let outer = SIMD4<Float>(halo.color.x, halo.color.y, halo.color.z, halo.alpha * opacity * 0.5)
        let step = halo.width * 0.5
        switch shape {
        case .dot:
            appendRing(center: center, outerRadius: half + halo.width, innerRadius: half + step, color: outer,
                       drawableSize: drawableSize, vertices: &vertices)
            appendRing(center: center, outerRadius: half + step, innerRadius: half, color: inner,
                       drawableSize: drawableSize, vertices: &vertices)
        case .ring:
            let hole = max(1, half * 0.6)
            appendRing(center: center, outerRadius: half + halo.width, innerRadius: half + step, color: outer,
                       drawableSize: drawableSize, vertices: &vertices)
            appendRing(center: center, outerRadius: half + step, innerRadius: half, color: inner,
                       drawableSize: drawableSize, vertices: &vertices)
            appendRing(center: center, outerRadius: hole, innerRadius: max(0, hole - step), color: inner,
                       drawableSize: drawableSize, vertices: &vertices)
            appendRing(center: center, outerRadius: max(0, hole - step), innerRadius: max(0, hole - halo.width),
                       color: outer, drawableSize: drawableSize, vertices: &vertices)
        case .stretchArrow(let axis, let amount):
            for (grow, color) in [(halo.width, outer), (step, inner)] {
                appendStretchArrow(center: center, sizeInPixels: half * 2, axis: axis, amount: amount, color: color,
                                   projector: projector, anchor: anchor, drawableSize: drawableSize,
                                   vertices: &vertices, grow: grow)
            }
        case .turnArrow(let pivot, let axis, let amount):
            for (grow, color) in [(halo.width, outer), (step, inner)] {
                appendTurnArrow(center: center, radius: half, pivot: pivot, axis: axis, amount: amount, color: color,
                                projector: projector, anchor: anchor, drawableSize: drawableSize,
                                vertices: &vertices, grow: grow)
            }
        case .axisArrow, .planeQuad:
            break
        }
    }

    /// A filled disc (triangle fan) centered at `center` with pixel `radius`.
    static func appendDisc(
        center: SIMD2<Float>,
        radius: Float,
        color: SIMD4<Float>,
        segments: Int = 24,
        drawableSize: SIMD2<Float>,
        vertices: inout [GPUViewportIconVertex]
    ) {
        guard segments >= 3, radius > 0 else { return }
        for index in 0..<segments {
            let a0 = Float(index) / Float(segments) * .pi * 2
            let a1 = Float(index + 1) / Float(segments) * .pi * 2
            let p0 = center + SIMD2<Float>(cos(a0), sin(a0)) * radius
            let p1 = center + SIMD2<Float>(cos(a1), sin(a1)) * radius
            appendTriangle(center, p0, p1, color: color, drawableSize: drawableSize, vertices: &vertices)
        }
    }

    /// A filled ring (annulus) between `innerRadius` and `outerRadius`.
    static func appendRing(
        center: SIMD2<Float>,
        outerRadius: Float,
        innerRadius: Float,
        color: SIMD4<Float>,
        segments: Int = 28,
        drawableSize: SIMD2<Float>,
        vertices: inout [GPUViewportIconVertex]
    ) {
        guard segments >= 3, outerRadius > innerRadius, innerRadius >= 0 else { return }
        for index in 0..<segments {
            let a0 = Float(index) / Float(segments) * .pi * 2
            let a1 = Float(index + 1) / Float(segments) * .pi * 2
            let dir0 = SIMD2<Float>(cos(a0), sin(a0))
            let dir1 = SIMD2<Float>(cos(a1), sin(a1))
            let outer0 = center + dir0 * outerRadius
            let outer1 = center + dir1 * outerRadius
            let inner0 = center + dir0 * innerRadius
            let inner1 = center + dir1 * innerRadius
            appendTriangle(inner0, outer0, outer1, color: color, drawableSize: drawableSize, vertices: &vertices)
            appendTriangle(inner0, outer1, inner1, color: color, drawableSize: drawableSize, vertices: &vertices)
        }
    }

    /// A stem-plus-arrowhead pointing along the on-screen projection of `axis`, sized in pixels.
    private static func appendAxisArrow(
        center: SIMD2<Float>,
        sizeInPixels: Float,
        axis: Vector3,
        color: SIMD4<Float>,
        projector: ScreenSpaceProjector,
        anchor: Vector3,
        drawableSize: SIMD2<Float>,
        vertices: inout [GPUViewportIconVertex]
    ) {
        let direction = screenDirection(of: axis, at: anchor, center: center, projector: projector)
        let length = max(6, sizeInPixels)
        let thickness = max(1.5, sizeInPixels * 0.12)
        let perpendicular = SIMD2<Float>(-direction.y, direction.x)
        let tip = center + direction * length
        let headLength = length * 0.35
        let headWidth = max(3, sizeInPixels * 0.28)
        let stemEnd = tip - direction * headLength

        // Stem as a thin quad.
        let offset = perpendicular * (thickness * 0.5)
        appendQuad(
            center - offset,
            center + offset,
            stemEnd + offset,
            stemEnd - offset,
            color: color,
            drawableSize: drawableSize,
            vertices: &vertices
        )
        // Arrowhead triangle.
        appendTriangle(
            tip,
            stemEnd + perpendicular * headWidth,
            stemEnd - perpendicular * headWidth,
            color: color,
            drawableSize: drawableSize,
            vertices: &vertices
        )
    }

    /// How much of an axis must lie across the view, not along it, for an arrow along it to show, and to show whole.
    private static let leastAcross: Float = 0.12
    private static let wholeAcross: Float = 0.4

    /// A disc stretched into an arrow along the on-screen projection of `axis`.
    private static func appendStretchArrow(
        center: SIMD2<Float>,
        sizeInPixels: Float,
        axis: Vector3,
        amount: Float,
        color: SIMD4<Float>,
        projector: ScreenSpaceProjector,
        anchor: Vector3,
        drawableSize: SIMD2<Float>,
        vertices: inout [GPUViewportIconVertex],
        grow: Float = 0
    ) {
        let across = share(of: axis, acrossViewAt: anchor, center: center, projector: projector)
        let shown = min(max((across - leastAcross) / (wholeAcross - leastAcross), 0), 1)
        let direction = screenDirection(of: axis, at: anchor, center: center, projector: projector)
        let perpendicular = SIMD2<Float>(-direction.y, direction.x)
        let edge = grown(StretchArrowOutline(amount: amount * shown).upperEdge, by: grow / sizeInPixels)
        for (first, second) in zip(edge, edge.dropFirst()) {
            let along0 = center + direction * (first.x * sizeInPixels)
            let along1 = center + direction * (second.x * sizeInPixels)
            let off0 = perpendicular * (first.y * sizeInPixels), off1 = perpendicular * (second.y * sizeInPixels)
            appendQuad(along0 - off0, along0 + off0, along1 + off1, along1 - off1,
                       color: color, drawableSize: drawableSize, vertices: &vertices)
        }
    }

    /// `edge`, the upper edge of a shape mirrored about its axis from its tail to its tip, grown `distance` all round:
    /// its sides raised, its tail pushed back and its tip, as sharp as it was, pushed on.
    private static func grown(_ edge: [SIMD2<Float>], by distance: Float) -> [SIMD2<Float>] {
        guard distance > 0, edge.count > 1, let first = edge.first, let last = edge.last else { return edge }

        let toTip = last - edge[edge.count - 2]
        let slope = min(simd_length(toTip) / max(abs(toTip.y), 1e-3), maximumHeadSlope)
        return [SIMD2(first.x - distance, 0)] + edge.map { SIMD2($0.x, $0.y + distance) }
            + [SIMD2(last.x + distance * slope, 0)]
    }

    /// How long a turn arrow's arc is either side of its middle, its shaft's half width, its heads' length and half
    /// width, and the ring's it opens from, of the ring's outer radius.
    private static let turnArcReach: Float = 1.25
    private static let turnShaftHalfWidth: Float = 0.36
    private static let turnHeadLength: Float = 0.95
    private static let turnHeadHalfWidth: Float = 0.85
    private static let turnRingRadius: Float = 0.8
    private static let turnRingHalfWidth: Float = 0.2
    /// How far round a turn arrow's arc goes either way, radians: bent enough to be seen as one however wide the circle
    /// the handle goes round. And how many pieces it is drawn in.
    private static let turnAngle: Float = 0.9
    private static let turnPieceCount = 32
    /// How far, at most, a grown arrow head reaches past its tip, in what it is grown by: so a head only starting
    /// to open casts no long spike.
    private static let maximumHeadSlope: Float = 4

    /// A ring opened into an arc, with a head at each end, along the circle the handle goes round.
    private static func appendTurnArrow(
        center: SIMD2<Float>,
        radius: Float,
        pivot: Vector3,
        axis: Vector3,
        amount: Float,
        color: SIMD4<Float>,
        projector: ScreenSpaceProjector,
        anchor: Vector3,
        drawableSize: SIMD2<Float>,
        vertices: inout [GPUViewportIconVertex],
        grow: Float = 0
    ) {
        let amount = min(max(amount, 0), 1)
        let arc = turnArc(reach: radius * turnArcReach, pivot: pivot, axis: axis, anchor: anchor, projector: projector)
        guard amount > 0, let arc else {
            appendRing(center: center, outerRadius: radius + grow, innerRadius: max(0, max(1, radius * 0.6) - grow),
                       color: color, drawableSize: drawableSize, vertices: &vertices)
            return
        }

        // The ring is cut across from where it bulges, so that each half swings out to its own end of the arc.
        let chord = simd_normalize(arc[arc.count - 1] - arc[0])
        let bulge = arc[arc.count / 2] - (arc[0] + arc[arc.count - 1]) / 2
        let normal = SIMD2<Float>(-chord.y, chord.x)
        let outward = simd_dot(bulge, normal) >= 0 ? normal : -normal
        let line = arc.enumerated().map { index, point in
            let angle = (Float(index) / Float(arc.count - 1) * 2 - 1) * .pi
            let ring = center + (outward * cos(angle) + chord * sin(angle)) * (radius * turnRingRadius)
            return ring + (point - ring) * amount
        }
        let halfWidth = radius * (turnRingHalfWidth + (turnShaftHalfWidth - turnRingHalfWidth) * amount) + grow
        appendLine(line, halfWidth: halfWidth, color: color, drawableSize: drawableSize, vertices: &vertices)
        // A grown head stands `grow` clear of the head's sides; its tip, as sharp, reaches twice as far.
        let headLength = radius * turnHeadLength * amount, headHalfWidth = radius * turnHeadHalfWidth * amount
        let slope = min((headLength * headLength + headHalfWidth * headHalfWidth).squareRoot()
            / max(headHalfWidth, 1e-3), maximumHeadSlope)
        for (end, before) in [(line[0], line[1]), (line[line.count - 1], line[line.count - 2])] {
            let direction = simd_normalize(end - before)
            let base = end - direction * grow
            let side = SIMD2<Float>(-direction.y, direction.x) * (headHalfWidth + grow * (1 + slope))
            appendTriangle(end + direction * (headLength + grow * slope), base + side, base - side,
                           color: color, drawableSize: drawableSize, vertices: &vertices)
        }
    }

    /// The arc, on screen, of a circle that touches the one through `anchor` round `axis` through `pivot` there, `reach`
    /// pixels either way; nil for one that can't be seen.
    private static func turnArc(
        reach: Float,
        pivot: Vector3,
        axis: Vector3,
        anchor: Vector3,
        projector: ScreenSpaceProjector
    ) -> [SIMD2<Float>]? {
        let axis = axis.normalized()
        let arm = anchor - pivot
        let along = axis * Vector3.dot(arm, axis)
        let across = arm - along
        guard across.length() > 1e-4 else { return nil }

        let outward = across.normalized(), aside = Vector3.cross(axis, outward)
        func point(_ offset: Vector3) -> SIMD2<Float>? {
            projector.project(anchor + offset).map { SIMD2($0.x, $0.y) }
        }

        let step: Float = 0.01
        guard let before = point(aside * -step), let after = point(aside * step) else { return nil }
        let pixelsPerUnit = simd_length(after - before) / (2 * step)
        guard pixelsPerUnit > 1e-3 else { return nil }
        let circleRadius = min(reach / (turnAngle * pixelsPerUnit), across.length())
        let points = (0...turnPieceCount).compactMap { piece in
            let angle = (Float(piece) / Float(turnPieceCount) * 2 - 1) * turnAngle
            return point((outward * (cos(angle) - 1) + aside * sin(angle)) * circleRadius)
        }
        guard points.count == turnPieceCount + 1, simd_distance(points[0], points[turnPieceCount]) > 1 else { return nil }
        return points
    }

    /// A line of `halfWidth` through `points`, its corners mitred.
    private static func appendLine(
        _ points: [SIMD2<Float>],
        halfWidth: Float,
        color: SIMD4<Float>,
        drawableSize: SIMD2<Float>,
        vertices: inout [GPUViewportIconVertex]
    ) {
        let sides = points.indices.map { index in
            let direction = simd_normalize(points[min(index + 1, points.count - 1)] - points[max(index - 1, 0)])
            return SIMD2<Float>(-direction.y, direction.x) * halfWidth
        }
        for index in points.indices.dropLast() {
            appendQuad(points[index] - sides[index], points[index] + sides[index],
                       points[index + 1] + sides[index + 1], points[index + 1] - sides[index + 1],
                       color: color, drawableSize: drawableSize, vertices: &vertices)
        }
    }

    /// How much of a step along `axis` is seen across the view, 0 to 1: how long it is on screen beside the longest of
    /// three steps at right angles.
    private static func share(
        of axis: Vector3,
        acrossViewAt anchor: Vector3,
        center: SIMD2<Float>,
        projector: ScreenSpaceProjector
    ) -> Float {
        func length(of step: Vector3) -> Float {
            guard let end = projector.project(anchor + step) else { return 0 }
            return simd_length(SIMD2<Float>(end.x, end.y) - center)
        }

        let step: Float = 0.05
        let longest = [Vector3(step, 0, 0), Vector3(0, step, 0), Vector3(0, 0, step)].map(length).max() ?? 0
        guard longest > 1e-4 else { return 0 }
        return min(length(of: axis.normalized() * step) / longest, 1)
    }

    /// A small filled square on the plane `normal`, oriented by the plane's on-screen basis, sized in
    /// pixels.
    private static func appendPlaneQuad(
        center: SIMD2<Float>,
        sizeInPixels: Float,
        normal: Vector3,
        color: SIMD4<Float>,
        projector: ScreenSpaceProjector,
        anchor: Vector3,
        drawableSize: SIMD2<Float>,
        vertices: inout [GPUViewportIconVertex]
    ) {
        let (u3, v3) = HandleInteractionController.planeBasis(for: normal)
        var u = screenDirection(of: u3, at: anchor, center: center, projector: projector)
        var v = screenDirection(of: v3, at: anchor, center: center, projector: projector)
        // Fall back to axis-aligned screen directions if the plane is edge-on (projection degenerate).
        if simd_length(u) < 1e-4 { u = SIMD2<Float>(1, 0) }
        if simd_length(v) < 1e-4 { v = SIMD2<Float>(0, 1) }
        let half = max(2, sizeInPixels * 0.5)
        let p0 = center + (u + v) * half
        let p1 = center + (u - v) * half
        let p2 = center + (-u - v) * half
        let p3 = center + (-u + v) * half
        appendQuad(p0, p1, p2, p3, color: color, drawableSize: drawableSize, vertices: &vertices)
    }

    /// The unit screen-space direction that a world-space `axis` points in, computed by projecting a
    /// short world step from `anchor` along the axis and taking the pixel-space difference. Falls back to
    /// a unit +x if the projection is degenerate (axis pointing at/through the camera).
    private static func screenDirection(
        of axis: Vector3,
        at anchor: Vector3,
        center: SIMD2<Float>,
        projector: ScreenSpaceProjector
    ) -> SIMD2<Float> {
        let normalized = axis.normalized()
        guard normalized.length() > 1e-6 else { return SIMD2<Float>(1, 0) }
        let tip = Vector3(
            anchor.x + normalized.x,
            anchor.y + normalized.y,
            anchor.z + normalized.z
        )
        guard let projectedTip = projector.project(tip) else { return SIMD2<Float>(1, 0) }
        let delta = SIMD2<Float>(projectedTip.x - center.x, projectedTip.y - center.y)
        let length = simd_length(delta)
        guard length > 1e-4 else { return SIMD2<Float>(1, 0) }
        return delta / length
    }

    private static func appendQuad(
        _ p0: SIMD2<Float>,
        _ p1: SIMD2<Float>,
        _ p2: SIMD2<Float>,
        _ p3: SIMD2<Float>,
        color: SIMD4<Float>,
        drawableSize: SIMD2<Float>,
        vertices: inout [GPUViewportIconVertex]
    ) {
        appendTriangle(p0, p1, p2, color: color, drawableSize: drawableSize, vertices: &vertices)
        appendTriangle(p0, p2, p3, color: color, drawableSize: drawableSize, vertices: &vertices)
    }

    private static func appendTriangle(
        _ a: SIMD2<Float>,
        _ b: SIMD2<Float>,
        _ c: SIMD2<Float>,
        color: SIMD4<Float>,
        drawableSize: SIMD2<Float>,
        vertices: inout [GPUViewportIconVertex]
    ) {
        vertices.append(GPUViewportIconVertex(position: ndc(a, drawableSize: drawableSize), color: color))
        vertices.append(GPUViewportIconVertex(position: ndc(b, drawableSize: drawableSize), color: color))
        vertices.append(GPUViewportIconVertex(position: ndc(c, drawableSize: drawableSize), color: color))
    }

    private static func ndc(_ screenPosition: SIMD2<Float>, drawableSize: SIMD2<Float>) -> SIMD2<Float> {
        SIMD2<Float>(
            screenPosition.x / max(drawableSize.x, 1) * 2 - 1,
            1 - screenPosition.y / max(drawableSize.y, 1) * 2
        )
    }
}

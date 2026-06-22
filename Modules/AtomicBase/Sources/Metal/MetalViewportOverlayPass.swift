import MetalKit
import simd

struct OverlayClipSegment: Equatable {
    var start: SIMD4<Float>
    var end: SIMD4<Float>
    var startWasClipped: Bool
    var endWasClipped: Bool
}

private struct ProjectedOverlayLineSegment {
    var start: SIMD2<Float>
    var end: SIMD2<Float>
    var endWasClipped: Bool
}

@MainActor
final class MetalViewportOverlayPass {
    private let device: MTLDevice
    private var linePipeline: MTLRenderPipelineState?
    private var iconPipeline: MTLRenderPipelineState?
    private var iconVertexBuffers: [MTLBuffer?]

    // World-line geometry cache. lines3D is world-space (projected in the vertex shader), so the built
    // vertex buffer is camera-independent and only changes when the lines do (the editor rebuilds them
    // on selection/scene change, not per frame). Reuse the buffer while the line signature is unchanged.
    private var cachedLineBuffer: MTLBuffer?
    private var cachedLineSignature: UInt64 = 0
    private var cachedLineDepthTestedCount = 0
    private var cachedLineAlwaysVisibleCount = 0

    init(device: MTLDevice, frameSlotCount: Int) {
        self.device = device
        self.iconVertexBuffers = Array(repeating: nil, count: frameSlotCount)
    }

    func configure(library: MTLLibrary, view: MTKView) throws {
        // Overlay lines render into the resolved single-sample drawable, not the MSAA pass.
        linePipeline = try MetalPipelineFactory.makeViewportGridPipelineState(
            device: device,
            library: library,
            view: view,
            sampleCount: 1
        )
        iconPipeline = try MetalPipelineFactory.makeViewportIconPipelineState(
            device: device,
            library: library,
            view: view
        )
    }

    func render(
        settings: RendererViewportOverlaySettings?,
        frameUniforms: GPUFrameUniforms,
        viewProjectionMatrix: Matrix4x4,
        drawableSize: CGSize,
        frameSlot: Int,
        depthReadOnlyState: MTLDepthStencilState?,
        depthAlwaysReadOnlyState: MTLDepthStencilState?,
        encoder: MTLRenderCommandEncoder
    ) {
        guard let settings, settings.isEnabled else {
            return
        }

        drawWorldLinesIfNeeded(
            lines: settings.lines3D,
            frameUniforms: frameUniforms,
            frameSlot: frameSlot,
            depthReadOnlyState: depthReadOnlyState,
            depthAlwaysReadOnlyState: depthAlwaysReadOnlyState,
            encoder: encoder
        )
        drawScreenPrimitivesIfNeeded(
            settings: settings,
            viewProjectionMatrix: viewProjectionMatrix,
            drawableSize: drawableSize,
            frameSlot: frameSlot,
            depthAlwaysReadOnlyState: depthAlwaysReadOnlyState,
            encoder: encoder
        )
    }

    private func drawWorldLinesIfNeeded(
        lines: [RendererOverlayLine3D],
        frameUniforms: GPUFrameUniforms,
        frameSlot: Int,
        depthReadOnlyState: MTLDepthStencilState?,
        depthAlwaysReadOnlyState: MTLDepthStencilState?,
        encoder: MTLRenderCommandEncoder
    ) {
        guard !lines.isEmpty, let linePipeline else { return }

        let vertexStride = MemoryLayout<GPUViewportGridVertex>.stride
        let signature = worldLineSignature(lines)

        let buffer: MTLBuffer
        let depthTestedCount: Int
        let alwaysVisibleCount: Int

        if signature == cachedLineSignature, let cached = cachedLineBuffer {
            // Lines unchanged since last build (world-space, camera-independent) — reuse the buffer and
            // skip the per-frame filter / vertex build / upload.
            buffer = cached
            depthTestedCount = cachedLineDepthTestedCount
            alwaysVisibleCount = cachedLineAlwaysVisibleCount
        } else {
            // Both depth-mode groups share one buffer at different offsets.
            let depthTestedVertices = makeLineVertices(
                lines: lines.filter { $0.depthMode == .depthTested }
            )
            let alwaysVisibleVertices = makeLineVertices(
                lines: lines.filter { $0.depthMode == .alwaysVisible }
            )
            let vertices = depthTestedVertices + alwaysVisibleVertices
            guard !vertices.isEmpty else { return }
            let byteCount = vertices.count * vertexStride
            // Fresh dedicated buffer per rebuild (rare — only when the lines change). Cache hits only
            // read it, so it is never CPU-written while in-flight frames read it; Metal keeps a prior
            // buffer alive until its command buffers complete.
            guard let rebuilt = device.makeBuffer(length: byteCount, options: []) else {
                return
            }
            vertices.withUnsafeBytes { bytes in
                guard let source = bytes.baseAddress else { return }
                memcpy(rebuilt.contents(), source, byteCount)
            }
            buffer = rebuilt
            depthTestedCount = depthTestedVertices.count
            alwaysVisibleCount = alwaysVisibleVertices.count
            cachedLineBuffer = rebuilt
            cachedLineSignature = signature
            cachedLineDepthTestedCount = depthTestedCount
            cachedLineAlwaysVisibleCount = alwaysVisibleCount
        }

        guard depthTestedCount + alwaysVisibleCount > 0 else { return }

        var frameUniforms = frameUniforms
        encoder.setRenderPipelineState(linePipeline)
        encoder.setCullMode(.none)
        encoder.setTriangleFillMode(.fill)
        encoder.setVertexBytes(&frameUniforms, length: MemoryLayout<GPUFrameUniforms>.stride, index: 1)

        if depthTestedCount > 0 {
            encoder.setDepthStencilState(depthReadOnlyState)
            encoder.setVertexBuffer(buffer, offset: 0, index: 0)
            encoder.drawPrimitives(type: .line, vertexStart: 0, vertexCount: depthTestedCount)
        }
        if alwaysVisibleCount > 0 {
            encoder.setDepthStencilState(depthAlwaysReadOnlyState)
            encoder.setVertexBuffer(buffer, offset: depthTestedCount * vertexStride, index: 0)
            encoder.drawPrimitives(type: .line, vertexStart: 0, vertexCount: alwaysVisibleCount)
        }
    }

    /// Cheap order-independent digest of the world lines (count + per-line endpoints, colour, alpha,
    /// depth mode), folded from raw bit patterns. Lets the pass skip rebuilding the vertex buffer when
    /// the lines are unchanged. Compared within one run only.
    private func worldLineSignature(_ lines: [RendererOverlayLine3D]) -> UInt64 {
        let prime: UInt64 = 1099511628211
        func fold(_ hash: UInt64, _ value: Float) -> UInt64 {
            (hash ^ UInt64(value.bitPattern)) &* prime
        }
        var signature = UInt64(lines.count)
        for line in lines {
            var hash: UInt64 = 14695981039346656037
            hash = fold(hash, line.start.x); hash = fold(hash, line.start.y); hash = fold(hash, line.start.z)
            hash = fold(hash, line.end.x); hash = fold(hash, line.end.y); hash = fold(hash, line.end.z)
            hash = fold(hash, line.color.x); hash = fold(hash, line.color.y); hash = fold(hash, line.color.z)
            hash = fold(hash, line.alpha)
            hash = (hash ^ UInt64(line.depthMode == .depthTested ? 1 : 2)) &* prime
            signature = signature &+ hash
        }
        return signature
    }

    private func makeLineVertices(lines: [RendererOverlayLine3D]) -> [GPUViewportGridVertex] {
        var vertices: [GPUViewportGridVertex] = []
        vertices.reserveCapacity(lines.count * 2)

        for line in lines {
            let color = SIMD4<Float>(line.color.x, line.color.y, line.color.z, line.alpha)
            vertices.append(GPUViewportGridVertex(
                position: SIMD3<Float>(line.start.x, line.start.y, line.start.z),
                color: color
            ))
            vertices.append(GPUViewportGridVertex(
                position: SIMD3<Float>(line.end.x, line.end.y, line.end.z),
                color: color
            ))
        }

        return vertices
    }

    private func drawScreenPrimitivesIfNeeded(
        settings: RendererViewportOverlaySettings,
        viewProjectionMatrix: Matrix4x4,
        drawableSize: CGSize,
        frameSlot: Int,
        depthAlwaysReadOnlyState: MTLDepthStencilState?,
        encoder: MTLRenderCommandEncoder
    ) {
        guard (!settings.icons.isEmpty || !settings.screenLines.isEmpty || !settings.projectedLines.isEmpty),
              drawableSize.width > 0,
              drawableSize.height > 0,
              let iconPipeline else {
            return
        }

        let vertices = makeOverlayVertices(
            settings: settings,
            viewProjectionMatrix: viewProjectionMatrix,
            drawableSize: drawableSize
        )
        guard !vertices.isEmpty else { return }

        let byteCount = vertices.count * MemoryLayout<GPUViewportIconVertex>.stride
        guard let buffer = overlayVertexBuffer(in: &iconVertexBuffers, slot: frameSlot, byteCount: byteCount) else {
            return
        }

        vertices.withUnsafeBytes { bytes in
            guard let source = bytes.baseAddress else { return }
            memcpy(buffer.contents(), source, byteCount)
        }

        encoder.setRenderPipelineState(iconPipeline)
        encoder.setDepthStencilState(depthAlwaysReadOnlyState)
        encoder.setCullMode(.none)
        encoder.setTriangleFillMode(.fill)
        encoder.setVertexBuffer(buffer, offset: 0, index: 0)
        encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: vertices.count)
    }

    private func overlayVertexBuffer(
        in buffers: inout [MTLBuffer?],
        slot: Int,
        byteCount: Int
    ) -> MTLBuffer? {
        guard buffers.indices.contains(slot) else { return nil }
        if let buffer = buffers[slot], buffer.length >= byteCount {
            return buffer
        }

        let length = max(byteCount, (buffers[slot]?.length ?? 0) * 2, 4096)
        let buffer = device.makeBuffer(length: length, options: [])
        buffers[slot] = buffer
        return buffer
    }

    private func makeOverlayVertices(
        settings: RendererViewportOverlaySettings,
        viewProjectionMatrix: Matrix4x4,
        drawableSize: CGSize
    ) -> [GPUViewportIconVertex] {
        var vertices: [GPUViewportIconVertex] = []
        vertices.reserveCapacity(settings.icons.count * 64 + settings.screenLines.count * 6 + settings.projectedLines.count * 18)

        for icon in settings.icons {
            guard let screenPosition = project(
                worldPosition: icon.worldPosition,
                viewProjectionMatrix: viewProjectionMatrix,
                drawableSize: drawableSize
            ) else {
                continue
            }

            appendViewportIcon(
                icon,
                at: screenPosition,
                drawableSize: drawableSize,
                vertices: &vertices
            )
        }

        for line in settings.screenLines {
            appendLine(
                from: SIMD2<Float>(line.start.x, line.start.y),
                to: SIMD2<Float>(line.end.x, line.end.y),
                color: SIMD4<Float>(line.color.x, line.color.y, line.color.z, line.alpha),
                thicknessInPixels: line.thicknessInPixels,
                drawableSize: drawableSize,
                vertices: &vertices
            )
        }

        for line in settings.projectedLines {
            guard let segment = projectedLineSegment(
                line,
                viewProjectionMatrix: viewProjectionMatrix,
                drawableSize: drawableSize
            ) else {
                continue
            }

            let color = SIMD4<Float>(line.color.x, line.color.y, line.color.z, line.alpha)
            appendLine(
                from: segment.start,
                to: segment.end,
                color: color,
                thicknessInPixels: line.thicknessInPixels,
                drawableSize: drawableSize,
                vertices: &vertices
            )
            if !segment.endWasClipped {
                appendArrowHeadIfNeeded(
                    at: segment.end,
                    from: segment.start,
                    lengthInPixels: line.arrowHeadLengthInPixels,
                    widthInPixels: line.arrowHeadWidthInPixels,
                    color: color,
                    thicknessInPixels: line.thicknessInPixels,
                    drawableSize: drawableSize,
                    vertices: &vertices
                )
            }
        }

        return vertices
    }

    private func projectedLineSegment(
        _ line: RendererOverlayProjectedLine,
        viewProjectionMatrix: Matrix4x4,
        drawableSize: CGSize
    ) -> ProjectedOverlayLineSegment? {
        guard let clipped = Self.clipLineSegmentToClipVolume(
            start: clipPosition(line.start, viewProjectionMatrix: viewProjectionMatrix),
            end: clipPosition(line.end, viewProjectionMatrix: viewProjectionMatrix)
        ) else {
            return nil
        }

        guard let start = screenPosition(fromClipPosition: clipped.start, drawableSize: drawableSize),
              let end = screenPosition(fromClipPosition: clipped.end, drawableSize: drawableSize) else {
            return nil
        }

        return ProjectedOverlayLineSegment(
            start: start,
            end: end,
            endWasClipped: clipped.endWasClipped
        )
    }

    nonisolated static func clipLineSegmentToClipVolume(
        start: SIMD4<Float>,
        end: SIMD4<Float>
    ) -> OverlayClipSegment? {
        var t0: Float = 0
        var t1: Float = 1
        let delta = end - start

        let planes: [(SIMD4<Float>) -> Float] = [
            { $0.x + $0.w },
            { -$0.x + $0.w },
            { $0.y + $0.w },
            { -$0.y + $0.w },
            { $0.z },
            { -$0.z + $0.w }
        ]

        for distance in planes {
            let startDistance = distance(start)
            let endDistance = distance(end)

            if startDistance < 0, endDistance < 0 {
                return nil
            }

            guard startDistance < 0 || endDistance < 0 else {
                continue
            }

            let denominator = startDistance - endDistance
            guard abs(denominator) > 0.000001 else {
                return nil
            }

            let t = startDistance / denominator
            if startDistance < 0 {
                t0 = max(t0, t)
            } else {
                t1 = min(t1, t)
            }

            if t0 > t1 {
                return nil
            }
        }

        let clippedStart = start + delta * t0
        let clippedEnd = start + delta * t1
        guard clippedStart.w > 0.000001, clippedEnd.w > 0.000001 else {
            return nil
        }

        return OverlayClipSegment(
            start: clippedStart,
            end: clippedEnd,
            startWasClipped: t0 > 0.000001,
            endWasClipped: t1 < 0.999999
        )
    }

    private func project(
        worldPosition: Vector3,
        viewProjectionMatrix: Matrix4x4,
        drawableSize: CGSize
    ) -> SIMD2<Float>? {
        let clip = viewProjectionMatrix * Vector4(worldPosition.x, worldPosition.y, worldPosition.z, 1)
        guard clip.w > 0.000001 else { return nil }

        let ndcX = clip.x / clip.w
        let ndcY = clip.y / clip.w
        guard ndcX >= -1.05, ndcX <= 1.05, ndcY >= -1.05, ndcY <= 1.05 else {
            return nil
        }

        return SIMD2<Float>(
            (ndcX + 1) * 0.5 * Float(drawableSize.width),
            (1 - ndcY) * 0.5 * Float(drawableSize.height)
        )
    }

    private func clipPosition(_ worldPosition: Vector3, viewProjectionMatrix: Matrix4x4) -> SIMD4<Float> {
        let clip = viewProjectionMatrix * Vector4(worldPosition.x, worldPosition.y, worldPosition.z, 1)
        return SIMD4<Float>(clip.x, clip.y, clip.z, clip.w)
    }

    private func screenPosition(fromClipPosition clip: SIMD4<Float>, drawableSize: CGSize) -> SIMD2<Float>? {
        guard clip.w > 0.000001 else { return nil }
        let ndcX = clip.x / clip.w
        let ndcY = clip.y / clip.w
        return SIMD2<Float>(
            (ndcX + 1) * 0.5 * Float(drawableSize.width),
            (1 - ndcY) * 0.5 * Float(drawableSize.height)
        )
    }

    private func appendViewportIcon(
        _ icon: RendererOverlayIcon,
        at center: SIMD2<Float>,
        drawableSize: CGSize,
        vertices: inout [GPUViewportIconVertex]
    ) {
        let color = SIMD4<Float>(icon.color.x, icon.color.y, icon.color.z, 0.95)
        let selectedColor = SIMD4<Float>(1, 1, 1, 0.92)
        let size = icon.sizeInPixels
        let half = size * 0.5

        if icon.isHighlighted {
            appendCircle(
                center: center,
                radius: half + 6,
                segments: 28,
                color: selectedColor,
                drawableSize: drawableSize,
                vertices: &vertices
            )
        }

        switch icon.glyph {
        case .camera:
            appendCameraIcon(center: center, size: size, color: color, drawableSize: drawableSize, vertices: &vertices)
        case .lightbulb:
            appendLightbulbIcon(center: center, size: size, color: color, drawableSize: drawableSize, vertices: &vertices)
        }
    }

    private func appendCameraIcon(
        center: SIMD2<Float>,
        size: Float,
        color: SIMD4<Float>,
        drawableSize: CGSize,
        vertices: inout [GPUViewportIconVertex]
    ) {
        let half = size * 0.5
        let left = center.x - half * 0.65
        let right = center.x + half * 0.28
        let top = center.y - half * 0.35
        let bottom = center.y + half * 0.35
        let lensTip = center + SIMD2<Float>(half * 0.78, 0)

        appendPolyline(
            [
                SIMD2<Float>(left, top),
                SIMD2<Float>(right, top),
                SIMD2<Float>(right, bottom),
                SIMD2<Float>(left, bottom),
                SIMD2<Float>(left, top)
            ],
            color: color,
            drawableSize: drawableSize,
            vertices: &vertices
        )
        appendLine(from: SIMD2<Float>(right, top), to: lensTip, color: color, drawableSize: drawableSize, vertices: &vertices)
        appendLine(from: lensTip, to: SIMD2<Float>(right, bottom), color: color, drawableSize: drawableSize, vertices: &vertices)
        appendLine(from: center + SIMD2<Float>(-half * 0.35, -half * 0.35), to: center + SIMD2<Float>(-half * 0.15, -half * 0.65), color: color, drawableSize: drawableSize, vertices: &vertices)
        appendLine(from: center + SIMD2<Float>(-half * 0.05, -half * 0.35), to: center + SIMD2<Float>(half * 0.15, -half * 0.65), color: color, drawableSize: drawableSize, vertices: &vertices)
    }

    private func appendLightbulbIcon(
        center: SIMD2<Float>,
        size: Float,
        color: SIMD4<Float>,
        drawableSize: CGSize,
        vertices: inout [GPUViewportIconVertex]
    ) {
        let half = size * 0.5
        appendCircle(
            center: center + SIMD2<Float>(0, -half * 0.12),
            radius: half * 0.42,
            segments: 22,
            color: color,
            drawableSize: drawableSize,
            vertices: &vertices
        )
        appendPolyline(
            [
                center + SIMD2<Float>(-half * 0.22, half * 0.28),
                center + SIMD2<Float>(half * 0.22, half * 0.28),
                center + SIMD2<Float>(half * 0.16, half * 0.56),
                center + SIMD2<Float>(-half * 0.16, half * 0.56),
                center + SIMD2<Float>(-half * 0.22, half * 0.28)
            ],
            color: color,
            drawableSize: drawableSize,
            vertices: &vertices
        )

        let rayInner = half * 0.62
        let rayOuter = half * 0.86
        for angle in stride(from: Float.pi * 0.05, through: Float.pi * 0.95, by: Float.pi / 5) {
            let direction = SIMD2<Float>(cos(angle), -sin(angle))
            appendLine(
                from: center + direction * rayInner,
                to: center + direction * rayOuter,
                color: color,
                drawableSize: drawableSize,
                vertices: &vertices
            )
        }
    }

    private func appendCircle(
        center: SIMD2<Float>,
        radius: Float,
        segments: Int,
        color: SIMD4<Float>,
        drawableSize: CGSize,
        vertices: inout [GPUViewportIconVertex]
    ) {
        guard segments >= 3 else { return }
        for index in 0..<segments {
            let a0 = Float(index) / Float(segments) * Float.pi * 2
            let a1 = Float(index + 1) / Float(segments) * Float.pi * 2
            appendLine(
                from: center + SIMD2<Float>(cos(a0), sin(a0)) * radius,
                to: center + SIMD2<Float>(cos(a1), sin(a1)) * radius,
                color: color,
                drawableSize: drawableSize,
                vertices: &vertices
            )
        }
    }

    private func appendPolyline(
        _ points: [SIMD2<Float>],
        color: SIMD4<Float>,
        drawableSize: CGSize,
        vertices: inout [GPUViewportIconVertex]
    ) {
        guard points.count >= 2 else { return }
        for index in 0..<(points.count - 1) {
            appendLine(from: points[index], to: points[index + 1], color: color, drawableSize: drawableSize, vertices: &vertices)
        }
    }

    private func appendArrowHeadIfNeeded(
        at tip: SIMD2<Float>,
        from start: SIMD2<Float>,
        lengthInPixels: Float,
        widthInPixels: Float,
        color: SIMD4<Float>,
        thicknessInPixels: Float,
        drawableSize: CGSize,
        vertices: inout [GPUViewportIconVertex]
    ) {
        guard lengthInPixels > 0, widthInPixels > 0 else { return }

        let delta = tip - start
        let length = simd_length(delta)
        guard length > 0.0001 else { return }

        let direction = delta / length
        let perpendicular = SIMD2<Float>(-direction.y, direction.x)
        let base = tip - direction * lengthInPixels
        appendLine(
            from: tip,
            to: base + perpendicular * widthInPixels,
            color: color,
            thicknessInPixels: thicknessInPixels,
            drawableSize: drawableSize,
            vertices: &vertices
        )
        appendLine(
            from: tip,
            to: base - perpendicular * widthInPixels,
            color: color,
            thicknessInPixels: thicknessInPixels,
            drawableSize: drawableSize,
            vertices: &vertices
        )
    }

    private func appendLine(
        from start: SIMD2<Float>,
        to end: SIMD2<Float>,
        color: SIMD4<Float>,
        thicknessInPixels: Float = 2.3,
        drawableSize: CGSize,
        vertices: inout [GPUViewportIconVertex]
    ) {
        let delta = end - start
        let length = simd_length(delta)
        guard length > 0.0001 else { return }

        let normal = SIMD2<Float>(-delta.y, delta.x) / length
        let halfThickness = max(0.5, thicknessInPixels * 0.5)
        let offset = normal * halfThickness
        appendQuad(
            start - offset,
            start + offset,
            end + offset,
            end - offset,
            color: color,
            drawableSize: drawableSize,
            vertices: &vertices
        )
    }

    private func appendQuad(
        _ p0: SIMD2<Float>,
        _ p1: SIMD2<Float>,
        _ p2: SIMD2<Float>,
        _ p3: SIMD2<Float>,
        color: SIMD4<Float>,
        drawableSize: CGSize,
        vertices: inout [GPUViewportIconVertex]
    ) {
        let v0 = GPUViewportIconVertex(position: normalizedDevicePosition(from: p0, drawableSize: drawableSize), color: color)
        let v1 = GPUViewportIconVertex(position: normalizedDevicePosition(from: p1, drawableSize: drawableSize), color: color)
        let v2 = GPUViewportIconVertex(position: normalizedDevicePosition(from: p2, drawableSize: drawableSize), color: color)
        let v3 = GPUViewportIconVertex(position: normalizedDevicePosition(from: p3, drawableSize: drawableSize), color: color)
        vertices.append(contentsOf: [v0, v1, v2, v0, v2, v3])
    }

    private func normalizedDevicePosition(from screenPosition: SIMD2<Float>, drawableSize: CGSize) -> SIMD2<Float> {
        SIMD2<Float>(
            screenPosition.x / max(Float(drawableSize.width), 1) * 2 - 1,
            1 - screenPosition.y / max(Float(drawableSize.height), 1) * 2
        )
    }
}

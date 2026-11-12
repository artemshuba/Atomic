import CoreGraphics
import Foundation
import Metal
import simd

/// Per-tile forward light binning: builds the screen-space tile -> light-index lists the forward
/// fragment shader iterates, either on the CPU (fallback) or with the `forwardLightCulling`
/// compute kernel, plus the shared GPU buffers for lights, tile headers, and tile indices.
///
/// `@unchecked Sendable` under the same discipline as `MetalForwardRenderPass`: all mutation
/// happens on the frame encoding path (main thread or render worker, never both concurrently for
/// one frame), and the buffers are per-frame-rewritten CPU-visible storage.
final class MetalForwardLightTiling: @unchecked Sendable {
    private static let tileSizePixels = 32
    /// The normal limit equals the submitted raster budget. Smaller internal limits exercise
    /// overflow observation without making a lossy rendering option part of the public API.
    private let tileCapacityLimit: Int

    private let device: MTLDevice
    private var forwardLightTileHeaders: [SIMD4<UInt32>] = []
    private var forwardLightTileIndices: [UInt32] = []
    private var forwardLightTileWriteCounts: [UInt32] = []
    /// Lights this frame's CPU binning could not fit into a tile's `maxLightsPerTile` list, summed over
    /// tiles (one light overflowing three tiles counts three times — the quantity that matters is how much
    /// shading a dense frame lost, not how many distinct lights were involved). Reported so the drop is
    /// visible: the per-tile list is the one place where raising the submitted-light budget can still lose
    /// light silently. GPU-tiled frames leave this at zero — the kernel owns the clamp there.
    private(set) var tileLightOverflowCount: Int = 0
    /// Called only by the owner of current CPU encoding, before any grid in that frame is binned.
    /// An unused grid must not keep the previous frame's overflow in aggregate diagnostics.
    func resetOverflowDiagnostics() { tileLightOverflowCount = 0 }

    /// Number of independent per-frame buffer slots (see `init(device:frameSlotCount:)`).
    private let frameSlotCount: Int
    /// Per-slot light/tile buffers, ringed across frames in flight. These are rewritten every frame
    /// (CPU memcpy on the CPU tiling path and for the culling kernel's bounds input; GPU compute
    /// writes for headers/indices on the GPU tiling path), so sharing one buffer across in-flight
    /// frames lets a new frame's CPU writes race the GPU reads of an earlier frame — the cause of
    /// tile-shaped lighting corruption during fast camera motion. Indexed by the caller's
    /// frames-in-flight slot.
    private var forwardLightTileHeaderBuffers: [MTLBuffer?]
    private var forwardLightTileIndexBuffers: [MTLBuffer?]
    private var forwardLightBuffers: [MTLBuffer?]
    /// Per-light tile AABBs uploaded for the GPU light-culling compute pass (per slot; CPU-written).
    private var forwardLightBoundsBuffers: [MTLBuffer?]
    /// Compute pipeline that builds per-tile light index lists on the GPU.
    private var forwardLightCullingPipeline: MTLComputePipelineState?

    /// - Parameter frameSlotCount: How many independent per-frame buffer slots to keep. Must cover
    ///   every frame that can be encoding or executing concurrently (the renderer's frames-in-flight
    ///   count, plus one extra slot for synchronous offscreen renders that can overlap in-flight live
    ///   frames). Callers pass their acquired `MetalFramesInFlight` slot to `updateTiles` /
    ///   `computeTilesGPU` / `uploadLights` so a slot is only rewritten after the GPU work that reads
    ///   it has completed.
    init(device: MTLDevice, frameSlotCount: Int = 1, tileCapacityLimit: Int = 512) {
        self.device = device
        self.tileCapacityLimit = min(max(tileCapacityLimit, 1), MetalRenderer.maxRasterForwardLights)
        self.frameSlotCount = max(1, frameSlotCount)
        self.forwardLightTileHeaderBuffers = Array(repeating: nil, count: self.frameSlotCount)
        self.forwardLightTileIndexBuffers = Array(repeating: nil, count: self.frameSlotCount)
        self.forwardLightBuffers = Array(repeating: nil, count: self.frameSlotCount)
        self.forwardLightBoundsBuffers = Array(repeating: nil, count: self.frameSlotCount)
    }

    /// Maps any caller-provided slot into the ring (mirrors `MetalHiZVisibilityPass`).
    private func clampedFrameSlot(_ frameSlot: Int) -> Int {
        ((frameSlot % frameSlotCount) + frameSlotCount) % frameSlotCount
    }

    /// Creates the GPU light-culling pipeline when the library provides the kernel.
    func configure(library: MTLLibrary) throws {
        if let cullingFunction = library.makeFunction(name: "forwardLightCulling") {
            forwardLightCullingPipeline = try device.makeComputePipelineState(function: cullingFunction)
        }
    }

    struct Bindings {
        var headerBuffer: MTLBuffer
        var indexBuffer: MTLBuffer
        var options: SIMD4<Float>
    }

    /// Resets `array` to `count` copies of `value`, filling existing storage in place when the size
    /// is unchanged and only reallocating when the tile grid resizes.
    ///
    /// - Performance: Replaces `append(contentsOf: repeatElement(...))`, whose generic `Sequence`
    ///   copy (`_copySequenceContents` over `Repeated`) and metadata instantiation dominated the
    ///   per-frame CPU cost of tiled-light binning at typical viewport tile counts.
    private func resetTileArray<T>(_ array: inout [T], to value: T, count: Int) {
        if array.count == count {
            array.withUnsafeMutableBufferPointer { $0.update(repeating: value) }
        } else {
            array = [T](repeating: value, count: count)
        }
    }

    /// CPU tiled-light binning: builds the per-tile light index lists on the CPU and uploads them
    /// into `frameSlot`'s header/index buffers.
    ///
    /// - Parameter frameSlot: Frames-in-flight slot whose buffers are rewritten; must not be a slot
    ///   the GPU may still read for an earlier in-flight frame.
    func updateTiles(
        lights: [RenderLight],
        viewProjection: simd_float4x4,
        viewportSize: CGSize,
        frameSlot: Int
    ) -> Bindings? {
        let slot = clampedFrameSlot(frameSlot)
        let tileSize = Self.tileSizePixels
        let maxLightsPerTile = min(tileCapacityLimit, max(64, lights.count))
        let lightCount = min(lights.count, MetalRenderer.maxRasterForwardLights)
        // Per-frame quantity: reset before binning so a CPU-tiled frame's count never leaks into the next
        // frame (including a GPU-tiled one, where the kernel owns the clamp and this stays zero).
        tileLightOverflowCount = 0
        let width = max(Int(ceil(Double(viewportSize.width))), 1)
        let height = max(Int(ceil(Double(viewportSize.height))), 1)
        let columns = max(1, (width + tileSize - 1) / tileSize)
        let rows = max(1, (height + tileSize - 1) / tileSize)
        let tileCount = max(1, columns * rows)

        if lightCount == 0 || viewportSize.width <= 0 || viewportSize.height <= 0 {
            resetTileArray(&forwardLightTileHeaders, to: .zero, count: 1)
            resetTileArray(&forwardLightTileIndices, to: .max, count: 1)
            guard let headerBuffer = uploadForwardLightTileHeaders(slot: slot),
                  let indexBuffer = uploadForwardLightTileIndices(slot: slot) else {
                return nil
            }
            return Bindings(
                headerBuffer: headerBuffer,
                indexBuffer: indexBuffer,
                options: .zero
            )
        }

        resetTileArray(&forwardLightTileHeaders, to: .zero, count: tileCount)

        for lightIndex in 0..<lightCount {
            let light = lights[lightIndex]
            guard light.intensity > 0 else { continue }
            guard let bounds = tileBounds(
                for: light,
                viewProjection: viewProjection,
                width: width,
                height: height,
                columns: columns,
                rows: rows
            ) else {
                continue
            }
            var tileY = bounds.minY
            while tileY <= bounds.maxY {
                var tileX = bounds.minX
                while tileX <= bounds.maxX {
                    countForwardLight(tileX: tileX, tileY: tileY, columns: columns)
                    tileX += 1
                }
                tileY += 1
            }
        }

        var tileIndexOffset: UInt32 = 0
        for tileIndex in forwardLightTileHeaders.indices {
            let lightCount = min(forwardLightTileHeaders[tileIndex].y, UInt32(maxLightsPerTile))
            forwardLightTileHeaders[tileIndex].x = tileIndexOffset
            forwardLightTileHeaders[tileIndex].y = lightCount
            tileIndexOffset += lightCount
        }

        let indexCount = max(Int(tileIndexOffset), 1)
        resetTileArray(&forwardLightTileIndices, to: .max, count: indexCount)
        resetTileArray(&forwardLightTileWriteCounts, to: 0, count: tileCount)

        for lightIndex in 0..<lightCount {
            let light = lights[lightIndex]
            guard light.intensity > 0 else { continue }
            guard let bounds = tileBounds(
                for: light,
                viewProjection: viewProjection,
                width: width,
                height: height,
                columns: columns,
                rows: rows
            ) else {
                continue
            }
            var tileY = bounds.minY
            while tileY <= bounds.maxY {
                var tileX = bounds.minX
                while tileX <= bounds.maxX {
                    writeForwardLight(lightIndex, tileX: tileX, tileY: tileY, columns: columns)
                    tileX += 1
                }
                tileY += 1
            }
        }

        guard let headerBuffer = uploadForwardLightTileHeaders(slot: slot),
              let indexBuffer = uploadForwardLightTileIndices(slot: slot) else {
            return nil
        }
        return Bindings(
            headerBuffer: headerBuffer,
            indexBuffer: indexBuffer,
            options: SIMD4<Float>(
                Float(tileSize),
                Float(columns),
                Float(rows),
                Float(maxLightsPerTile)
            )
        )
    }

    /// GPU tiled-light binning: uploads per-light tile AABBs and dispatches the `forwardLightCulling`
    /// kernel to build `frameSlot`'s header/index buffers on `commandBuffer`.
    ///
    /// - Parameter frameSlot: Frames-in-flight slot whose bounds/header/index buffers are used. The
    ///   bounds buffer is CPU-written here, so the slot must not be one an earlier in-flight frame's
    ///   culling kernel may still read (the caller's `MetalFramesInFlight` slot guarantees that).
    func computeTilesGPU(
        lights: [RenderLight],
        viewProjection: simd_float4x4,
        viewportSize: CGSize,
        frameSlot: Int,
        commandBuffer: MTLCommandBuffer,
        overflowObservation: MetalLightTilingObservation? = nil
    ) -> Bindings? {
        guard let pipeline = forwardLightCullingPipeline else { return nil }

        let slot = clampedFrameSlot(frameSlot)
        let tileSize = Self.tileSizePixels
        let maxLightsPerTile = min(tileCapacityLimit, max(64, lights.count))
        let lightCount = min(lights.count, MetalRenderer.maxRasterForwardLights)
        // Per-frame quantity: reset before binning so a CPU-tiled frame's count never leaks into the next
        // frame (including a GPU-tiled one, where the kernel owns the clamp and this stays zero).
        tileLightOverflowCount = 0
        let width = max(Int(ceil(Double(viewportSize.width))), 1)
        let height = max(Int(ceil(Double(viewportSize.height))), 1)
        let columns = max(1, (width + tileSize - 1) / tileSize)
        let rows = max(1, (height + tileSize - 1) / tileSize)
        let tileCount = max(1, columns * rows)

        if lightCount == 0 || viewportSize.width <= 0 || viewportSize.height <= 0 {
            resetTileArray(&forwardLightTileHeaders, to: .zero, count: 1)
            resetTileArray(&forwardLightTileIndices, to: .max, count: 1)
            guard let headerBuffer = uploadForwardLightTileHeaders(slot: slot),
                  let indexBuffer = uploadForwardLightTileIndices(slot: slot) else {
                return nil
            }
            return Bindings(headerBuffer: headerBuffer, indexBuffer: indexBuffer, options: .zero)
        }

        // Per-light tile AABB: (minTileX, minTileY, maxTileX, maxTileY). x == .max marks a skipped
        // light (zero intensity or fully off-screen) so the kernel's range test never matches it.
        var bounds = [SIMD4<UInt32>](repeating: SIMD4<UInt32>(.max, 0, 0, 0), count: lightCount)
        for lightIndex in 0..<lightCount {
            let light = lights[lightIndex]
            guard light.intensity > 0,
                  let tile = tileBounds(
                    for: light,
                    viewProjection: viewProjection,
                    width: width,
                    height: height,
                    columns: columns,
                    rows: rows
                  ) else {
                continue
            }
            bounds[lightIndex] = SIMD4<UInt32>(
                UInt32(tile.minX),
                UInt32(tile.minY),
                UInt32(tile.maxX),
                UInt32(tile.maxY)
            )
        }

        guard let boundsBuffer = uploadForwardValues(bounds, into: &forwardLightBoundsBuffers[slot]) else {
            return nil
        }

        let headerByteCount = tileCount * MemoryLayout<SIMD4<UInt32>>.stride
        let indexByteCount = tileCount * maxLightsPerTile * MemoryLayout<UInt32>.stride
        guard let headerBuffer = ensureForwardBuffer(&forwardLightTileHeaderBuffers[slot], byteCount: headerByteCount),
              let indexBuffer = ensureForwardBuffer(&forwardLightTileIndexBuffers[slot], byteCount: indexByteCount),
              let encoder = commandBuffer.makeComputeCommandEncoder() else {
            return nil
        }

        // Internal culling word: low 31 bits are capacity; the high bit enables overflow
        // counting. Shading options below retain the ordinary capacity with no flag bits.
        let capacityAndFlags = UInt32(maxLightsPerTile) | (overflowObservation == nil ? 0 : 0x8000_0000)
        var params = SIMD4<UInt32>(UInt32(columns), UInt32(rows), UInt32(lightCount), capacityAndFlags)
        encoder.setComputePipelineState(pipeline)
        encoder.setBuffer(boundsBuffer, offset: 0, index: 0)
        encoder.setBytes(&params, length: MemoryLayout<SIMD4<UInt32>>.stride, index: 1)
        encoder.setBuffer(headerBuffer, offset: 0, index: 2)
        encoder.setBuffer(indexBuffer, offset: 0, index: 3)
        let threadgroupWidth = min(pipeline.maxTotalThreadsPerThreadgroup, 64)
        encoder.dispatchThreads(
            MTLSize(width: tileCount, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: threadgroupWidth, height: 1, depth: 1)
        )
        encoder.endEncoding()
        overflowObservation?.register(headers: headerBuffer, tileCount: tileCount)

        return Bindings(
            headerBuffer: headerBuffer,
            indexBuffer: indexBuffer,
            options: SIMD4<Float>(Float(tileSize), Float(columns), Float(rows), Float(maxLightsPerTile))
        )
    }

    /// Ensures `buffer` exists and holds at least `byteCount` bytes, reallocating only when it must grow.
    /// Shared storage so the same buffers serve both the CPU upload path and GPU compute writes.
    private func ensureForwardBuffer(_ buffer: inout MTLBuffer?, byteCount: Int) -> MTLBuffer? {
        let needed = max(byteCount, 1)
        if buffer == nil || (buffer?.length ?? 0) < needed {
            buffer = device.makeBuffer(length: needed, options: [])
        }
        return buffer
    }

    private func countForwardLight(tileX: Int, tileY: Int, columns: Int) {
        let tileIndex = tileY * columns + tileX
        let currentCount = forwardLightTileHeaders[tileIndex].y
        guard currentCount < UInt32(tileCapacityLimit) else {
            tileLightOverflowCount += 1
            return
        }

        forwardLightTileHeaders[tileIndex].y = currentCount + 1
    }

    private func writeForwardLight(_ lightIndex: Int, tileX: Int, tileY: Int, columns: Int) {
        let tileIndex = tileY * columns + tileX
        let writtenCount = forwardLightTileWriteCounts[tileIndex]
        let tileLightCount = forwardLightTileHeaders[tileIndex].y
        guard writtenCount < tileLightCount else { return }

        let indexOffset = Int(forwardLightTileHeaders[tileIndex].x + writtenCount)
        guard indexOffset < forwardLightTileIndices.count else { return }
        forwardLightTileIndices[indexOffset] = UInt32(lightIndex)
        forwardLightTileWriteCounts[tileIndex] = writtenCount + 1
    }

    /// Internal (not private) so the near-light footprint contract can be tested directly: the
    /// conservative-bounds argument in `projectedPixelBounds` is a geometric claim, and a render-level
    /// test cannot distinguish "binned into too few tiles" from ordinary shading falloff.
    func tileBounds(
        for light: RenderLight,
        viewProjection: simd_float4x4,
        width: Int,
        height: Int,
        columns: Int,
        rows: Int
    ) -> (minX: Int, maxX: Int, minY: Int, maxY: Int)? {
        let allTiles = (minX: 0, maxX: columns - 1, minY: 0, maxY: rows - 1)
        guard light.type != .directional else { return allTiles }

        // Conservative bounds sphere. An area rect can reach up to `range` from any point of its
        // surface, so widen the sphere by the rect's half-diagonal (a rect corner is the farthest
        // emitting point from the center).
        var radius = max(light.range, 0.001)
        if light.type == .area {
            radius += 0.5 * Vector3(light.areaWidth, light.areaHeight, 0).length()
        }
        let pixelBounds: (minX: Float, maxX: Float, minY: Float, maxY: Float)
        // Perspective cameras take the exact bound of the sphere's part in front of the near plane.
        // It replaced an "every tile" fallback for any sphere straddling the eye plane — which, for
        // a camera standing inside a lit interior, described most nearby lights (measured:
        // 48 of 77 binned lights covered the whole screen at a 6 m range). Orthographic and
        // oblique projections keep the corner bound below.
        switch Self.clippedSphereNDCBounds(center: light.position, radius: radius, viewProjection: viewProjection) {
        case .outsideNearPlane:
            return nil
        case let .bounds(ndcMinX, ndcMaxX, ndcMinY, ndcMaxY):
            pixelBounds = (
                minX: (ndcMinX * 0.5 + 0.5) * Float(width),
                maxX: (ndcMaxX * 0.5 + 0.5) * Float(width),
                minY: (0.5 - ndcMaxY * 0.5) * Float(height),
                maxY: (0.5 - ndcMinY * 0.5) * Float(height)
            )
        case .unsupportedProjection:
            switch projectedPixelBounds(
                center: light.position,
                radius: radius,
                viewProjection: viewProjection,
                width: width,
                height: height
            ) {
            case .bounds(let box):
                pixelBounds = box
            case .straddlesEyePlane:
                // Part of the volume is behind the eye: no screen-space box is valid, and the
                // visible part can cover anything. Bin conservatively.
                return allTiles
            case .fullyBehindEyePlane:
                // The whole volume is behind the eye plane, so it cannot light any visible fragment.
                return nil
            }
        }

        guard pixelBounds.maxX >= 0,
              pixelBounds.minX < Float(width),
              pixelBounds.maxY >= 0,
              pixelBounds.minY < Float(height) else {
            return nil
        }

        let tileSize = Float(Self.tileSizePixels)
        let minTileX = max(0, min(columns - 1, Int(floor(pixelBounds.minX / tileSize))))
        let maxTileX = max(0, min(columns - 1, Int(floor(pixelBounds.maxX / tileSize))))
        let minTileY = max(0, min(rows - 1, Int(floor(pixelBounds.minY / tileSize))))
        let maxTileY = max(0, min(rows - 1, Int(floor(pixelBounds.maxY / tileSize))))
        return (minTileX, maxTileX, minTileY, maxTileY)
    }

    enum ClippedSphereBounds: Equatable {
        /// NDC extent (x right, y up) of the sphere's part in front of the near plane.
        case bounds(minX: Float, maxX: Float, minY: Float, maxY: Float)
        /// No part of the sphere is in front of the near plane: it lights nothing visible.
        case outsideNearPlane
        /// Not a perspective projection with a constant-depth near plane (orthographic, oblique, or
        /// degenerate): the caller uses the corner bound.
        case unsupportedProjection
    }

    /// Exact NDC bounds of the part of a world-space sphere in front of a perspective camera's near
    /// plane, from the view-projection alone (Mara and McGuire, "2D Polyhedral Bounds of a Clipped,
    /// Perspective-Projected 3D Sphere", generalised to clip-space rows).
    ///
    /// With clip rows `X`, `Y`, `Z`, `W` (affine in the world point), NDC x is `X / W` over the region
    /// `sphere ∩ {Z ≥ 0}`. A ratio of affine functions over that convex region takes its extremes on
    /// the boundary, at one of two kinds of point:
    ///
    /// - where a plane `X − k·W = 0` is tangent to the sphere, if the tangent point is in front of
    ///   the near plane — the silhouette of a sphere in view;
    /// - on the circle where the sphere crosses the near plane. A perspective near plane has constant
    ///   depth, so `W` is constant on it and the extremes are the circle's own extent along `X`.
    ///
    /// The minimum and maximum over those candidates are the exact bounds. A camera inside the sphere
    /// gets the near-plane circle, which covers the screen, as it should. Internal so the bound can be
    /// tested against sampled sphere points directly.
    static func clippedSphereNDCBounds(
        center: Vector3,
        radius: Float,
        viewProjection: simd_float4x4
    ) -> ClippedSphereBounds {
        let rows = viewProjection.transpose
        let xRow = rows.columns.0, yRow = rows.columns.1, zRow = rows.columns.2, wRow = rows.columns.3
        let d = SIMD3<Float>(wRow.x, wRow.y, wRow.z)
        let c = SIMD3<Float>(zRow.x, zRow.y, zRow.z)
        let dLength = simd_length(d), cLength = simd_length(c)
        // Perspective: W varies with depth, and the near plane (Z = 0) is a constant-W plane.
        guard dLength > 1e-6, cLength > 1e-6,
              simd_length(simd_cross(d, c)) <= 1e-4 * dLength * cLength,
              radius.isFinite, radius > 0
        else { return .unsupportedProjection }

        let C = SIMD3<Float>(center.x, center.y, center.z)
        func evaluate(_ row: SIMD4<Float>, _ point: SIMD3<Float>) -> Float {
            row.x * point.x + row.y * point.y + row.z * point.z + row.w
        }
        // Signed distance of the centre to the near plane, positive in front.
        let nearDistance = evaluate(zRow, C) / cLength
        guard nearDistance > -radius else { return .outsideNearPlane }

        let nearCircle: (center: SIMD3<Float>, radius: Float)? = nearDistance < radius
            ? (C - (nearDistance / cLength) * c, (radius * radius - nearDistance * nearDistance).squareRoot())
            : nil

        func range(along row: SIMD4<Float>) -> (min: Float, max: Float)? {
            let a = SIMD3<Float>(row.x, row.y, row.z)
            let xc = evaluate(row, C), wc = evaluate(wRow, C)
            var low = Float.greatestFiniteMagnitude
            var high = -Float.greatestFiniteMagnitude
            func consider(_ k: Float) {
                guard k.isFinite else { return }
                low = min(low, k)
                high = max(high, k)
            }

            // Tangent planes X - k W = 0: (Xc - k Wc)^2 = r^2 |a - k d|^2, a quadratic in k.
            let r2 = radius * radius
            let qa = wc * wc - r2 * simd_length_squared(d)
            let qb = xc * wc - r2 * simd_dot(a, d)
            let qc = xc * xc - r2 * simd_length_squared(a)
            func considerTangent(_ k: Float) {
                let normal = a - k * d
                let normalLength2 = simd_length_squared(normal)
                guard k.isFinite, normalLength2 > 1e-12 else { return }
                // The tangent point is the centre's projection onto the plane; it counts only when
                // the near plane does not clip it away.
                let point = C - ((xc - k * wc) / normalLength2) * normal
                if evaluate(zRow, point) >= 0, evaluate(wRow, point) > 0 {
                    consider(k)
                }
            }
            if abs(qa) > 1e-8 {
                let discriminant = qb * qb - qa * qc
                if discriminant >= 0 {
                    let root = discriminant.squareRoot()
                    considerTangent((qb - root) / qa)
                    considerTangent((qb + root) / qa)
                }
            } else if abs(qb) > 1e-8 {
                considerTangent(qc / (2 * qb))
            }

            if let nearCircle {
                let wq = evaluate(wRow, nearCircle.center)
                if wq > 0 {
                    let inPlane = a - (simd_dot(a, c) / (cLength * cLength)) * c
                    let extent = nearCircle.radius * simd_length(inPlane)
                    let xq = evaluate(row, nearCircle.center)
                    consider((xq - extent) / wq)
                    consider((xq + extent) / wq)
                }
            }
            return low <= high ? (low, high) : nil
        }

        // A non-empty region always has candidates; none means numerical trouble, so let the caller
        // fall back rather than drop the light.
        guard let x = range(along: xRow), let y = range(along: yRow) else { return .unsupportedProjection }
        return .bounds(minX: x.min, maxX: x.max, minY: y.min, maxY: y.max)
    }

    /// Conservative screen-space bounds of a light's influence sphere.
    ///
    /// The samples are the **eight corners of the sphere's world AABB**, not points on the sphere.
    /// That distinction is the whole correctness argument: a perspective projection maps a convex body
    /// in front of the eye to a convex region, and the projection of a polytope's hull is the hull of
    /// its projected vertices — so the 2D bounding box of the projected corners provably *contains* the
    /// projected sphere. Sampling points *on* the sphere (`center ± radius` along each axis) does not:
    /// a sphere's silhouette from a nearby eye is the tangent cone, whose angular radius `asin(r/d)`
    /// exceeds what the axis points reach. At `r = 0.7d` that under-estimates the footprint by ~40%,
    /// so a light the camera stands near — the "turn in place next to a torch" case — was binned into
    /// too few tiles and stopped lighting surfaces that were still in view.
    ///
    /// Corners at or behind the eye plane split the result three ways — see ``ProjectedPixelBounds``.
    private enum ProjectedPixelBounds {
        /// Every corner projected: a valid, conservative screen-space box.
        case bounds((minX: Float, maxX: Float, minY: Float, maxY: Float))
        /// Some corners in front, some behind: no screen-space box is valid for the volume.
        case straddlesEyePlane
        /// No corner in front. The eye half-space is convex and the AABB is the hull of its corners, so
        /// the whole volume — and the sphere inside it — lies behind the eye and lights nothing.
        case fullyBehindEyePlane
    }

    private func projectedPixelBounds(
        center: Vector3,
        radius: Float,
        viewProjection: simd_float4x4,
        width: Int,
        height: Int
    ) -> ProjectedPixelBounds {
        let samples = [
            center + Vector3(-radius, -radius, -radius),
            center + Vector3(radius, -radius, -radius),
            center + Vector3(-radius, radius, -radius),
            center + Vector3(radius, radius, -radius),
            center + Vector3(-radius, -radius, radius),
            center + Vector3(radius, -radius, radius),
            center + Vector3(-radius, radius, radius),
            center + Vector3(radius, radius, radius)
        ]

        var minX = Float.greatestFiniteMagnitude
        var maxX = -Float.greatestFiniteMagnitude
        var minY = Float.greatestFiniteMagnitude
        var maxY = -Float.greatestFiniteMagnitude
        var projectedCount = 0

        for sample in samples {
            guard let pixel = projectToPixel(
                sample,
                viewProjection: viewProjection,
                width: width,
                height: height
            ) else {
                continue
            }
            projectedCount += 1
            minX = min(minX, pixel.x)
            maxX = max(maxX, pixel.x)
            minY = min(minY, pixel.y)
            maxY = max(maxY, pixel.y)
        }

        if projectedCount == samples.count {
            return .bounds((minX, maxX, minY, maxY))
        }
        return projectedCount == 0 ? .fullyBehindEyePlane : .straddlesEyePlane
    }

    private func projectToPixel(
        _ point: Vector3,
        viewProjection: simd_float4x4,
        width: Int,
        height: Int
    ) -> SIMD2<Float>? {
        let clip = viewProjection * SIMD4<Float>(point.x, point.y, point.z, 1)
        guard clip.w.isFinite, clip.w > 0.0001 else { return nil }

        let ndc = SIMD2<Float>(clip.x / clip.w, clip.y / clip.w)
        guard ndc.x.isFinite, ndc.y.isFinite else { return nil }
        return SIMD2<Float>(
            (ndc.x * 0.5 + 0.5) * Float(width),
            (0.5 - ndc.y * 0.5) * Float(height)
        )
    }

    private func uploadForwardLightTileHeaders(slot: Int) -> MTLBuffer? {
        uploadForwardValues(forwardLightTileHeaders, into: &forwardLightTileHeaderBuffers[slot])
    }

    private func uploadForwardLightTileIndices(slot: Int) -> MTLBuffer? {
        uploadForwardValues(forwardLightTileIndices, into: &forwardLightTileIndexBuffers[slot])
    }

    /// Writes one unique light version. The first version uses the acquired frame slot; additional
    /// versions in the same frame allocate independently so earlier encoded readers stay immutable.
    func uploadLights(_ lights: [GPULight], frameSlot: Int, reusesSlotBuffer: Bool = true) -> MTLBuffer? {
        let buffer: MTLBuffer?
        if reusesSlotBuffer {
            buffer = uploadForwardValues(lights, into: &forwardLightBuffers[clampedFrameSlot(frameSlot)])
        } else {
            var fresh: MTLBuffer?
            buffer = uploadForwardValues(lights, into: &fresh)
        }
        if buffer != nil { lightRingWriteCount += 1 }
        return buffer
    }

    /// Successful unique light writes since the last read, including exceptional additional versions.
    /// Read-and-clear when the renderer publishes frame stats. Failed allocations do not count.
    func takeLightRingWriteCount() -> Int {
        defer { lightRingWriteCount = 0 }
        return lightRingWriteCount
    }

    private var lightRingWriteCount = 0

    /// Test hook: the per-slot bounds buffer the GPU culling kernel reads (CPU-written each frame).
    func debugLightBoundsBuffer(frameSlot: Int) -> MTLBuffer? {
        forwardLightBoundsBuffers[clampedFrameSlot(frameSlot)]
    }

    private func uploadForwardValues<T>(_ values: [T], into buffer: inout MTLBuffer?) -> MTLBuffer? {
        let byteCount = max(values.count * MemoryLayout<T>.stride, 1)
        if buffer == nil || (buffer?.length ?? 0) < byteCount {
            buffer = device.makeBuffer(length: byteCount, options: [])
        }
        guard let buffer else { return nil }
        values.withUnsafeBytes { bytes in
            guard let source = bytes.baseAddress else { return }
            memcpy(buffer.contents(), source, bytes.count)
        }
        return buffer
    }

}

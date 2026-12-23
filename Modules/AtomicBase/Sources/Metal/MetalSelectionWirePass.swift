import CoreGraphics
import Foundation
import Metal
import MetalKit

/// Snapshot-backed selection feature-edge wire pass.
///
/// Feature-edge buffers are prepared from live meshes on the main actor before rendering. The
/// render path only consumes cached buffers by mesh/version key and can run on the render worker.
final class MetalSelectionWirePass: @unchecked Sendable {
    private struct EdgePositionKey: Hashable, Comparable {
        var x: Int64
        var y: Int64
        var z: Int64

        static func < (lhs: EdgePositionKey, rhs: EdgePositionKey) -> Bool {
            if lhs.x != rhs.x { return lhs.x < rhs.x }
            if lhs.y != rhs.y { return lhs.y < rhs.y }
            return lhs.z < rhs.z
        }
    }

    private struct EdgeKey: Hashable {
        var a: EdgePositionKey
        var b: EdgePositionKey

        init(_ first: EdgePositionKey, _ second: EdgePositionKey) {
            if first < second {
                a = first
                b = second
            } else {
                a = second
                b = first
            }
        }
    }

    private struct EdgeInfo {
        var start: Vector3
        var end: Vector3
        var faceNormals: [Vector3] = []
    }

    private struct WireBuffers {
        /// `nil` when this mesh/angle has no feature edges. The entry is still cached so a smooth
        /// selection stays a cache hit instead of re-extracting the O(triangles) adjacency each frame.
        var vertexBuffer: MTLBuffer?
        var vertexCount: Int
        var memoryByteCount: Int
        var contentVersion: UInt64
    }

    private struct WireCacheKey: Hashable {
        var meshID: UUID
        var contentVersion: UInt64
        var featureAngleKey: Int

        init(meshID: UUID, contentVersion: UInt64, featureAngleDegrees: Float) {
            self.meshID = meshID
            self.contentVersion = contentVersion
            self.featureAngleKey = Int((featureAngleDegrees * 100).rounded())
        }
    }

    private let device: MTLDevice
    private let bufferCacheLock = NSLock()
    private var pipeline: MTLRenderPipelineState?
    private var depthReadOnlyState: MTLDepthStencilState?
    private var depthAlwaysReadOnlyState: MTLDepthStencilState?
    private var bufferCache: [WireCacheKey: WireBuffers] = [:]

    /// Test seam: counts how many times the O(triangles) feature-edge adjacency was extracted.
    /// A static selection must hit the cache, so this stays constant across frames. Guarded by
    /// `bufferCacheLock` because extraction happens inside the locked cache-miss path.
    private var featureEdgeExtractionCountStorage = 0

    init(device: MTLDevice) {
        self.device = device
    }

    /// Number of full feature-edge extractions performed so far (see
    /// `featureEdgeExtractionCountStorage`). Exposed for cache-hit regression tests.
    var featureEdgeExtractionCount: Int {
        bufferCacheLock.lock()
        defer { bufferCacheLock.unlock() }
        return featureEdgeExtractionCountStorage
    }

    var memoryByteCount: Int {
        bufferCacheLock.lock()
        defer { bufferCacheLock.unlock() }
        return bufferCache.values.reduce(0) { $0 + $1.memoryByteCount }
    }

    @MainActor
    func configure(library: MTLLibrary, view: MTKView) throws {
        try configure(library: library, formats: MetalViewFormats(view: view))
    }

    func configure(library: MTLLibrary, formats: MetalViewFormats) throws {
        pipeline = try MetalPipelineFactory.makeSelectionWirePipelineState(
            device: device,
            library: library,
            colorPixelFormat: formats.colorPixelFormat,
            depthPixelFormat: formats.depthStencilPixelFormat
        )
        depthReadOnlyState = MetalPipelineFactory.makeDepthReadOnlyState(device: device)
        depthAlwaysReadOnlyState = MetalPipelineFactory.makeDepthAlwaysReadOnlyState(device: device)
    }

    func clearCache() {
        bufferCacheLock.lock()
        defer { bufferCacheLock.unlock() }
        bufferCache.removeAll()
    }

    func pruneBufferCache(retaining activeMeshIDs: Set<UUID>,
                          generations: Set<RenderMeshResourceKey>? = nil) {
        bufferCacheLock.lock()
        defer { bufferCacheLock.unlock() }
        bufferCache = bufferCache.filter { key, _ in
            generations?.contains(RenderMeshResourceKey(meshID: key.meshID, contentVersion: key.contentVersion))
                ?? activeMeshIDs.contains(key.meshID)
        }
    }

    @MainActor
    func prepareBuffers(for mesh: Mesh, edgeStyle: RendererObjectEdgeStyle) {
        _ = featureEdgeBuffers(for: mesh, edgeStyle: edgeStyle)
    }

    func render(
        settings: RendererObjectOutlineSettings?,
        snapshot: RenderFrameSnapshot,
        frameUniforms: GPUFrameUniforms,
        drawableTexture: MTLTexture,
        depthTexture: MTLTexture?,
        drawableSize: CGSize,
        commandBuffer: MTLCommandBuffer
    ) {
        guard let settings,
              settings.isEnabled,
              !settings.targetIDs.isEmpty,
              let edgeStyle = settings.edgeStyle,
              edgeStyle.isEnabled,
              let depthTexture,
              let pipeline,
              let depthReadOnlyState,
              let depthAlwaysReadOnlyState else {
            return
        }

        // Scan the hot POD array to find selected items by ID, materializing the full snapshot façade
        // only for the (few) matches the wireframe pass actually draws.
        let store = snapshot.visibleItems
        // A smooth mesh has no edges to draw: an encoder for it alone would end without work.
        var wireItems: [(item: RasterRenderItemSnapshot, buffers: WireBuffers)] = []
        for (index, item) in store.hot.enumerated() where settings.targetIDs.contains(item.objectID) {
            let item = RasterRenderItemSnapshot(hot: item, cold: store.cold[index])
            guard let buffers = cachedFeatureEdgeBuffers(for: item.mesh, edgeStyle: edgeStyle),
                  buffers.vertexBuffer != nil, buffers.vertexCount > 0 else { continue }

            wireItems.append((item, buffers))
        }
        guard !wireItems.isEmpty else { return }

        let descriptor = MTLRenderPassDescriptor()
        descriptor.colorAttachments[0].texture = drawableTexture
        descriptor.colorAttachments[0].loadAction = .load
        descriptor.colorAttachments[0].storeAction = .store
        descriptor.depthAttachment.texture = depthTexture
        descriptor.depthAttachment.loadAction = .load
        descriptor.depthAttachment.storeAction = .store

        guard let encoder = commandBuffer.makeRenderCommandEncoder(descriptor: descriptor) else { return }
        encoder.setRenderPipelineState(pipeline)
        encoder.setDepthStencilState(depthState(
            occlusionMode: settings.occlusionMode,
            depthReadOnlyState: depthReadOnlyState,
            depthAlwaysReadOnlyState: depthAlwaysReadOnlyState
        ))
        encoder.setCullMode(.none)
        // No fill-mode set: this is a fresh encoder, whose default is already .fill — a defensive
        // set here is a redundant-state validation warning (feature-sweep wireframe finding).
        encoder.setViewport(MTLViewport(
            originX: 0,
            originY: 0,
            width: Double(drawableSize.width),
            height: Double(drawableSize.height),
            znear: 0,
            zfar: 1
        ))

        var frameUniforms = frameUniforms
        var wireUniforms = GPUSelectionWireUniforms(
            color: SIMD4<Float>(
                edgeStyle.color.x,
                edgeStyle.color.y,
                edgeStyle.color.z,
                edgeStyle.alpha
            )
        )
        encoder.setVertexBytes(&frameUniforms, length: MemoryLayout<GPUFrameUniforms>.stride, index: 1)
        encoder.setFragmentBytes(&wireUniforms, length: MemoryLayout<GPUSelectionWireUniforms>.stride, index: 0)

        for (item, buffers) in wireItems {
            drawWireMesh(item: item, buffers: buffers, encoder: encoder)
        }

        encoder.endEncoding()
    }

    private func depthState(
        occlusionMode: RendererObjectOcclusionMode,
        depthReadOnlyState: MTLDepthStencilState,
        depthAlwaysReadOnlyState: MTLDepthStencilState
    ) -> MTLDepthStencilState {
        switch occlusionMode {
        case .depthTested:
            return depthReadOnlyState
        case .visibleThroughScene:
            return depthAlwaysReadOnlyState
        }
    }

    private func drawWireMesh(
        item: RasterRenderItemSnapshot,
        buffers: WireBuffers,
        encoder: MTLRenderCommandEncoder
    ) {
        encoder.setVertexBuffer(buffers.vertexBuffer, offset: 0, index: 0)
        for transform in item.copyTransforms {
            var drawUniforms = GPUDrawUniforms(model: transform.world.metalSIMD, normalMatrix: transform.normal)
            encoder.setVertexBytes(&drawUniforms, length: MemoryLayout<GPUDrawUniforms>.stride, index: 2)
            encoder.drawPrimitives(type: .line, vertexStart: 0, vertexCount: buffers.vertexCount)
        }
    }

    private func cachedFeatureEdgeBuffers(
        for key: RenderMeshResourceKey,
        edgeStyle: RendererObjectEdgeStyle
    ) -> WireBuffers? {
        let cacheKey = WireCacheKey(meshID: key.meshID, contentVersion: key.contentVersion, featureAngleDegrees: edgeStyle.featureAngleDegrees)
        bufferCacheLock.lock()
        defer { bufferCacheLock.unlock() }
        guard let cached = bufferCache[cacheKey], cached.contentVersion == key.contentVersion else {
            return nil
        }
        return cached
    }

    @MainActor
    private func featureEdgeBuffers(
        for mesh: Mesh,
        edgeStyle: RendererObjectEdgeStyle
    ) -> WireBuffers? {
        let cacheKey = WireCacheKey(meshID: mesh.id, contentVersion: mesh.contentVersion, featureAngleDegrees: edgeStyle.featureAngleDegrees)
        bufferCacheLock.lock()
        defer { bufferCacheLock.unlock() }
        if let cached = bufferCache[cacheKey], cached.contentVersion == mesh.contentVersion {
            return cached
        }

        featureEdgeExtractionCountStorage += 1
        let vertices = makeFeatureEdgeVertices(for: mesh, featureAngleDegrees: edgeStyle.featureAngleDegrees)

        // Cache the empty result too: a smooth mesh with no feature edges at this angle would
        // otherwise re-run the O(triangles) adjacency build every frame on the main-thread render
        // path, because nothing was ever stored to hit against.
        guard !vertices.isEmpty else {
            let empty = WireBuffers(vertexBuffer: nil, vertexCount: 0, memoryByteCount: 0, contentVersion: mesh.contentVersion)
            bufferCache[cacheKey] = empty
            return empty
        }

        let byteCount = vertices.count * MemoryLayout<GPUSelectionWireVertex>.stride
        guard let buffer = device.makeBuffer(bytes: vertices, length: byteCount, options: .storageModeShared) else {
            return nil
        }

        let buffers = WireBuffers(
            vertexBuffer: buffer,
            vertexCount: vertices.count,
            memoryByteCount: buffer.length,
            contentVersion: mesh.contentVersion
        )
        bufferCache[cacheKey] = buffers
        return buffers
    }

    @MainActor
    private func makeFeatureEdgeVertices(
        for mesh: Mesh,
        featureAngleDegrees: Float
    ) -> [GPUSelectionWireVertex] {
        let vertices = mesh.deformedVertices
        let triangleIndices = mesh.indices.isEmpty
            ? Array(0..<vertices.count)
            : mesh.indices.map(Int.init)
        guard triangleIndices.count >= 3 else { return [] }

        var edges: [EdgeKey: EdgeInfo] = [:]
        let cosineThreshold = cos(featureAngleDegrees * .pi / 180)

        var index = 0
        while index + 2 < triangleIndices.count {
            let i0 = triangleIndices[index]
            let i1 = triangleIndices[index + 1]
            let i2 = triangleIndices[index + 2]
            index += 3

            guard i0 < vertices.count,
                  i1 < vertices.count,
                  i2 < vertices.count else {
                continue
            }

            let p0 = vertices[i0].position
            let p1 = vertices[i1].position
            let p2 = vertices[i2].position
            let faceNormal = Vector3.cross(p1 - p0, p2 - p0).normalized()
            guard faceNormal.length() > 0 else { continue }

            addEdge(from: p0, to: p1, faceNormal: faceNormal, edges: &edges)
            addEdge(from: p1, to: p2, faceNormal: faceNormal, edges: &edges)
            addEdge(from: p2, to: p0, faceNormal: faceNormal, edges: &edges)
        }

        var lineVertices: [GPUSelectionWireVertex] = []
        lineVertices.reserveCapacity(edges.count * 2)

        for edge in edges.values where shouldRender(edge: edge, cosineThreshold: cosineThreshold) {
            lineVertices.append(GPUSelectionWireVertex(position: SIMD3<Float>(edge.start.x, edge.start.y, edge.start.z)))
            lineVertices.append(GPUSelectionWireVertex(position: SIMD3<Float>(edge.end.x, edge.end.y, edge.end.z)))
        }

        return lineVertices
    }

    private func addEdge(
        from start: Vector3,
        to end: Vector3,
        faceNormal: Vector3,
        edges: inout [EdgeKey: EdgeInfo]
    ) {
        let startKey = positionKey(for: start)
        let endKey = positionKey(for: end)
        guard startKey != endKey else { return }

        let key = EdgeKey(startKey, endKey)
        if var edge = edges[key] {
            edge.faceNormals.append(faceNormal)
            edges[key] = edge
        } else {
            edges[key] = EdgeInfo(start: start, end: end, faceNormals: [faceNormal])
        }
    }

    private func shouldRender(edge: EdgeInfo, cosineThreshold: Float) -> Bool {
        guard edge.faceNormals.count > 1 else { return true }

        for firstIndex in edge.faceNormals.indices {
            for secondIndex in edge.faceNormals.indices where secondIndex > firstIndex {
                let dot = Vector3.dot(edge.faceNormals[firstIndex], edge.faceNormals[secondIndex])
                if dot < cosineThreshold {
                    return true
                }
            }
        }
        return false
    }

    private func positionKey(for position: Vector3) -> EdgePositionKey {
        let scale: Float = 100_000
        return EdgePositionKey(
            x: Int64((position.x * scale).rounded()),
            y: Int64((position.y * scale).rounded()),
            z: Int64((position.z * scale).rounded())
        )
    }
}

// atomic-feature: geometry.mesh_pipeline

//
//  Mesh.swift
//  AtomicBase
//
//  Created by Artem Shuba on 31/08/2025.
//

import Foundation
import os

/// Geometry data: a vertex buffer with optional `UInt32` indices. Identified by a stable ``id``
/// and opaque content generations so the renderer can distinguish independently edited value copies.
/// All stored data is Sendable value state; sharing copies across actors does not share mutable geometry.
///
/// - Important: **Triangle winding is counter-clockwise = front-facing.** The renderer sets
///   `frontFacing = .counterClockwise` and materials default to ``MaterialCullMode/back``, so wind
///   each triangle counter-clockwise as seen from *outside* the surface — i.e. from the side its
///   geometric/vertex normal points toward. Clockwise triangles are treated as back faces and culled,
///   which makes a closed solid render inside-out or disappear. See ``Primitives`` for reference
///   outward-facing geometry, and ``MaterialCullMode`` to opt a genuinely two-sided surface out of
///   culling instead of fighting the winding.
public struct Mesh: Sendable {
    /// Names the geometry of a lightmapped mesh for another to read its light.
    public struct LightmapSource: Hashable, Sendable {
        /// The source's ``Mesh/id``.
        public let meshID: UUID
        /// The source's ``Mesh/contentVersion``.
        public let contentVersion: UInt64

        /// Names `mesh` as it is now.
        public init(_ mesh: Mesh) {
            meshID = mesh.id
            contentVersion = mesh.contentVersion
        }
    }

    /// Logical asset identity. GPU resources additionally require the content generation.
    public let id: UUID
    /// Vertex data. Assigning a new array recomputes ``bounds`` and bumps ``contentVersion`` once.
    ///
    /// While the mesh has a ``deformation`` these are its rest vertices, and ``deformedVertices`` the ones
    /// it is drawn with. Editing them ends the deformation.
    ///
    /// - Important: This `didSet` fires on *every* assignment, including element-wise writes such as
    ///   `mesh.vertices[i] = v` (which Swift lowers to a full get/set of the array). Editing many
    ///   vertices one at a time therefore recomputes the bounding box and bumps the content version —
    ///   which invalidates the cached GPU buffers and forces a re-upload — for each element, making a
    ///   loop of element writes O(n²) in bounds work and re-uploads. To edit several vertices in one
    ///   pass, use ``mutateVertices(_:)`` so the bounds recompute, version bump, and GPU-upload
    ///   invalidation happen exactly once after all edits.
    public var vertices: [Vertex] {
        get { storedVertices }
        set {
            storedVertices = newValue
            refreshAfterGeometryChange()
        }
    }
    /// Triangle indices into ``vertices``; empty means non-indexed (sequential triples). Each triangle
    /// must be wound **counter-clockwise as seen from outside** (see the winding note on ``Mesh``);
    /// clockwise triangles are back faces and are culled by the default ``MaterialCullMode/back``.
    ///
    /// - Important: Like ``vertices``, this setter runs on every assignment, including element-wise
    ///   writes. To edit many indices in one pass without bumping ``contentVersion`` per element, use
    ///   ``mutateIndices(_:)``.
    public var indices: [UInt32] {
        get { storedIndices }
        set {
            storedIndices = newValue
            refreshAfterTopologyChange()
        }
    }
    /// Object-space bounds enclosing the current vertices, or `nil` when empty.
    public private(set) var bounds: AxisAlignedBoundingBox?
    /// Process-local, collision-free identity of these vertex/index contents. Unchanged copies share
    /// it; independent construction or mutation receives a new generation. Prepared ``MeshAsset``
    /// values preserve their proven source generation when materialized. Compare for equality, never
    /// assume zero-based counters or consecutive values. Generations are not persistent asset IDs.
    public private(set) var contentVersion: UInt64
    /// Changes only when vertex data changes. Render backends use this to avoid rewriting an
    /// unchanged vertex buffer when only topology is edited.
    public private(set) var vertexContentVersion: UInt64
    /// Changes only when the index array changes. Streaming meshes commonly deform every frame while
    /// retaining fixed topology; this lets a renderer keep their index buffers byte-for-byte intact.
    public private(set) var topologyContentVersion: UInt64
    /// Whether the scene lightmap bakes this mesh: its vertices' `uv1` hold non-overlapping charts laid out
    /// in metres (``withLightmapCharts(gap:)`` writes them). The realtime renderer gives each such
    /// mesh a place in its lightmap atlas when ``RendererLightmapSettings`` is on. Default `false`.
    public var isLightmapped = false
    /// The lightmapped mesh whose place in the atlas this one reads, for a mesh drawn in another's place
    /// (``readingLightmap(of:)`` sets it with the `uv1` it needs). `nil`, the default: its own place, if any.
    public var lightmapSource: LightmapSource?

    /// The deformation the mesh is drawn with, or `nil` for one drawn as ``vertices`` stand. Set by
    /// ``deform(with:parameters:bounds:)``.
    public private(set) var deformation: MeshDeformation?

    /// Backing storage for ``vertices``; edited directly by the batch API so element-wise mutation
    /// does not run the ``vertices`` setter's recompute/bump per element.
    private var storedVertices: [Vertex]
    /// Backing storage for ``indices``; see ``storedVertices``.
    private var storedIndices: [UInt32]

    private static let generationCounter = OSAllocatedUnfairLock(initialState: UInt64(0))

    /// Synchronization protects only generation allocation, never geometry work. Exhaustion traps
    /// before an identity can repeat, including across independent producers and value-copy branches.
    static func nextContentGeneration() -> UInt64 {
        generationCounter.withLock { value in
            precondition(value < UInt64.max, "Mesh content generation space exhausted")
            value += 1
            return value
        }
    }

    /// Creates independently owned geometry with fresh runtime generations, even when `id` matches
    /// another mesh. Copy an existing value to retain its generation and share unchanged resources.
    public init(id: UUID = UUID(), vertices: [Vertex], indices: [UInt32] = []) {
        let generation = Self.nextContentGeneration()
        self.init(id: id, vertices: vertices, indices: indices,
                  runtimeGeneration: generation, topologyGeneration: generation)
    }

    /// Source-compatible initializer for an authored vertex generation. The scalar is a producer
    /// hint, not proof that arbitrary bytes from two producers are identical; runtime identity is
    /// allocated independently. Use ``KeyframedMesh`` for stable repeated animation sampling, or
    /// retain/copy the returned `Mesh` instead of reconstructing it each frame.
    ///
    /// - Important: `contentVersion` is no longer equal to `vertexGeneration`. Existing callers compile,
    ///   but comparing generations with frame indices or assuming topology version zero is invalid.
    public init(id: UUID, vertices: [Vertex], indices: [UInt32] = [], vertexGeneration: UInt64) {
        self.init(id: id, vertices: vertices, indices: indices)
    }

    /// Only immutable animation resources may replay previously allocated identities with their
    /// original bytes. This initializer is deliberately not a public arbitrary-generation API.
    init(id: UUID, vertices: [Vertex], indices: [UInt32],
         runtimeGeneration: UInt64, topologyGeneration: UInt64) {
        self.id = id
        self.storedVertices = vertices
        self.storedIndices = indices
        self.bounds = AxisAlignedBoundingBox.enclosing(vertices: vertices)
        self.contentVersion = runtimeGeneration
        self.vertexContentVersion = runtimeGeneration
        self.topologyContentVersion = topologyGeneration
    }

    /// Only MeshAsset may replay prepared source identity with its exact immutable bytes/bounds.
    /// Public independent construction still allocates fresh generations; logical IDs are insufficient.
    init(id: UUID, vertices: [Vertex], indices: [UInt32], preparedBounds: AxisAlignedBoundingBox?,
         contentVersion: UInt64, vertexContentVersion: UInt64, topologyContentVersion: UInt64) {
        self.id = id
        storedVertices = vertices
        storedIndices = indices
        bounds = preparedBounds
        self.contentVersion = contentVersion
        self.vertexContentVersion = vertexContentVersion
        self.topologyContentVersion = topologyContentVersion
    }

    /// Recomputes ``bounds`` from the current vertices and bumps ``contentVersion`` once.
    private mutating func refreshAfterGeometryChange() {
        deformation = nil
        bounds = AxisAlignedBoundingBox.enclosing(vertices: storedVertices)
        let generation = Self.nextContentGeneration()
        vertexContentVersion = generation
        contentVersion = generation
    }

    /// Bumps the aggregate and topology-only versions after an index edit.
    private mutating func refreshAfterTopologyChange() {
        let generation = Self.nextContentGeneration()
        topologyContentVersion = generation
        contentVersion = generation
    }

    /// Edits the vertex array in one batch, recomputing ``bounds`` and bumping ``contentVersion``
    /// exactly once after `body` returns — regardless of how many elements the closure touches.
    ///
    /// Semantically identical to reading ``vertices``, replacing it with a fully rebuilt array, and
    /// assigning it back: the result is one bounds recompute, one content-version bump, and one GPU
    /// buffer invalidation. The closure receives the vertices as `inout`, so element-wise writes,
    /// `append`, `removeAll`, etc. all avoid the per-assignment setter on ``vertices``.
    ///
    /// - Parameter body: A closure that mutates the vertex array in place. Its return value is
    ///   forwarded to the caller.
    /// - Returns: Whatever `body` returns.
    /// - Performance: Prefer this over a loop of `mesh.vertices[i] = …` writes: each such write
    ///   triggers the ``vertices`` setter, so an element-wise loop is O(n²) in bounds work and
    ///   re-uploads. This batch API keeps that work O(n).
    @discardableResult
    public mutating func mutateVertices<R>(_ body: (inout [Vertex]) throws -> R) rethrows -> R {
        // Edit the backing store directly so the closure's element writes never run the `vertices`
        // setter. Recompute bounds and bump the content version exactly once after `body` returns
        // (including when it throws), matching a single whole-array assignment.
        defer { refreshAfterGeometryChange() }
        return try body(&storedVertices)
    }

    /// Edits the vertex array in one batch while installing bounds supplied by a streaming geometry
    /// producer. This avoids an additional O(vertexCount) bounds scan when the producer already has a
    /// cheap conservative bound (for example, a skinned skeleton's joint bounds expanded by its
    /// maximum bind radius).
    ///
    /// - Important: `conservativeBounds` must enclose every resulting vertex. Bounds that are too
    ///   small can make culling or picking reject visible geometry. Pass `nil` only when the resulting
    ///   vertex array is empty.
    /// - Note: Like ``mutateVertices(_:)``, this bumps ``contentVersion`` exactly once, including when
    ///   `body` throws.
    @discardableResult
    public mutating func mutateVertices<R>(
        conservativeBounds: AxisAlignedBoundingBox?,
        _ body: (inout [Vertex]) throws -> R
    ) rethrows -> R {
        defer {
            deformation = nil
            bounds = conservativeBounds
            let generation = Self.nextContentGeneration()
            vertexContentVersion = generation
            contentVersion = generation
        }
        return try body(&storedVertices)
    }

    /// Draws the mesh with the vertices `deformer` computes for `parameters`, keeping its identity, its
    /// indices and their GPU buffer. Bumps ``contentVersion`` once.
    ///
    /// The renderer computes the vertices on the GPU before the frame's first pass. ``vertices`` becomes the
    /// deformer's rest vertices; ``deformedVertices`` computes the drawn ones on the CPU for whoever needs them.
    ///
    /// - Parameter bounds: Encloses every deformed vertex. Bounds that are too small make culling and picking
    ///   lose visible geometry. Pass `nil` only when there are no vertices.
    /// - Performance: O(1), whatever the vertex count.
    public mutating func deform(with deformer: MeshDeformer, parameters: [SIMD4<Float>],
                                bounds: AxisAlignedBoundingBox?) {
        storedVertices = deformer.restVertices
        deformation = MeshDeformation(deformer: deformer, parameters: parameters)
        self.bounds = bounds
        let generation = Self.nextContentGeneration()
        vertexContentVersion = generation
        contentVersion = generation
    }

    /// The vertices the mesh is drawn with: ``vertices``, or what its ``deformation`` makes of them.
    /// - Performance: O(1) without a deformation. With one it runs on the CPU at every access, so keep the
    ///   result rather than indexing into the property.
    public var deformedVertices: [Vertex] {
        deformation?.evaluateVertices() ?? storedVertices
    }

    /// Edits the index array in one batch, bumping ``contentVersion`` exactly once after `body`
    /// returns — regardless of how many elements the closure touches.
    ///
    /// Semantically identical to reading ``indices``, replacing it, and assigning it back: one
    /// content-version bump and one GPU buffer invalidation. The closure receives the indices as
    /// `inout`, so element-wise writes avoid the per-assignment setter on ``indices``.
    ///
    /// - Parameter body: A closure that mutates the index array in place. Its return value is
    ///   forwarded to the caller.
    /// - Returns: Whatever `body` returns.
    /// - Performance: Prefer this over a loop of `mesh.indices[i] = …` writes, each of which bumps
    ///   ``contentVersion`` and invalidates the cached GPU index buffer.
    @discardableResult
    public mutating func mutateIndices<R>(_ body: (inout [UInt32]) throws -> R) rethrows -> R {
        // Edit the backing store directly; bump the content version exactly once after `body` returns.
        defer { refreshAfterTopologyChange() }
        return try body(&storedIndices)
    }
}

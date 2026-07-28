// atomic-feature: geometry.mesh_pipeline

//
//  Mesh.swift
//  AtomicBase
//
//  Created by Artem Shuba on 31/08/2025.
//

import Foundation

/// Geometry data: a vertex buffer with optional `UInt32` indices. Identified by a stable ``id``
/// and monotonic content versions so the renderer can cache GPU buffers and detect in-place edits.
///
/// - Important: **Triangle winding is counter-clockwise = front-facing.** The renderer sets
///   `frontFacing = .counterClockwise` and materials default to ``MaterialCullMode/back``, so wind
///   each triangle counter-clockwise as seen from *outside* the surface — i.e. from the side its
///   geometric/vertex normal points toward. Clockwise triangles are treated as back faces and culled,
///   which makes a closed solid render inside-out or disappear. See ``Primitives`` for reference
///   outward-facing geometry, and ``MaterialCullMode`` to opt a genuinely two-sided surface out of
///   culling instead of fighting the winding.
public struct Mesh {
    /// Stable identity used as the GPU buffer cache key.
    public let id: UUID
    /// Vertex data. Assigning a new array recomputes ``bounds`` and bumps ``contentVersion`` once.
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
    /// - Important: Like ``vertices``, this `didSet` fires on every assignment, including element-wise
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
    /// Cache key component for GPU resources: `id` is stable mesh identity, while
    /// `contentVersion` changes whenever vertices or indices are mutated in place.
    public private(set) var contentVersion: UInt64 = 0
    /// Changes only when vertex data changes. Render backends use this to avoid rewriting an
    /// unchanged vertex buffer when only topology is edited.
    public private(set) var vertexContentVersion: UInt64 = 0
    /// Changes only when the index array changes. Streaming meshes commonly deform every frame while
    /// retaining fixed topology; this lets a renderer keep their index buffers byte-for-byte intact.
    public private(set) var topologyContentVersion: UInt64 = 0

    /// Backing storage for ``vertices``; edited directly by the batch API so element-wise mutation
    /// does not run the ``vertices`` setter's recompute/bump per element.
    private var storedVertices: [Vertex]
    /// Backing storage for ``indices``; see ``storedVertices``.
    private var storedIndices: [UInt32]

    /// Creates a mesh from vertices and optional `UInt32` indices.
    public init(id: UUID = UUID(), vertices: [Vertex], indices: [UInt32] = []) {
        self.id = id
        self.storedVertices = vertices
        self.storedIndices = indices
        self.bounds = AxisAlignedBoundingBox.enclosing(vertices: vertices)
    }

    /// Creates a mesh that presents an explicit vertex *generation* instead of counting mutations from
    /// zero — the shape a sampled animation frame needs.
    ///
    /// A resource such as ``KeyframedMesh`` produces a fresh `Mesh` value per frame while keeping one
    /// `id`. Built through the ordinary initializer every frame would report ``contentVersion`` `0`, so
    /// consumers keyed on `(id, contentVersion)` — the GPU mesh-buffer cache, the ray-tracing
    /// bottom-level-structure cache — would see "unchanged" and keep showing frame 0. Passing the frame
    /// index as `vertexGeneration` makes each frame distinct while ``topologyContentVersion`` stays `0`,
    /// which is the signal that per-vertex correspondence survives the advance.
    ///
    /// - Important: Generations only need to *differ* between different contents; they are compared for
    ///   equality, not ordering. Re-sampling the same frame legitimately reproduces the same generation.
    public init(id: UUID, vertices: [Vertex], indices: [UInt32] = [], vertexGeneration: UInt64) {
        self.id = id
        self.storedVertices = vertices
        self.storedIndices = indices
        self.bounds = AxisAlignedBoundingBox.enclosing(vertices: vertices)
        self.vertexContentVersion = vertexGeneration
        self.contentVersion = vertexGeneration
    }

    /// Recomputes ``bounds`` from the current vertices and bumps ``contentVersion`` once.
    private mutating func refreshAfterGeometryChange() {
        bounds = AxisAlignedBoundingBox.enclosing(vertices: storedVertices)
        vertexContentVersion &+= 1
        contentVersion &+= 1
    }

    /// Bumps the aggregate and topology-only versions after an index edit.
    private mutating func refreshAfterTopologyChange() {
        topologyContentVersion &+= 1
        contentVersion &+= 1
    }

    /// Edits the vertex array in one batch, recomputing ``bounds`` and bumping ``contentVersion``
    /// exactly once after `body` returns — regardless of how many elements the closure touches.
    ///
    /// Semantically identical to reading ``vertices``, replacing it with a fully rebuilt array, and
    /// assigning it back: the result is one bounds recompute, one content-version bump, and one GPU
    /// buffer invalidation. The closure receives the vertices as `inout`, so element-wise writes,
    /// `append`, `removeAll`, etc. all avoid the per-assignment `didSet` on ``vertices``.
    ///
    /// - Parameter body: A closure that mutates the vertex array in place. Its return value is
    ///   forwarded to the caller.
    /// - Returns: Whatever `body` returns.
    /// - Performance: Prefer this over a loop of `mesh.vertices[i] = …` writes: each such write
    ///   triggers the ``vertices`` `didSet`, so an element-wise loop is O(n²) in bounds work and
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
            bounds = conservativeBounds
            vertexContentVersion &+= 1
            contentVersion &+= 1
        }
        return try body(&storedVertices)
    }

    /// Edits the index array in one batch, bumping ``contentVersion`` exactly once after `body`
    /// returns — regardless of how many elements the closure touches.
    ///
    /// Semantically identical to reading ``indices``, replacing it, and assigning it back: one
    /// content-version bump and one GPU buffer invalidation. The closure receives the indices as
    /// `inout`, so element-wise writes avoid the per-assignment `didSet` on ``indices``.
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

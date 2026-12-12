//
//  Component.swift
//  AtomicBase
//
//  Created by Artem Shuba on 25/11/2025.
//

import Foundation

/// A unit of behavior or data attached to a ``Node``. The node owns the component; `node` is set
/// by ``Node/addComponent(_:)`` and cleared on removal. Override ``update(deltaTime:)`` for
/// per-frame behavior.
@MainActor
public protocol Component: AnyObject {
    /// The owning node, or `nil` while detached. Managed by ``Node``.
    var node: Node? { get set }
    /// Called once per fixed update step while attached. Default implementation does nothing.
    func update(deltaTime: Float)
    /// Whether ``update(deltaTime:)`` must be called each fixed step.
    ///
    /// ``Scene`` collects the components that answer `true` once per content revision and ticks that
    /// list, so a scene of mostly-inert content costs update time proportional to what actually
    /// behaves rather than to node count. Purely declarative components — geometry, lights, cameras —
    /// answer `false`.
    ///
    /// Defaults to `true`, so a component that does not think about this keeps being ticked. Answer
    /// `false` only when ``update(deltaTime:)`` genuinely does nothing; a component that answers
    /// `false` and then relies on being ticked will silently never run.
    ///
    /// - Important: Read when the scene rebuilds its tick list (on a content-revision change), not
    ///   every step. It must be a stable property of the type, not per-frame state — to start or stop
    ///   behaving at runtime, gate the work inside ``update(deltaTime:)``.
    var wantsFixedUpdate: Bool { get }
}

/// A ``Component`` that wants a callback when it is attached to a node.
public protocol ComponentAttachable: Component {
    /// Called by ``Node/addComponent(_:)`` after the component is attached.
    func onAttach()
}

/// A ``Component`` that wants a callback when it is removed from a node.
public protocol ComponentDetachable: Component {
    /// Called by ``Node/removeComponent(_:)`` before the component is detached.
    func onDetach()
}

extension Component {
    /// Default no-op fixed-step update.
    public func update(deltaTime: Float) {}

    /// Ticked by default: a component that has not opted out keeps its previous behavior exactly.
    public var wantsFixedUpdate: Bool { true }
}

/// Draw ordering bucket for meshes. Layers are drawn in declaration order so background surfaces
/// sit behind viewport helpers and regular geometry, while foreground surfaces draw after the world.
public enum MeshRenderLayer: Int, Sendable, Equatable {
    /// Editor/background surfaces rendered before viewport helpers and regular scene geometry.
    case background
    /// Regular scene geometry rendered over background surfaces and viewport helpers.
    case main
    /// Camera-facing foreground geometry rendered after the world. Use this for meshes that should
    /// not clip against world depth, such as first-person foreground props or tools.
    ///
    /// Foreground meshes are intentionally excluded from default world picking, shadow-caster lists,
    /// and non-raster/path-tracing scene geometry. Keep scene-affecting meshes in ``main``.
    case foreground
}

/// One distance-keyed level of detail for a ``MeshComponent``. The level is selected when the camera is
/// at least ``minDistance`` away from the mesh (until a farther level applies). ``MeshComponent/mesh`` is
/// the implicit highest-detail level (LOD0), used when nearer than every level.
public struct MeshLODLevel {
    /// Camera distance (world units) at or beyond which this coarser level becomes active.
    public var minDistance: Float
    /// Geometry drawn at this level.
    public var mesh: Mesh

    /// Creates a level of detail active from ``minDistance`` outward.
    public init(minDistance: Float, mesh: Mesh) {
        self.minDistance = max(0, minDistance)
        self.mesh = mesh
    }
}

/// Makes a node renderable: it pairs a ``Mesh`` with an optional ``Material`` and drawing options.
public class MeshComponent: Component {
    /// Purely declarative: it carries data the renderer reads, and never behaves per step.
    public var wantsFixedUpdate: Bool { false }

    /// Node this component is attached to.
    public weak var node: Node?
    /// Geometry to render. Assigning a new mesh invalidates the cached world bounds.
    public var mesh: Mesh {
        didSet {
            cachedWorldBounds = nil
            cachedWorldBoundsNode = nil
            cachedWorldBoundsMeshID = nil
            cachedWorldBoundsTransformVersion = nil
            if mesh.id == oldValue.id {
                // A stable-ID mesh is an in-place geometry generation, not a structural scene edit.
                // Keep the render-index topology and refresh only this entry's mesh/bounds.
                Node.bumpGeometryRevision(for: node)
            } else {
                Node.bumpContentRevision(for: node)
            }
        }
    }
    /// Surface material; `nil` falls back to the renderer's default material.
    public var material: Material? {
        didSet { Node.bumpContentRevision(for: node) }
    }
    /// Whether viewport picking can select this mesh.
    public var isSelectable: Bool {
        didSet { Node.bumpContentRevision(for: node) }
    }
    /// Draw-order bucket (see ``MeshRenderLayer``).
    public var renderLayer: MeshRenderLayer {
        didSet {
            if renderLayer == .foreground, oldValue != .foreground {
                isSelectable = false
                castsShadows = false
                contributesToPathTracing = false
            }
            Node.bumpContentRevision(for: node)
        }
    }
    /// Whether this mesh casts raster shadows, including ray-traced ones. Disabling shadow casting
    /// keeps the mesh available to reflections and path tracing. Receivers that never cast — large ground planes, floor
    /// slabs — should set this `false`: they still *receive* shadows (the forward pass samples the
    /// shadow map for every fragment), but excluding them from the caster set keeps the directional
    /// shadow fit tight to the real occluders, so a given bias stays small in world space instead
    /// of being stretched into peter-panning by a huge ground plane.
    public var castsShadows: Bool {
        didSet { Node.bumpContentRevision(for: node) }
    }
    /// Whether this mesh contributes to non-raster scene geometry (path tracing / RT acceleration).
    ///
    /// Foreground meshes default to `false`, so camera-attached foreground props do not invalidate
    /// or enter world acceleration structures. Set this to `true` only for foreground geometry that
    /// should physically exist in ray-traced world queries.
    public var contributesToPathTracing: Bool {
        didSet { Node.bumpContentRevision(for: node) }
    }

    /// Whether this mesh ignores the scene's ``Scene/clipPlane`` and renders whole even when a cut is
    /// active. Set `true` for presentation ground/podium, helper, or reference geometry that should not
    /// be sliced. Default `false` (the mesh participates in the cut). The ``MeshRenderLayer/background``
    /// layer is always excluded from the cut regardless of this flag.
    ///
    /// The flag is a generic opt-out with no domain meaning; it only affects the raster clip path and
    /// is a no-op when the scene has no clip plane.
    public var ignoresClipPlane: Bool {
        didSet { Node.bumpContentRevision(for: node) }
    }

    /// Whether this mesh only casts shadows: it draws into the shadow maps (when ``castsShadows``) but
    /// not into the camera's view — the forward pass, the depth prepass, motion vectors and occlusion.
    /// The ray-traced and path-traced scene keeps it (unless ``contributesToPathTracing`` is off): the
    /// path tracer's camera rays pass through it, every other ray meets it, so it shadows and bounces
    /// light there as well. For geometry a host hides from view whose effect on the light should stay,
    /// such as an occluder cut away to show what is behind it. Default
    /// `false`. Picking is separate: set ``isSelectable`` as well.
    public var isShadowOnly: Bool = false {
        didSet { Node.bumpContentRevision(for: node) }
    }

    /// The lighting channels this mesh receives: a light lights it only when they share a channel
    /// (``LightingChannels``). Default ``LightingChannels/all``. Realtime raster only.
    public var lightingChannels: LightingChannels = .all {
        didSet { Node.bumpContentRevision(for: node) }
    }

    /// Rasterizer depth offset for this mesh (see ``MeshDepthBias``). Set it on a flat mesh that lies
    /// on or just above another — a decal, a rug — so it wins the depth test instead of fighting the
    /// surface under it. Applies to the camera's depth (forward, depth prepass, motion vectors), never
    /// to shadow maps. Default ``MeshDepthBias/none``.
    ///
    /// - Performance: meshes batch into one instanced draw only with meshes of the same bias, so give
    ///   a family of overlays one shared value rather than per-mesh variations.
    public var depthBias: MeshDepthBias = .none {
        didSet { Node.bumpContentRevision(for: node) }
    }

    /// Optional distance-based levels of detail, coarser than ``mesh``. When non-empty, the renderer
    /// draws the level whose ``MeshLODLevel/minDistance`` is the largest not exceeding the camera
    /// distance, falling back to ``mesh`` (LOD0) when nearer than every level. Empty (default) means
    /// ``mesh`` is always drawn. Generic — works for any mesh (e.g. a `Primitives.cubeSphere` at
    /// decreasing subdivision counts). Distance is measured to the mesh's world-bounds center.
    public var levelsOfDetail: [MeshLODLevel] = [] {
        didSet { Node.bumpContentRevision(for: node) }
    }

    /// The mesh to draw at `cameraDistance`: the coarsest level whose `minDistance <= cameraDistance`, or
    /// ``mesh`` (LOD0) when nearer than every level or no levels are set.
    public func resolvedMesh(forCameraDistance cameraDistance: Float) -> Mesh {
        var chosen = mesh
        var bestDistance = -Float.greatestFiniteMagnitude
        for level in levelsOfDetail where level.minDistance <= cameraDistance && level.minDistance > bestDistance {
            chosen = level.mesh
            bestDistance = level.minDistance
        }
        return chosen
    }

    private var cachedWorldBounds: AxisAlignedBoundingBox?
    private weak var cachedWorldBoundsNode: Node?
    private var cachedWorldBoundsMeshID: UUID?
    private var cachedWorldBoundsTransformVersion: UInt64?

    /// The mesh's axis-aligned bounds in world space, or `nil` if the mesh has none. Cached and
    /// recomputed only when the node's transform or the mesh changes.
    /// Extra object-space reach, added to the mesh bounds before they are transformed to world space.
    ///
    /// Culling and Hi-Z occlusion test the mesh's bounds, which describe the geometry *as authored*.
    /// Anything that moves vertices at draw time — a host shader material with a vertex function
    /// (wind sway, water displacement) — reaches outside them, so at the screen edge the renderer
    /// culls geometry that is in fact still visible, and Hi-Z can occlude it against the wrong
    /// silhouette. Declare the maximum displacement here and the bounds cover it.
    ///
    /// Changing this value refreshes warm spatial-index, snapshot and Hi-Z bounds without changing
    /// mesh content identity or requiring a GPU mesh upload. Hosts must keep the declared reach
    /// conservative when updating custom vertex-shader displacement parameters.
    ///
    /// Units match the mesh's object space and are applied before the node transform, so a scaled node
    /// scales the padding with the geometry. Negative values are clamped to zero. Default `0`.
    ///
    /// - Performance: padding enlarges the culling volume, so an over-generous value keeps
    ///   off-screen work alive. Declare the real amplitude, not a safe-looking round number.
    public var boundsPadding: Float = 0 {
        didSet {
            guard boundsPadding != oldValue else { return }
            boundsPadding = max(0, boundsPadding)
            cachedWorldBounds = nil
            cachedWorldBoundsNode = nil
            cachedWorldBoundsMeshID = nil
            cachedWorldBoundsTransformVersion = nil
            Node.bumpGeometryRevision(for: node)
        }
    }

    public var worldBounds: AxisAlignedBoundingBox? {
        guard let node,
              let localBounds = mesh.bounds else {
            return nil
        }

        if cachedWorldBoundsNode === node,
           cachedWorldBoundsMeshID == mesh.id,
           cachedWorldBoundsTransformVersion == node.worldTransformVersion,
           let cachedWorldBounds {
            return cachedWorldBounds
        }

        let worldBounds = localBounds.expanded(by: boundsPadding).transformed(by: node.worldMatrix)
        cachedWorldBounds = worldBounds
        cachedWorldBoundsNode = node
        cachedWorldBoundsMeshID = mesh.id
        cachedWorldBoundsTransformVersion = node.worldTransformVersion
        return worldBounds
    }
    
    /// Creates a mesh component. See ``castsShadows`` for when to opt large receivers out of the
    /// shadow caster set.
    public init(
        mesh: Mesh,
        material: Material? = nil,
        isSelectable: Bool? = nil,
        castsShadows: Bool? = nil,
        renderLayer: MeshRenderLayer = .main,
        contributesToPathTracing: Bool? = nil,
        ignoresClipPlane: Bool = false,
        depthBias: MeshDepthBias = .none
    ) {
        self.mesh = mesh
        self.material = material
        self.renderLayer = renderLayer
        self.isSelectable = isSelectable ?? (renderLayer != .foreground)
        self.castsShadows = castsShadows ?? (renderLayer != .foreground)
        self.contributesToPathTracing = contributesToPathTracing ?? (renderLayer != .foreground)
        self.ignoresClipPlane = ignoresClipPlane
        self.depthBias = depthBias
    }
}

/// Makes a node a camera. The owning node's transform provides the view; ``projection`` provides
/// the lens (FOV, clip planes, aspect, optical-center offset).
public class CameraComponent: Component {
    /// Purely declarative: it carries data the renderer reads, and never behaves per step.
    public var wantsFixedUpdate: Bool { false }

    /// Node this component is attached to.
    public weak var node: Node?

    /// The projection (lens) parameters and resulting projection matrix.
    public var projection = CameraProjection()

    /// The axis the authored field of view spans (see ``CameraFieldOfViewAxis``).
    public var fieldOfViewAxis: CameraFieldOfViewAxis {
        get { projection.fieldOfViewAxis }
        set { projection.fieldOfViewAxis = newValue }
    }

    /// The authored field of view in degrees, measured along ``fieldOfViewAxis``.
    public var fieldOfViewDegrees: Float {
        get { projection.fieldOfViewDegrees }
        set { projection.fieldOfViewDegrees = newValue }
    }

    /// The authored field of view in radians, measured along ``fieldOfViewAxis``.
    public var fieldOfViewRadians: Float {
        get { projection.fieldOfViewRadians }
        set { projection.fieldOfViewRadians = newValue }
    }

    /// The effective vertical field of view in degrees at the current ``aspect``
    /// (see ``CameraProjection/fieldOfViewYRadians`` for how setting it treats other axes).
    public var fieldOfViewYDegrees: Float {
        get { projection.fieldOfViewYDegrees }
        set { projection.fieldOfViewYDegrees = newValue }
    }

    /// The effective vertical field of view in radians at the current ``aspect``.
    public var fieldOfViewYRadians: Float {
        get { projection.fieldOfViewYRadians }
        set { projection.fieldOfViewYRadians = newValue }
    }

    /// Backward-compatible degree-based alias of ``fieldOfViewYDegrees`` (the effective vertical
    /// field of view).
    public var fov: Float {
        get { fieldOfViewYDegrees }
        set { fieldOfViewYDegrees = newValue }
    }

    /// Near clipping plane distance.
    public var near: Float {
        get { projection.nearClip }
        set { projection.nearClip = newValue }
    }

    /// Far clipping plane distance.
    public var far: Float {
        get { projection.farClip }
        set { projection.farClip = newValue }
    }

    /// Projection aspect ratio (`width / height`).
    public var aspect: Float {
        get { projection.aspectRatio }
        set { projection.aspectRatio = newValue }
    }

    /// Optical-center shift of the projection in clip/NDC units (see `CameraProjection`).
    /// `RenderLoop` derives this from the viewport safe-area insets.
    public var principalPointOffset: SIMD2<Float> {
        get { projection.principalPointOffset }
        set { projection.principalPointOffset = newValue }
    }

    /// Default aperture radius: `0` keeps the camera as an ideal pinhole.
    public nonisolated static let defaultAperture: Float = 0

    /// Default focus distance, in world units.
    public nonisolated static let defaultFocusDistance: Float = 10

    /// Lens aperture **radius, in world units**, driving path-traced depth of field. `0` (the default) is
    /// an ideal pinhole camera: no depth of field, and the path tracer's primary ray is byte-identical to
    /// a classic pinhole ray. Values `> 0` widen the virtual lens disk, so geometry off the focus plane
    /// (see ``focusDistance``) blurs with physically-based bokeh that converges as more samples accumulate.
    /// Only the path tracer consumes this — the raster path ignores it. Negative or non-finite inputs are
    /// sanitized to `0`.
    public var aperture: Float {
        get { _aperture }
        set { _aperture = (newValue.isFinite && newValue > 0) ? newValue : 0 }
    }

    /// Distance from the camera to the sharp focus plane, **in world units**, measured along the view
    /// (forward) axis. Geometry at this distance stays sharp; nearer and farther geometry blurs in
    /// proportion to ``aperture``. Has no effect while ``aperture`` is `0`. Non-positive or non-finite
    /// inputs are sanitized up to ``minimumFocusDistance`` so the thin-lens focus math never divides by
    /// zero.
    public var focusDistance: Float {
        get { _focusDistance }
        set { _focusDistance = (newValue.isFinite && newValue > 0) ? newValue : Self.minimumFocusDistance }
    }

    /// Smallest focus distance the lens accepts; guards the thin-lens divide against zero/negative input.
    public nonisolated static let minimumFocusDistance: Float = 0.001

    private var _aperture: Float = CameraComponent.defaultAperture
    private var _focusDistance: Float = CameraComponent.defaultFocusDistance

    /// The projection matrix derived from ``projection``.
    public var projectionMatrix: Matrix4x4 {
        projection.matrix
    }

    /// The world-to-view matrix (inverse of the owning node's world matrix); identity if detached.
    public var viewMatrix: Matrix4x4 {
        guard let node = node else { return .identity() }
        return node.worldMatrix.inverse
    }
    
    /// Creates a camera component with perspective projection settings.
    public init(
        fieldOfViewYDegrees: Float = CameraProjection.defaultFieldOfViewYDegrees,
        near: Float = CameraProjection.defaultNearClip,
        far: Float = CameraProjection.defaultFarClip,
        aspect: Float = CameraProjection.defaultAspectRatio,
        aperture: Float = CameraComponent.defaultAperture,
        focusDistance: Float = CameraComponent.defaultFocusDistance
    ) {
        self.projection = CameraProjection(
            fieldOfViewYDegrees: fieldOfViewYDegrees,
            aspectRatio: aspect,
            nearClip: near,
            farClip: far
        )
        self.aperture = aperture
        self.focusDistance = focusDistance
    }

    /// Creates a camera component whose field of view is authored along `axis`.
    ///
    /// A `.horizontal` or `.fit` lens keeps `fieldOfViewDegrees` along that axis as the renderer
    /// updates ``aspect`` from the view.
    public convenience init(
        fieldOfViewDegrees: Float,
        axis: CameraFieldOfViewAxis,
        near: Float = CameraProjection.defaultNearClip,
        far: Float = CameraProjection.defaultFarClip,
        aspect: Float = CameraProjection.defaultAspectRatio,
        aperture: Float = CameraComponent.defaultAperture,
        focusDistance: Float = CameraComponent.defaultFocusDistance
    ) {
        self.init(
            near: near,
            far: far,
            aspect: aspect,
            aperture: aperture,
            focusDistance: focusDistance
        )
        self.projection = CameraProjection(
            fieldOfViewDegrees: fieldOfViewDegrees,
            axis: axis,
            aspectRatio: aspect,
            nearClip: near,
            farClip: far
        )
    }

    /// Creates a camera component using the legacy `fov` parameter name.
    public convenience init(
        fov: Float,
        near: Float = CameraProjection.defaultNearClip,
        far: Float = CameraProjection.defaultFarClip,
        aspect: Float = CameraProjection.defaultAspectRatio,
        aperture: Float = CameraComponent.defaultAperture,
        focusDistance: Float = CameraComponent.defaultFocusDistance
    ) {
        self.init(
            fieldOfViewYDegrees: fov,
            near: near,
            far: far,
            aspect: aspect,
            aperture: aperture,
            focusDistance: focusDistance
        )
    }

    /// Sets the projection aspect ratio from a viewport's pixel dimensions.
    public func setAspect(width: Float, height: Float) {
        projection.setAspect(width: width, height: height)
    }
}

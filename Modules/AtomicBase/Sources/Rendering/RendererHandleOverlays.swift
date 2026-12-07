import Foundation
import simd

/// The screen-space marker shape drawn for a manipulation ``Handle``.
///
/// Shapes are **abstract** — a `.dot` is just a filled disc, an `.axisArrow` is a directional stem
/// with an arrowhead. The engine attaches no meaning (translate / rotate / parameter) to a shape; the
/// host chooses a shape that reads well for whatever it maps the handle to. Axis/plane shapes take a
/// world-space direction/normal used only for their on-screen orientation.
public enum HandleShape: Sendable, Equatable {
    /// A filled disc centered on the handle position (a plain grab point).
    case dot
    /// A ring (annulus) centered on the handle position (reads as a rotation grip).
    case ring
    /// A stem-plus-arrowhead pointing along a world-space axis, projected to the screen.
    case axisArrow(Vector3)
    /// A disc stretched, by `amount` from 0 to 1, into an arrow along a world-space axis, projected to the screen: a grab
    /// dot that says which way it is pulled as it is hovered. An axis seen end on stays a disc.
    case stretchArrow(axis: Vector3, amount: Float)
    /// A ring opened, by `amount` from 0 to 1, into an arc with an arrowhead at each end, along the way the handle goes
    /// round the world-space `axis` through `pivot`: a rotation grip that says so as it is hovered.
    case turnArrow(pivot: Vector3, axis: Vector3, amount: Float)
    /// A small square drawn on the plane with the given world-space normal, projected to the screen.
    case planeQuad(Vector3)
}

/// How a ``Handle`` composites against scene depth.
public enum HandleDepthMode: Sendable, Equatable {
    /// Always drawn over scene geometry, regardless of occlusion (default; a handle inside the object
    /// it edits stays clickable).
    case onTop
    /// Drawn over scene geometry but dimmed where it is occluded, so depth still reads. (v1 renders the
    /// same on-top geometry — the fade is applied by the host via ``Handle/color`` when it detects
    /// occlusion; reserved so the contract is stable and a depth-tested variant can land without an API
    /// change.)
    case depthFaded
}

/// Where a ``Handle`` anchors in world space.
///
/// A handle can pin to a **fixed world point**, or bind to a **transform** (a world matrix) plus a
/// local offset so it stays glued to a moving/regenerating object without the host pushing a new world
/// position every frame. The engine recomputes the bound world position each frame from the supplied
/// matrix (see ``Handle/worldPosition``).
public enum HandleAnchor: Sendable, Equatable {
    /// A fixed world-space point.
    case world(Vector3)
    /// A world matrix plus a point expressed in that matrix's local space. The effective world position
    /// is `transform * localOffset` recomputed each frame, so a handle tracks its object as the object
    /// moves. The host supplies the object's current world matrix (e.g. `node.worldMatrix`).
    case transform(matrix: Matrix4x4, localOffset: Vector3)

    /// Manual equality: ``Matrix4x4`` has no `Equatable` conformance (it is a realtime math value type),
    /// so the transform case is compared through its SIMD storage.
    public static func == (lhs: HandleAnchor, rhs: HandleAnchor) -> Bool {
        switch (lhs, rhs) {
        case let (.world(a), .world(b)):
            return a == b
        case let (.transform(ma, la), .transform(mb, lb)):
            return ma.simdMatrix == mb.simdMatrix && la == lb
        default:
            return false
        }
    }
}

/// How a drag on a ``Handle`` is constrained, and therefore what geometry a ``HandleDelta`` reports.
///
/// The engine solves the cursor motion against the constraint and returns the **geometric** result in
/// the handle's own space; it never interprets that result. See ``HandleDelta`` for the value each
/// constraint produces.
public enum HandleConstraint: Sendable, Equatable {
    /// Unconstrained: the drag reports a free world-space translation (``HandleDelta/free``), solved on
    /// the view-facing plane through the handle so the point tracks the cursor.
    case free
    /// Motion is projected onto a world-space axis: the drag reports a **signed distance** along that
    /// axis (``HandleDelta/alongAxis``).
    case alongAxis(Vector3)
    /// Motion is solved on a world-space plane through the handle: the drag reports the **world point**
    /// on that plane under the cursor (``HandleDelta/onPlane``).
    case onPlane(normal: Vector3)
    /// Rotation about a world-space axis through the handle: the drag reports a **signed angle** in
    /// radians (``HandleDelta/aroundAxis``).
    case aroundAxis(Vector3)
}

/// The geometric result of a ``Handle`` drag, in the handle's own constrained space.
///
/// The engine produces this and hands it to the host; it attaches **no meaning** to the number. Each
/// case corresponds to one ``HandleConstraint``:
/// - ``HandleConstraint/alongAxis`` → ``alongAxis`` (signed distance in world units along the axis).
/// - ``HandleConstraint/onPlane`` → ``onPlane`` (the world point on the plane under the cursor).
/// - ``HandleConstraint/aroundAxis`` → ``aroundAxis`` (signed angle in radians, right-handed about the
///   axis).
/// - ``HandleConstraint/free`` → ``free`` (a world-space translation from the handle's anchor).
public enum HandleDelta: Sendable, Equatable {
    /// Signed distance in world units along the constraint axis, measured from the drag start. Positive
    /// is along `+axis`.
    case alongAxis(distance: Float, axis: Vector3)
    /// The current world point on the constraint plane under the cursor.
    case onPlane(point: Vector3, normal: Vector3)
    /// Signed angle in radians about the constraint axis, measured from the drag start. Positive follows
    /// the right-hand rule about `+axis`.
    case aroundAxis(radians: Float, axis: Vector3)
    /// A free world-space translation from the handle's anchored start position.
    case free(translation: Vector3)
}

/// One abstract manipulable point/axis registered by a host, drawn as screen-space editor chrome and
/// pickable/draggable with priority over scene geometry.
///
/// A `Handle` carries **no domain semantics** — it is an anonymous point in world space with a shape,
/// a constant on-screen size, a color, a drag constraint, and a stable host-assigned ``id``. The host
/// maps every handle to whatever it means (a translate axis, a rotate ring, a parameter grip); the
/// engine only projects it, picks it, and reports a constrained drag ``HandleDelta``.
///
/// Handles are not scene nodes: they are not serialized, cast no shadow, appear in no selection
/// outline / IBL / still / RT path, and never affect scene bounds — the same category as the viewport
/// grid and overlay icons.
public struct Handle: Sendable, Equatable {
    /// Host-assigned stable identity returned by hover/pick and passed to the drag callbacks. The engine
    /// never interprets it.
    public var id: Int
    /// Where the handle anchors in world space (a fixed point or a transform-bound offset).
    public var anchor: HandleAnchor
    /// The screen-space marker shape.
    public var shape: HandleShape
    /// Constant on-screen size in pixels (the projected marker keeps this size regardless of camera
    /// distance). Clamped to at least a few pixels so it stays clickable.
    public var screenSize: Float
    /// Linear RGB tint.
    public var color: Vector3
    /// Per-handle opacity in `0...1`, clamped on assignment (`1` fully opaque, `0` fully transparent).
    ///
    /// Composites through the overlay's straight-alpha blend so a host can draw calm semi-transparent
    /// markers that let the scene read through them. It is **orthogonal to** the hover/active brightening
    /// policy (``HandleSet/renderColor(for:)`` scales RGB only); the two combine — a brightened handle
    /// keeps its opacity. The default reproduces the fixed overlay alpha shipped before this field, so
    /// handles built without setting it render identically to before.
    public var alpha: Float {
        didSet { alpha = Handle.clampAlpha(alpha) }
    }
    /// The drag constraint that determines the reported ``HandleDelta``.
    public var constraint: HandleConstraint
    /// Depth compositing policy.
    public var depthMode: HandleDepthMode

    /// The effective world-space anchor position for this handle, recomputed from ``anchor``. For a
    /// ``HandleAnchor/transform`` anchor this is `matrix * localOffset`, so a bound handle tracks a
    /// moving object without a per-frame host update.
    public var worldPosition: Vector3 {
        switch anchor {
        case .world(let point):
            return point
        case .transform(let matrix, let localOffset):
            let p = matrix * Vector4(localOffset.x, localOffset.y, localOffset.z, 1)
            let w = abs(p.w) > 1e-6 ? p.w : 1
            return Vector3(p.x / w, p.y / w, p.z / w)
        }
    }

    /// The opacity used when a handle does not specify one. Reproduces the fixed overlay alpha shipped
    /// before per-handle opacity existed, so a handle built with the default renders byte-identically.
    public static let defaultAlpha: Float = 0.95

    /// Creates a handle at a fixed world position.
    public init(
        id: Int,
        worldPosition: Vector3,
        shape: HandleShape = .dot,
        screenSize: Float = 14,
        color: Vector3 = Vector3(0.95, 0.85, 0.2),
        alpha: Float = Handle.defaultAlpha,
        constraint: HandleConstraint = .free,
        depthMode: HandleDepthMode = .onTop
    ) {
        self.init(
            id: id,
            anchor: .world(worldPosition),
            shape: shape,
            screenSize: screenSize,
            color: color,
            alpha: alpha,
            constraint: constraint,
            depthMode: depthMode
        )
    }

    /// Creates a handle from an explicit ``HandleAnchor`` (fixed or transform-bound).
    public init(
        id: Int,
        anchor: HandleAnchor,
        shape: HandleShape = .dot,
        screenSize: Float = 14,
        color: Vector3 = Vector3(0.95, 0.85, 0.2),
        alpha: Float = Handle.defaultAlpha,
        constraint: HandleConstraint = .free,
        depthMode: HandleDepthMode = .onTop
    ) {
        self.id = id
        self.anchor = anchor
        self.shape = shape
        self.screenSize = max(4, screenSize)
        self.color = color
        self.alpha = Handle.clampAlpha(alpha)
        self.constraint = constraint
        self.depthMode = depthMode
    }

    /// Clamps an opacity into the valid `0...1` range (used by the initializer and the `alpha` setter).
    private static func clampAlpha(_ value: Float) -> Float {
        min(1, max(0, value))
    }
}

/// An ordered set of manipulation ``Handle``s the renderer draws as screen-space editor chrome.
///
/// Attach this to the renderer (``Renderer/handles``) to register handles; the overlay pass draws them
/// constant-size on top of scene geometry, and ``HandlePicker`` / ``HandleInteractionController`` pick
/// and drag them with priority over the scene. `nil` handles (or an empty set) render **byte-identical**
/// to no handles at all — the system is purely additive editor chrome.
///
/// Order matters for picking: when two handles overlap under the cursor, the one **later** in
/// ``handles`` wins (drawn on top → picked first), so a host can layer a small grab dot over a larger
/// ring by ordering it last.
public struct HandleSet: Sendable, Equatable {
    /// Whether handle rendering + picking are active. When `false`, the set behaves as if empty.
    public var isEnabled: Bool
    /// The ordered handles. Later handles draw on top and win picking ties.
    public var handles: [Handle]
    /// Multiplier applied to ``Handle/color`` for the currently hovered handle, so hover reads without
    /// the host mutating per-handle color. Clamped to `>= 1`. `1` disables the brightening.
    public var hoverBrightness: Float
    /// Multiplier applied to ``Handle/color`` for the handle being actively dragged. Clamped to `>= 1`.
    public var activeBrightness: Float
    /// The id of the handle to render as hovered (host-driven, from ``HandlePicker``), or `nil`.
    public var hoveredID: Int?
    /// The id of the handle being actively dragged, or `nil`.
    public var activeID: Int?
    /// A dark rim under every dot and ring, or `nil` for none (the default, drawn as before).
    public var halo: HandleHalo?

    /// Creates a handle set.
    public init(
        isEnabled: Bool = true,
        handles: [Handle] = [],
        hoverBrightness: Float = 1.4,
        activeBrightness: Float = 1.8,
        hoveredID: Int? = nil,
        activeID: Int? = nil,
        halo: HandleHalo? = nil
    ) {
        self.isEnabled = isEnabled
        self.handles = handles
        self.hoverBrightness = max(1, hoverBrightness)
        self.activeBrightness = max(1, activeBrightness)
        self.hoveredID = hoveredID
        self.activeID = activeID
        self.halo = halo
    }

    /// The color the renderer draws `handle` with, applying the hover/active brightening policy for the
    /// current ``hoveredID`` / ``activeID``. Active wins over hover.
    public func renderColor(for handle: Handle) -> Vector3 {
        let brightness: Float
        if handle.id == activeID {
            brightness = activeBrightness
        } else if handle.id == hoveredID {
            brightness = hoverBrightness
        } else {
            brightness = 1
        }
        guard brightness != 1 else { return handle.color }
        return Vector3(
            min(1, handle.color.x * brightness),
            min(1, handle.color.y * brightness),
            min(1, handle.color.z * brightness)
        )
    }

    /// Whether the set contributes any drawable/pickable handle this frame.
    public var isActive: Bool {
        isEnabled && !handles.isEmpty
    }
}

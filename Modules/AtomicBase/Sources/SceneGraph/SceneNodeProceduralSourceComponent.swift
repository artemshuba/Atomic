import Foundation

/// Runtime carrier for a node's *parametric* geometry: the ``ProceduralMeshSource`` its mesh was
/// generated from, kept exactly as authored.
///
/// Without this the mesh is the only survivor of a load: geometry with no memory of the parameters
/// that produced it, which a host can render but nobody can edit again. Carrying the source makes a
/// part **re-editable forever** — the invariant the whole parametric-part approach rests on — and it
/// is what lets a serializer write the part back as `procedural` instead of baking a mesh file.
///
/// The payload is stored **unresolved**: inside a recipe, a field may be a `{ param: … }` reference
/// rather than a number, and the resolved value belongs to the placement, not to the node. Writing a
/// resolved number back would silently destroy the binding on the first save; keeping the authored
/// form means a round-trip preserves it with no special case.
///
/// Same shape and same reasoning as ``SceneNodeMaterialReferenceComponent`` and
/// ``SceneNodeRecipeReferenceComponent``: provenance the loader already knows, carried on the live
/// node instead of recovered by re-parsing the document. The component holds data only and does not
/// render or update.
@MainActor
public final class SceneNodeProceduralSourceComponent: Component {
    /// Purely declarative: it carries data a host reads, and never behaves per step.
    public var wantsFixedUpdate: Bool { false }

    /// The owning node, managed by ``Node``.
    public weak var node: Node?

    /// The generator type and payload this node's mesh was built from, as written in the document.
    public var source: ProceduralMeshSource

    /// Creates the carrier for a node's parametric geometry.
    public init(source: ProceduralMeshSource) {
        self.source = source
    }
}

@MainActor
public extension Node {
    /// The parametric source this node's mesh was generated from, or `nil` when its geometry came
    /// from a mesh file, an import, or code.
    ///
    /// A non-nil value means the mesh is **derived**: regenerating it from this source reproduces it
    /// exactly, so a host may re-run the generator after changing a field instead of editing vertices.
    var proceduralMeshSource: ProceduralMeshSource? {
        getComponent(SceneNodeProceduralSourceComponent.self)?.source
    }

    /// Records (a non-nil `source`) or clears (`nil`) this node's parametric geometry provenance.
    ///
    /// - Important: This changes only what the node *remembers*, never what it renders. Rebuild the
    ///   mesh through a ``ProceduralMeshGeneratorRegistry`` and assign it to the node's
    ///   ``MeshComponent`` in the same step, or the recorded source and the visible geometry will
    ///   disagree — and the next save will write the source, not the mesh.
    func setProceduralMeshSource(_ source: ProceduralMeshSource?) {
        if let source {
            if let component = getComponent(SceneNodeProceduralSourceComponent.self) {
                component.source = source
            } else {
                addComponent(SceneNodeProceduralSourceComponent(source: source))
            }
        } else if let component = getComponent(SceneNodeProceduralSourceComponent.self) {
            removeComponent(component)
        }
    }
}

import Foundation

/// Runtime carrier for a node's material-asset provenance: the scene-relative path of the material
/// asset (a `.amaterial`) that a node's material was resolved from during scene load.
///
/// The engine records this whenever ``AtomicSceneAssetLoader`` resolves a node/mesh material from an
/// `{"asset": path}` reference, so a host (the editor) can restore the asset linkage directly on the
/// live ``Node`` — no re-parse of the scene document and no positional matching of file nodes to live
/// nodes. The stored value is exactly the reference string as written in the scene file (relative to
/// the scene document's directory); translating it into a host-specific project-relative form is the
/// host's responsibility.
///
/// This is deliberately **not** part of the opaque `components` bag (``SceneNodeComponentsComponent``):
/// the reference is already encoded in the scene's `material.asset` field, so routing it through the
/// round-tripped component bag would change the on-disk `.ascene` shape. The component holds data only
/// and does not render or update.
@MainActor
public final class SceneNodeMaterialReferenceComponent: Component {
    /// Purely declarative: it carries data the renderer reads, and never behaves per step.
    public var wantsFixedUpdate: Bool { false }

    /// The owning node, managed by ``Node``.
    public weak var node: Node?

    /// Scene-relative material-asset reference path, exactly as written in the scene file's
    /// `material.asset` field.
    public var assetReferencePath: String

    /// Creates the carrier for a node's material-asset provenance.
    public init(assetReferencePath: String) {
        self.assetReferencePath = assetReferencePath
    }
}

@MainActor
public extension Node {
    /// The scene-relative material-asset reference path recorded when this node's material was resolved
    /// from an `{"asset": path}` reference during scene load, or `nil` when the material was inline.
    var materialAssetReference: String? {
        getComponent(SceneNodeMaterialReferenceComponent.self)?.assetReferencePath
    }

    /// Records (a non-nil `path`) or clears (`nil`) the material-asset provenance carried by this node.
    /// A non-nil path attaches (or updates) a ``SceneNodeMaterialReferenceComponent``; `nil` removes any
    /// existing carrier so the node stays identical to one loaded from an inline material.
    func setMaterialAssetReference(_ path: String?) {
        if let path {
            if let component = getComponent(SceneNodeMaterialReferenceComponent.self) {
                component.assetReferencePath = path
            } else {
                addComponent(SceneNodeMaterialReferenceComponent(assetReferencePath: path))
            }
        } else if let component = getComponent(SceneNodeMaterialReferenceComponent.self) {
            removeComponent(component)
        }
    }
}

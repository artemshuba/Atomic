import Foundation

/// Runtime carrier for a node's procedural-asset provenance: the scene-relative path of the
/// `.arecipe` document whose content was expanded into this node's children during scene load.
///
/// The engine records this whenever ``AtomicSceneAssetLoader`` expands a node's `recipe` source, so a
/// host (the editor) can tell an *instance* of a procedural asset from an ordinary group. That
/// distinction is load-bearing on save: the children under a recipe instance are generated content,
/// so a serializer must write the reference back rather than inlining the expansion — otherwise the
/// first save turns every placed asset into a private copy and the link to the shared asset is
/// silently lost.
///
/// Same shape and same reasoning as ``SceneNodeMaterialReferenceComponent``: provenance the loader
/// already knows, carried on the live node instead of recovered by re-parsing the document. The
/// stored value is exactly the reference string as written in the scene file (relative to the
/// referencing document's directory); translating it into a host-specific project-relative form is
/// the host's responsibility.
///
/// This is deliberately **not** part of the opaque `components` bag
/// (``SceneNodeComponentsComponent``): the reference is already encoded in the scene's `recipe.asset`
/// field, so routing it through the round-tripped component bag would change the on-disk `.ascene`
/// shape. The component holds data only and does not render or update.
@MainActor
public final class SceneNodeRecipeReferenceComponent: Component {
    /// Purely declarative: it carries data a host reads, and never behaves per step.
    public var wantsFixedUpdate: Bool { false }

    /// The owning node, managed by ``Node``.
    public weak var node: Node?

    /// Scene-relative recipe reference path, exactly as written in the scene file's `recipe.asset`
    /// field.
    public var assetReferencePath: String

    /// Parameter overrides this placement applies, keyed by the recipe's parameter keys.
    ///
    /// Only what this placement actually overrides — the recipe's declared defaults fill the rest, so
    /// raising a default later reaches every placement that never disagreed with it.
    public var parameterOverrides: [String: Float]

    /// This placement's seed: the one number that makes two placements of the same asset differ.
    /// `0` for a placement that never asked for a variant.
    public var seed: Int

    /// Creates the carrier for a node's procedural-asset provenance.
    public init(
        assetReferencePath: String,
        parameterOverrides: [String: Float] = [:],
        seed: Int = 0
    ) {
        self.assetReferencePath = assetReferencePath
        self.parameterOverrides = parameterOverrides
        self.seed = seed
    }
}

/// Marks a node as content produced by expanding a `recipe` reference rather than authored in the
/// scene document.
///
/// Attached to the roots of an expansion. A recipe instance's children are the expansion *followed
/// by* whatever the document authored on the placing node, and a serializer must be able to tell
/// them apart: it writes the reference and skips the marked subtrees, while unmarked siblings are
/// authored content that has to survive the round-trip.
@MainActor
public final class SceneNodeGeneratedContentComponent: Component {
    /// Purely declarative: it marks provenance and never behaves per step.
    public var wantsFixedUpdate: Bool { false }

    /// The owning node, managed by ``Node``.
    public weak var node: Node?

    /// Creates the marker.
    public init() {}
}

@MainActor
public extension Node {
    /// Whether this node was produced by expanding a procedural-asset recipe rather than authored in
    /// the scene document. Hosts that write scenes back must not serialize such a node's content —
    /// the recipe reference on its ancestor already describes it.
    var isGeneratedFromRecipe: Bool {
        getComponent(SceneNodeGeneratedContentComponent.self) != nil
    }

    /// Marks or unmarks this node as recipe-generated content.
    func setGeneratedFromRecipe(_ isGenerated: Bool) {
        if isGenerated {
            if getComponent(SceneNodeGeneratedContentComponent.self) == nil {
                addComponent(SceneNodeGeneratedContentComponent())
            }
        } else if let component = getComponent(SceneNodeGeneratedContentComponent.self) {
            removeComponent(component)
        }
    }

    /// The scene-relative `.arecipe` reference path recorded when this node's `recipe` source was
    /// expanded during scene load, or `nil` for an ordinary node.
    ///
    /// A non-nil value means this node's children are **generated** from that document, not authored
    /// in this scene.
    var recipeAssetReference: String? {
        getComponent(SceneNodeRecipeReferenceComponent.self)?.assetReferencePath
    }

    /// Parameter overrides carried by this recipe instance, or an empty dictionary when it is not one
    /// (or overrides nothing).
    var recipeParameterOverrides: [String: Float] {
        getComponent(SceneNodeRecipeReferenceComponent.self)?.parameterOverrides ?? [:]
    }

    /// The seed this recipe instance was expanded with, or `0` when it is not one.
    var recipeSeed: Int {
        getComponent(SceneNodeRecipeReferenceComponent.self)?.seed ?? 0
    }

    /// Records (a non-nil `path`) or clears (`nil`) the procedural-asset provenance carried by this
    /// node. A non-nil path attaches (or updates) a ``SceneNodeRecipeReferenceComponent``; `nil`
    /// removes any existing carrier so the node stays identical to one that never placed a recipe.
    ///
    /// - Important: Clearing the reference does not remove the expanded children — it converts the
    ///   instance into an ordinary authored group, which is exactly what "detach from the asset"
    ///   means and what a serializer will then write out in full.
    func setRecipeAssetReference(
        _ path: String?,
        parameterOverrides: [String: Float] = [:],
        seed: Int = 0
    ) {
        if let path {
            if let component = getComponent(SceneNodeRecipeReferenceComponent.self) {
                component.assetReferencePath = path
                component.parameterOverrides = parameterOverrides
                component.seed = seed
            } else {
                addComponent(SceneNodeRecipeReferenceComponent(
                    assetReferencePath: path,
                    parameterOverrides: parameterOverrides,
                    seed: seed
                ))
            }
        } else if let component = getComponent(SceneNodeRecipeReferenceComponent.self) {
            removeComponent(component)
        }
    }
}

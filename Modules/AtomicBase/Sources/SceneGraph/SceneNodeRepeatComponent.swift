import Foundation

/// Runtime carrier for a node's `repeat` source: the run that laid its children out, exactly as
/// authored.
///
/// A repeat's copies are generated content — a host that re-serializes writes this source and skips
/// them, exactly as it writes a recipe reference instead of its expansion. Without the carrier, a
/// saved fence would come back as N unrelated posts: still a fence to look at, no longer a run to
/// change.
///
/// Stored as the authored JSON rather than resolved numbers for the same reason
/// ``SceneNodeProceduralSourceComponent`` keeps its payload unresolved: a run whose `length` is a
/// recipe parameter must survive the round-trip as that reference, not as the metres one placement
/// happened to resolve it to.
@MainActor
public final class SceneNodeRepeatComponent: Component {
    /// Purely declarative: it carries data a host reads, and never behaves per step.
    public var wantsFixedUpdate: Bool { false }

    /// The owning node, managed by ``Node``.
    public weak var node: Node?

    /// The `repeat` object as written in the document.
    public var source: JSONValue

    /// Creates the carrier for a node's repeat run.
    public init(source: JSONValue) {
        self.source = source
    }
}

@MainActor
public extension Node {
    /// The `repeat` source that laid this node's children out, or `nil` for an ordinary node.
    var repeatSource: JSONValue? {
        getComponent(SceneNodeRepeatComponent.self)?.source
    }

    /// Records (a non-nil `source`) or clears (`nil`) this node's repeat run.
    ///
    /// - Important: Like ``setProceduralMeshSource(_:)``, this changes only what the node
    ///   *remembers*. The copies themselves are scene content; rebuild them in the same step, or the
    ///   recorded run and the visible one will disagree.
    func setRepeatSource(_ source: JSONValue?) {
        if let source {
            if let component = getComponent(SceneNodeRepeatComponent.self) {
                component.source = source
            } else {
                addComponent(SceneNodeRepeatComponent(source: source))
            }
        } else if let component = getComponent(SceneNodeRepeatComponent.self) {
            removeComponent(component)
        }
    }

    /// Whether this node was produced by expanding a recipe or a repeat, rather than authored in the
    /// document being loaded.
    ///
    /// The neutral spelling of ``isGeneratedFromRecipe``: generated content now has two sources, and
    /// a host asking "may I skip this on save?" means the same thing for both.
    var isGeneratedContent: Bool {
        isGeneratedFromRecipe
    }
}

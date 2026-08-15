import Foundation

/// Runtime carrier for a node's **structural** sources — the fields that decide what its children
/// are, rather than what they look like: `repeat`, `choice`, `scatter`.
///
/// Their content is generated: a host that re-serializes writes these sources and skips the children
/// they produced, exactly as it writes a recipe reference instead of its expansion. Without the
/// carrier, a saved fence comes back as N unrelated posts and a saved scatter as a frozen field —
/// still something to look at, no longer something to change.
///
/// Stored as the authored JSON rather than resolved numbers for the same reason
/// ``SceneNodeProceduralSourceComponent`` keeps its payload unresolved: a run whose `length` is a
/// recipe parameter must survive the round-trip as that reference, not as the metres one placement
/// happened to resolve it to.
@MainActor
public final class SceneNodeStructureComponent: Component {
    /// Purely declarative: it carries data a host reads, and never behaves per step.
    public var wantsFixedUpdate: Bool { false }

    /// The owning node, managed by ``Node``.
    public weak var node: Node?

    /// The `repeat` object as written in the document, if the node declares one.
    public var repeatSource: JSONValue?
    /// The `choice` object as written in the document, if the node declares one.
    public var choiceSource: JSONValue?
    /// The `scatter` object as written in the document, if the node declares one.
    public var scatterSource: JSONValue?

    /// Whether this carrier still records anything, so a host can drop it when it does not.
    public var isEmpty: Bool {
        repeatSource == nil && choiceSource == nil && scatterSource == nil
    }

    /// Creates the carrier for a node's structural sources.
    public init(
        repeatSource: JSONValue? = nil,
        choiceSource: JSONValue? = nil,
        scatterSource: JSONValue? = nil
    ) {
        self.repeatSource = repeatSource
        self.choiceSource = choiceSource
        self.scatterSource = scatterSource
    }
}

@MainActor
public extension Node {
    /// The `repeat` source that laid this node's children out, or `nil` for an ordinary node.
    var repeatSource: JSONValue? {
        getComponent(SceneNodeStructureComponent.self)?.repeatSource
    }

    /// The `choice` source that picked this node's content, or `nil` for an ordinary node.
    var choiceSource: JSONValue? {
        getComponent(SceneNodeStructureComponent.self)?.choiceSource
    }

    /// The `scatter` source that spread this node's children, or `nil` for an ordinary node.
    var scatterSource: JSONValue? {
        getComponent(SceneNodeStructureComponent.self)?.scatterSource
    }

    /// Records (a non-nil `source`) or clears (`nil`) this node's repeat run.
    ///
    /// - Important: Like ``setProceduralMeshSource(_:)``, this changes only what the node
    ///   *remembers*. The children themselves are scene content; rebuild them in the same step, or
    ///   the recorded structure and the visible one will disagree.
    func setRepeatSource(_ source: JSONValue?) {
        updateStructure { $0.repeatSource = source }
    }

    /// Records or clears this node's seeded choice.
    func setChoiceSource(_ source: JSONValue?) {
        updateStructure { $0.choiceSource = source }
    }

    /// Records or clears this node's scatter.
    func setScatterSource(_ source: JSONValue?) {
        updateStructure { $0.scatterSource = source }
    }

    private func updateStructure(_ edit: (SceneNodeStructureComponent) -> Void) {
        let component = getComponent(SceneNodeStructureComponent.self) ?? {
            let created = SceneNodeStructureComponent()
            addComponent(created)
            return created
        }()
        edit(component)
        // A carrier that records nothing is indistinguishable from no carrier, and keeping it would
        // make an ordinary node look structural to anything that tests for the component.
        if component.isEmpty {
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

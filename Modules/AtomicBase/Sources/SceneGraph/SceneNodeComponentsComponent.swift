import Foundation

/// Runtime carrier for a node's opaque, namespaced component payloads (``SceneNodeComponentBag``).
///
/// When a scene loads, ``Scene/addSceneAsset(_:parent:componentBuilders:)`` runs the registered
/// builders for the namespaces a host understands, and attaches this component to retain the *full*
/// bag — including namespaces no builder claimed — so a serializer can round-trip every entry
/// byte-equivalently on save. This is the runtime reachability half of the preservation contract:
/// `AtomicBase` never re-serializes scenes itself, so the loaded ``Node`` is where the preserved
/// payloads live until a host (the editor) writes them back.
///
/// The component holds data only and does not render or update.
@MainActor
public final class SceneNodeComponentsComponent: Component {
    /// Purely declarative: it carries data the renderer reads, and never behaves per step.
    public var wantsFixedUpdate: Bool { false }

    /// The owning node, managed by ``Node``.
    public weak var node: Node?

    /// The opaque namespaced payloads preserved for this node.
    public var bag: SceneNodeComponentBag

    /// Creates the carrier for a node's opaque component bag.
    public init(bag: SceneNodeComponentBag) {
        self.bag = bag
    }
}

@MainActor
public extension Node {
    /// The opaque, namespaced component payloads preserved on this node, or an empty bag when none
    /// were loaded. Hosts read this to round-trip unregistered namespaces on save.
    var sceneComponentBag: SceneNodeComponentBag {
        getComponent(SceneNodeComponentsComponent.self)?.bag ?? SceneNodeComponentBag()
    }

    /// Attaches or replaces the opaque component bag carried by this node. A non-empty bag attaches
    /// (or updates) a ``SceneNodeComponentsComponent``; an empty bag removes any existing carrier so
    /// the node stays byte-identical to one that never had components.
    func setSceneComponentBag(_ bag: SceneNodeComponentBag) {
        if let component = getComponent(SceneNodeComponentsComponent.self) {
            if bag.isEmpty {
                removeComponent(component)
            } else {
                component.bag = bag
            }
        } else if !bag.isEmpty {
            addComponent(SceneNodeComponentsComponent(bag: bag))
        }
    }
}

import Foundation

/// A host-provided factory that reconstructs a live component from an opaque per-node payload.
///
/// The engine calls a builder during scene assembly for each node that carries the builder's
/// namespace. `AtomicBase` never interprets the payload itself; the builder decodes its own shape
/// (e.g. via ``SceneNodeComponentBag/decodePayload(_:for:using:)`` or by reading `payload`
/// directly) and attaches whatever component it wants to `node`. A builder that throws leaves the
/// node without that component and the entry is still preserved in the node's bag.
public typealias SceneComponentBuilder = @MainActor (_ payload: JSONValue, _ node: Node) throws -> Void

/// A registry mapping opaque component namespaces to host builders, threaded into scene assembly.
///
/// Hosts register `namespace → builder` closures for the components they understand. During
/// ``Scene/addSceneAsset(_:parent:componentBuilders:)`` the engine runs the registered builder for
/// every matching node payload; unregistered namespaces are left untouched but preserved on the
/// loaded node (see ``SceneNodeComponentsComponent``). An empty registry (the default) reproduces
/// the legacy assembly behavior exactly.
///
/// Registration is per-assembly-call, following the request-scoped idiom the loaders use for
/// reference containment: callers build a registry and pass it into the assembly entry point rather
/// than mutating global engine state.
@MainActor
public final class SceneComponentBuilderRegistry {
    private var builders: [String: SceneComponentBuilder]

    /// Creates a registry with an optional initial namespace → builder map.
    public init(builders: [String: SceneComponentBuilder] = [:]) {
        self.builders = builders
    }

    /// Registers (or replaces) the builder for `namespace`.
    public func register(namespace: String, builder: @escaping SceneComponentBuilder) {
        builders[namespace] = builder
    }

    /// Unregisters the builder for `namespace`, if any.
    public func unregister(namespace: String) {
        builders.removeValue(forKey: namespace)
    }

    /// The registered namespaces, unordered.
    public var registeredNamespaces: [String] {
        Array(builders.keys)
    }

    /// Returns the builder registered for `namespace`, if any.
    public func builder(for namespace: String) -> SceneComponentBuilder? {
        builders[namespace]
    }

    /// Whether any builder is registered. An empty registry runs no builders.
    public var isEmpty: Bool {
        builders.isEmpty
    }
}

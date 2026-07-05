import Foundation

/// An additive, namespaced, opaque per-node component payload channel.
///
/// A ``SceneNodeComponentBag`` maps reverse-DNS-ish namespace strings (for example
/// `"gravity.rigidBody"`) to opaque JSON payloads. `AtomicBase` treats both the keys and the values
/// as opaque: it never interprets a namespace or a payload's shape. Hosts (the editor, downstream
/// modules) register builders for the namespaces they understand; every other entry is preserved
/// verbatim so it survives a load/save cycle even when no code in the process understands it.
///
/// Payloads are pure data. The bag intentionally carries no URL or filesystem-path semantics: if a
/// host payload references external assets, resolving and containing those references is the host's
/// responsibility, kept out of the generic engine channel.
public struct SceneNodeComponentBag: Sendable, Hashable {
    /// Namespace → opaque payload. Empty when a node declares no components.
    public private(set) var entries: [String: JSONValue]

    /// Creates a bag from a namespace-keyed payload map.
    public init(entries: [String: JSONValue] = [:]) {
        self.entries = entries
    }

    /// Whether the bag carries no entries. An empty bag serializes to nothing (byte-identical to a
    /// node authored before the `components` field existed).
    public var isEmpty: Bool {
        entries.isEmpty
    }

    /// The namespaces present in this bag, unordered.
    public var namespaces: [String] {
        Array(entries.keys)
    }

    /// Returns the opaque payload registered for `namespace`, if any.
    public func payload(for namespace: String) -> JSONValue? {
        entries[namespace]
    }

    /// Sets (or replaces) the opaque payload for `namespace`.
    public mutating func setPayload(_ payload: JSONValue, for namespace: String) {
        entries[namespace] = payload
    }

    /// Removes the payload for `namespace`, if present.
    public mutating func removePayload(for namespace: String) {
        entries.removeValue(forKey: namespace)
    }

    /// Decodes the opaque payload for `namespace` into a concrete `Decodable` type.
    ///
    /// This is a convenience for host component builders that model their payload with a typed
    /// struct. It re-encodes the stored ``JSONValue`` and decodes `type` from the resulting bytes.
    /// - Returns: The decoded value, or `nil` when the namespace is absent.
    /// - Throws: A decoding error when the payload does not match `type`.
    public func decodePayload<T: Decodable>(
        _ type: T.Type,
        for namespace: String,
        using decoder: JSONDecoder = JSONDecoder()
    ) throws -> T? {
        guard let payload = entries[namespace] else { return nil }
        let data = try JSONEncoder().encode(payload)
        return try decoder.decode(type, from: data)
    }
}

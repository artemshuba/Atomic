//
//  ScenarioCommand.swift
//  AtomicBase
//
//  Created by Artem Shuba on 17/07/2025.
//

import Foundation

/// Arguments passed to a scenario command handler: a name → value map with typed accessors.
///
/// Values use ``DiagnosticValue`` so the same model spans probes, arguments, and (later) the wire
/// format. The engine never interprets argument keys — they are host vocabulary.
public struct ScenarioCommandArguments: Sendable, Equatable {
    /// The raw argument values, keyed by host-chosen names.
    public let values: [String: DiagnosticValue]

    /// Creates an argument set (empty by default).
    public init(_ values: [String: DiagnosticValue] = [:]) {
        self.values = values
    }

    /// The string argument for `key`, or `nil` if absent or not a string.
    public func string(_ key: String) -> String? {
        if case .string(let value) = values[key] { return value }
        return nil
    }

    /// The scalar argument for `key` as a `Double`, or `nil` if absent or not numeric.
    public func double(_ key: String) -> Double? {
        values[key]?.scalar
    }

    /// The integer argument for `key`, or `nil` if absent or not an integer.
    public func int(_ key: String) -> Int? {
        if case .int(let value) = values[key] { return value }
        return nil
    }

    /// The boolean argument for `key`, or `nil` if absent or not a boolean.
    public func bool(_ key: String) -> Bool? {
        if case .bool(let value) = values[key] { return value }
        return nil
    }

    /// The vector argument for `key`, or `nil` if absent or not a vector.
    public func vector(_ key: String) -> [Double]? {
        if case .vector(let value) = values[key] { return value }
        return nil
    }
}

/// A name-agnostic registry of host scenario commands (verbs).
///
/// The engine defines no command names; a host registers its own (`"fire"`, `"spawnAt"`,
/// `"selectUnits"`) and the engine only dispatches them. Handlers run on the main actor and may
/// throw; a throwing handler fails the command. Registration rejects a duplicate name.
///
/// - Note: The `engine.` name prefix is reserved for future engine built-in commands.
@MainActor
public final class ScenarioCommandRegistry {
    private var handlers: [String: @MainActor (ScenarioCommandArguments) throws -> Void] = [:]

    /// Creates an empty command registry.
    public init() {}

    /// Registers `handler` under `name` unless the name is already taken.
    /// - Returns: `true` if registered; `false` if a command with the same name already exists.
    @discardableResult
    public func register(
        _ name: String,
        handler: @escaping @MainActor (ScenarioCommandArguments) throws -> Void
    ) -> Bool {
        guard handlers[name] == nil else { return false }
        handlers[name] = handler
        return true
    }

    /// The registered command names, sorted.
    public var registeredNames: [String] {
        handlers.keys.sorted()
    }

    /// Whether a command with `name` is registered.
    public func contains(_ name: String) -> Bool {
        handlers[name] != nil
    }

    /// Dispatches `name` with `arguments`. Rethrows whatever the handler throws.
    /// - Returns: `true` if a handler ran; `false` if no command with that name exists.
    @discardableResult
    func dispatch(_ name: String, _ arguments: ScenarioCommandArguments) throws -> Bool {
        guard let handler = handlers[name] else { return false }
        try handler(arguments)
        return true
    }
}

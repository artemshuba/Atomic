//
//  DiagnosticsEndpointDiscovery.swift
//  AtomicBase
//
//  Created by Artem Shuba on 17/07/2025.
//

import Foundation

/// A tiny discovery file a host writes when it opens a diagnostics endpoint, so a CLI can find the
/// socket path + token with `--connect auto`. Written `0600`. Best-effort: a sandboxed host may not
/// share this path with an external CLI, in which case use an explicit `--connect <path>` plus the
/// `ATOMIC_DIAGNOSTICS_TOKEN` environment variable.
public enum DiagnosticsEndpointDiscovery {
    /// What a host advertises and a client reads.
    public struct Descriptor: Codable, Sendable, Equatable {
        /// Unix socket path the endpoint listens on.
        public let socketPath: String
        /// Shared token a client must present.
        public let token: String
        /// PID of the host process (informational).
        public let pid: Int

        public init(socketPath: String, token: String, pid: Int) {
            self.socketPath = socketPath
            self.token = token
            self.pid = pid
        }
    }

    /// The default discovery file path (a shared temp location).
    public static let defaultDiscoveryPath = "/tmp/atomic-diagnostics.json"

    /// The default socket path a host may use.
    public static let defaultSocketPath = "/tmp/atomic-diagnostics.sock"

    /// Writes the descriptor to `path` with owner-only permissions.
    public static func write(_ descriptor: Descriptor, to path: String = defaultDiscoveryPath) throws {
        let data = try JSONEncoder().encode(descriptor)
        let url = URL(fileURLWithPath: path)
        try data.write(to: url)
        try FileManager.default.setAttributes([.posixPermissions: 0o600], ofItemAtPath: path)
    }

    /// Reads the descriptor from `path`, or `nil` if absent/unreadable.
    public static func read(from path: String = defaultDiscoveryPath) -> Descriptor? {
        guard let data = try? Data(contentsOf: URL(fileURLWithPath: path)) else { return nil }
        return try? JSONDecoder().decode(Descriptor.self, from: data)
    }

    /// Removes the discovery file (host teardown). Ignores absence.
    public static func remove(at path: String = defaultDiscoveryPath) {
        try? FileManager.default.removeItem(atPath: path)
    }
}

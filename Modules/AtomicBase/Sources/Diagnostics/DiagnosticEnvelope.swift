//
//  DiagnosticEnvelope.swift
//  AtomicBase
//
//  Created by Artem Shuba on 17/07/2025.
//

import Foundation

/// Where a diagnostic capture came from.
public enum DiagnosticSource: String, Sendable {
    /// Loaded from an `.ascene`/`.atomicproject` file (deterministic, no live process).
    case offline
    /// Requested from a running editor/host over the diagnostics endpoint.
    case attached
    /// Read back from a previously saved capture file.
    case savedCapture
}

/// Engine identity reported in every diagnostic envelope.
public enum DiagnosticEngineInfo {
    /// Environment variable a command-line host sets to the engine revision it was built from.
    public static let revisionEnvironmentKey = "ATOMIC_ENGINE_REVISION"
    /// Info.plist key an app host stamps with the engine revision it was built from.
    public static let revisionInfoPlistKey = "AtomicEngineRevision"

    /// The engine source revision reported in the `engine.version` field: the short commit SHA the
    /// host was built from (`+dirty` for modified sources), or `"unknown"`. Atomic has no version
    /// numbers after v1.0 and a package cannot see its own checkout, so the host supplies it — through
    /// ``revisionEnvironmentKey`` (a launcher script can set it), else the main bundle's
    /// ``revisionInfoPlistKey`` (an app can stamp it from git at build time).
    public static let revision = resolveRevision(
        environment: ProcessInfo.processInfo.environment,
        infoDictionary: Bundle.main.infoDictionary
    )

    /// The engine revision; versions are retired.
    @available(*, deprecated, renamed: "revision")
    public static var version: String { revision }

    static func resolveRevision(environment: [String: String], infoDictionary: [String: Any]?) -> String {
        for candidate in [environment[revisionEnvironmentKey], infoDictionary?[revisionInfoPlistKey] as? String] {
            if let value = candidate?.trimmingCharacters(in: .whitespacesAndNewlines), !value.isEmpty {
                return value
            }
        }
        return "unknown"
    }

    /// `"debug"` or `"release"` for the build that produced the capture.
    public static var buildConfiguration: String {
        #if DEBUG
        return "debug"
        #else
        return "release"
        #endif
    }
}

/// Identity and state of one capture, shared by every payload correlated to it.
public struct DiagnosticCaptureInfo: Sendable {
    /// Session-scoped capture id, e.g. `"capture:offline"`.
    public var id: String
    /// Session id present in every envelope, e.g. `"session:offline"`.
    public var sessionId: String
    /// Correlation id tying related payloads together (frame id, source path), if any.
    public var correlationId: String?
    /// How the capture was produced.
    public var source: DiagnosticSource
    /// Optional capture state (e.g. `"compiled"`/`"completed"` for a graph capture).
    public var state: String?
    /// Optional cross-world consistency (`"frameBoundary"`/`"bestEffort"`).
    public var consistency: String?
    /// Optional frame index for a captured frame.
    public var frameIndex: Int?

    /// Creates capture identity.
    public init(
        id: String,
        sessionId: String,
        correlationId: String? = nil,
        source: DiagnosticSource,
        state: String? = nil,
        consistency: String? = nil,
        frameIndex: Int? = nil
    ) {
        self.id = id
        self.sessionId = sessionId
        self.correlationId = correlationId
        self.source = source
        self.state = state
        self.consistency = consistency
        self.frameIndex = frameIndex
    }

    /// The capture block as a JSON object, omitting absent optional fields.
    public func json() -> [String: Any] {
        var object: [String: Any] = [
            "id": id,
            "sessionId": sessionId,
            "source": source.rawValue,
        ]
        if let correlationId { object["correlationId"] = correlationId }
        if let state { object["state"] = state }
        if let consistency { object["consistency"] = consistency }
        if let frameIndex { object["frameIndex"] = frameIndex }
        return object
    }
}

/// The common header every diagnostics payload shares: schema, version, engine, and capture identity.
public struct DiagnosticEnvelope: Sendable {
    /// Schema name, e.g. `"atomic.world-inspection"`.
    public var schema: String
    /// Schema major version.
    public var schemaMajor: Int
    /// Schema minor version.
    public var schemaMinor: Int
    /// Capture identity.
    public var capture: DiagnosticCaptureInfo

    /// Creates an envelope.
    public init(schema: String, major: Int = 1, minor: Int = 0, capture: DiagnosticCaptureInfo) {
        self.schema = schema
        self.schemaMajor = major
        self.schemaMinor = minor
        self.capture = capture
    }

    /// The header fields merged into a payload object. Callers add schema-specific keys and their own
    /// `diagnostics` entries.
    public func header() -> [String: Any] {
        [
            "schema": schema,
            "schemaVersion": ["major": schemaMajor, "minor": schemaMinor],
            "engine": [
                "version": DiagnosticEngineInfo.revision,
                "buildConfiguration": DiagnosticEngineInfo.buildConfiguration,
            ],
            "capture": capture.json(),
            "diagnostics": [],
        ]
    }
}

/// Canonical JSON encoding for diagnostics payloads: sorted keys, and non-finite numbers rendered as
/// `null` (JSON cannot represent NaN/infinity) so a payload never fails to encode and never lies with
/// a zero. Build payloads as `[String: Any]` and route numeric values through ``number(_:)``.
public enum DiagnosticJSON {
    /// A finite number as itself, or `null` for NaN/infinity.
    public static func number(_ value: Double) -> Any {
        value.isFinite ? value : NSNull()
    }

    /// A `[x, y, z]` array with non-finite components rendered as `null`.
    public static func vector(_ v: Vector3) -> [Any] {
        [number(Double(v.x)), number(Double(v.y)), number(Double(v.z))]
    }

    /// Serializes `object` deterministically (sorted keys). Pretty-prints unless `pretty` is false.
    public static func data(_ object: [String: Any], pretty: Bool = true) throws -> Data {
        var options: JSONSerialization.WritingOptions = [.sortedKeys]
        if pretty {
            options.insert(.prettyPrinted)
        }
        return try JSONSerialization.data(withJSONObject: object, options: options)
    }
}

//
//  DiagnosticsCLICapabilities.swift
//  AtomicBase
//
//  Created by Artem Shuba on 17/07/2025.
//

import Foundation

/// A typed descriptor for one implemented diagnostics CLI command, the source of truth for the
/// `atomic capabilities --json` manifest. Only implemented commands are described — a reserved future
/// name never appears, so a tool can trust the manifest.
public struct DiagnosticsCommandDescriptor: Sendable {
    /// One runnable example invocation.
    public struct Example: Sendable {
        /// Argument vector (excluding the executable), runnable through the real parser.
        public var argv: [String]
        /// What question this invocation answers.
        public var answers: String

        public init(argv: [String], answers: String) {
            self.argv = argv
            self.answers = answers
        }
    }

    /// Command path, e.g. `["inspect-world"]` or `["graph", "render"]`.
    public var path: [String]
    /// One-line summary.
    public var summary: String
    /// Intent tags for routing ("what is this good for").
    public var intentTags: [String]
    /// Problems this command is the wrong tool for.
    public var avoidFor: [String]
    /// Whether the command only reads state.
    public var readOnly: Bool
    /// Data sources the command supports (`offline`, `attached`, `savedCapture`).
    public var sourceModes: [String]
    /// Capture cost class (`none`, `oneShot`).
    public var captureCost: String
    /// Output schema names the command can emit.
    public var outputSchemas: [String]
    /// Notable options.
    public var options: [String]
    /// Runnable examples.
    public var examples: [Example]

    public init(
        path: [String],
        summary: String,
        intentTags: [String],
        avoidFor: [String],
        readOnly: Bool,
        sourceModes: [String],
        captureCost: String,
        outputSchemas: [String],
        options: [String],
        examples: [Example]
    ) {
        self.path = path
        self.summary = summary
        self.intentTags = intentTags
        self.avoidFor = avoidFor
        self.readOnly = readOnly
        self.sourceModes = sourceModes
        self.captureCost = captureCost
        self.outputSchemas = outputSchemas
        self.options = options
        self.examples = examples
    }

    fileprivate func json() -> [String: Any] {
        [
            "path": path,
            "summary": summary,
            "intentTags": intentTags,
            "avoidFor": avoidFor,
            "readOnly": readOnly,
            "sourceModes": sourceModes,
            "captureCost": captureCost,
            "outputSchemas": outputSchemas,
            "options": options,
            "examples": examples.map { ["argv": $0.argv, "answers": $0.answers] },
        ]
    }
}

/// The implemented-command manifest behind `atomic capabilities --json`.
public enum DiagnosticsCLICapabilities {
    /// The manifest schema name.
    public static let schema = "atomic.cli-capabilities"

    /// Descriptors for every command implemented in this checkout (deterministic order).
    /// Attached examples require a running host with its diagnostics endpoint explicitly enabled;
    /// `auto` reads local discovery, while an explicit socket also needs its authentication token.
    /// Offline width/height options do not resize an attached host's viewport.
    public static func descriptors() -> [DiagnosticsCommandDescriptor] {
        [
            DiagnosticsCommandDescriptor(
                path: ["inspect-world"],
                summary: "Inspect a loaded scene's authoring hierarchy or its render-world frame snapshot",
                intentTags: ["scene.hierarchy", "scene.transforms", "scene.components", "authoring-to-render"],
                avoidFor: ["compiler-error", "process-rss", "render-pass-scheduling"],
                readOnly: true,
                sourceModes: ["offline", "attached"],
                captureCost: "oneShot",
                outputSchemas: ["atomic.world-inspection@1"],
                options: ["--connect auto|<socket>", "--token <token>", "--json", "--world authoring|render", "--detail ids|summary|standard|full", "--name <glob>", "--has <component>", "--limit N", "--compact"],
                examples: [
                    .init(argv: ["inspect-world", "--connect", "auto", "--world", "render"],
                          answers: "Inspect the live scene of a host launched with its opt-in diagnostics endpoint"),
                    .init(argv: ["inspect-world", "Scene.ascene", "--world", "authoring", "--has", "camera"],
                          answers: "Which authoring nodes carry a camera, with transforms and bounds"),
                    .init(argv: ["inspect-world", "Scene.ascene", "--world", "render"],
                          answers: "Which render items were submitted for a frame and where they are"),
                ]
            ),
            DiagnosticsCommandDescriptor(
                path: ["graph", "render"],
                summary: "Inspect a compiled offscreen graph or an opt-in attached host viewport graph",
                intentTags: ["render.pass-scheduling", "render.pass-culling", "render.resource-lifetime", "render.resource-aliasing"],
                avoidFor: ["compiler-error", "process-rss", "gameplay-state"],
                readOnly: true,
                sourceModes: ["offline", "attached"],
                captureCost: "oneShot",
                outputSchemas: ["atomic.render-graph@1"],
                options: ["--connect auto|<socket>", "--token <token>", "--json", "--width N", "--height N", "--compact"],
                examples: [
                    .init(argv: ["graph", "render", "--connect", "auto"],
                          answers: "Inspect the viewport graph of a host launched with its opt-in diagnostics endpoint"),
                    .init(argv: ["graph", "render", "Scene.ascene", "--width", "1280", "--height", "720"],
                          answers: "Which passes were scheduled or culled, and how resources alias, for one compiled frame"),
                ]
            ),
        ]
    }

    /// The `atomic.cli-capabilities@1` manifest as a JSON object.
    public static func manifest() -> [String: Any] {
        [
            "schema": schema,
            "schemaVersion": ["major": 1, "minor": 0],
            "engine": [
                "version": DiagnosticEngineInfo.revision,
                "buildConfiguration": DiagnosticEngineInfo.buildConfiguration,
            ],
            "commands": descriptors().map { $0.json() },
        ]
    }

    /// The manifest serialized as canonical JSON bytes.
    public static func manifestJSON(pretty: Bool = true) throws -> Data {
        try DiagnosticJSON.data(manifest(), pretty: pretty)
    }
}

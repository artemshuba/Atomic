//
//  RenderGraphInspection.swift
//  AtomicBase
//
//  Created by Artem Shuba on 17/07/2025.
//

import Foundation

/// Formats a ``RenderGraphInspectionSnapshot`` into an `atomic.render-graph@1` JSON object: the
/// declared/scheduled/culled passes, resource ownership/lifetime/aliasing, and dependency edges of an
/// actually compiled frame graph.
///
/// Deterministic (sorted keys; scheduled passes in execution order, then culled in declaration order;
/// resources by name). Feature-activation reasons and exact transient memory are not yet available
/// (their producers don't exist), so `featureDecisions` is empty and `memory.availability` is
/// `descriptorIncomplete` — reported honestly, never faked as zero.
public enum RenderGraphInspector {
    /// The schema name for render-graph payloads.
    public static let schema = "atomic.render-graph"

    /// Inspects `snapshot`, returning the payload as a JSON object.
    /// - Parameters:
    ///   - snapshot: The compiled-graph snapshot.
    ///   - sourcePath: Optional source, recorded as the capture correlation id.
    ///   - state: Capture state (`"compiled"` — GPU work may not have run; `"completed"` if timings
    ///     were attached).
    ///   - backend: Optional renderer backend (e.g. `"metal"`) for the `renderer` block.
    ///   - path: Optional render path label (e.g. `"offscreenRaster"`); an offline offscreen capture
    ///     is not the live viewport graph, so label it honestly.
    ///   - viewport: Optional captured viewport size in pixels.
    public static func inspect(
        _ snapshot: RenderGraphInspectionSnapshot,
        sourcePath: String? = nil,
        state: String = "compiled",
        backend: String? = nil,
        path: String? = nil,
        viewport: (width: Int, height: Int)? = nil,
        source: DiagnosticSource = .offline
    ) -> [String: Any] {
        let scheduled = snapshot.passes
            .filter { $0.disposition == .scheduled }
            .sorted { ($0.executionIndex ?? 0) < ($1.executionIndex ?? 0) }
        let culled = snapshot.passes
            .filter { $0.disposition == .culled }
            .sorted { $0.declarationIndex < $1.declarationIndex }

        let capture = DiagnosticCaptureInfo(
            id: "capture:\(source.rawValue)",
            sessionId: "session:\(source.rawValue)",
            correlationId: sourcePath,
            source: source,
            state: state
        )
        var payload = DiagnosticEnvelope(schema: schema, capture: capture).header()
        if backend != nil || path != nil || viewport != nil {
            var rendererBlock: [String: Any] = [:]
            if let backend { rendererBlock["backend"] = backend }
            if let path { rendererBlock["path"] = path }
            if let viewport { rendererBlock["viewport"] = ["width": viewport.width, "height": viewport.height] }
            payload["renderer"] = rendererBlock
        }
        payload["summary"] = [
            "declaredPassCount": snapshot.passes.count,
            "scheduledPassCount": scheduled.count,
            "culledPassCount": culled.count,
            "resourceCount": snapshot.resources.count,
            "transientSlotCount": snapshot.transientSlotCount,
        ]
        payload["passes"] = (scheduled + culled).map(passJSON)
        payload["resources"] = snapshot.resources
            .sorted { $0.name < $1.name }
            .map(resourceJSON)
        payload["edges"] = snapshot.edges
            .sorted { edgeSortKey($0) < edgeSortKey($1) }
            .map(edgeJSON)
        payload["featureDecisions"] = snapshot.featureDecisions
            .sorted { $0.feature < $1.feature }
            .map { ["feature": $0.feature, "state": $0.enabled ? "enabled" : "disabled", "reason": $0.reason.rawValue] }
        if let memory = snapshot.memory {
            payload["memory"] = [
                "availability": memory.availability,
                "logicalTransientBytes": memory.logicalTransientBytes,
                "physicalTransientBytes": memory.physicalTransientBytes,
                "aliasingSavedBytes": memory.aliasingSavedBytes,
            ]
        } else {
            // No capturer supplied pixel-format sizes (e.g. a bare offline graph).
            payload["memory"] = ["availability": "descriptorIncomplete"]
        }
        return payload
    }

    /// Serializes ``inspect(_:sourcePath:state:backend:path:viewport:)`` to canonical JSON bytes.
    public static func inspectJSON(
        _ snapshot: RenderGraphInspectionSnapshot,
        sourcePath: String? = nil,
        state: String = "compiled",
        backend: String? = nil,
        path: String? = nil,
        viewport: (width: Int, height: Int)? = nil,
        pretty: Bool = true
    ) throws -> Data {
        try DiagnosticJSON.data(
            inspect(snapshot, sourcePath: sourcePath, state: state, backend: backend, path: path, viewport: viewport),
            pretty: pretty
        )
    }

    private static func passJSON(_ pass: RenderGraphInspectionSnapshot.Pass) -> [String: Any] {
        var object: [String: Any] = [
            "id": pass.name,
            "declarationIndex": pass.declarationIndex,
            "disposition": pass.disposition.rawValue,
            "reads": pass.reads,
            "writes": pass.writes,
        ]
        if let executionIndex = pass.executionIndex {
            object["executionIndex"] = executionIndex
        }
        if let cullReason = pass.cullReason {
            object["cullReason"] = cullReason
        }
        return object
    }

    private static func resourceJSON(_ resource: RenderGraphInspectionSnapshot.Resource) -> [String: Any] {
        var object: [String: Any] = [
            "id": resource.name,
            "ownership": resource.ownership,
        ]
        if let descriptor = resource.descriptor {
            object["descriptor"] = [
                "width": descriptor.width,
                "height": descriptor.height,
                "format": Int(clamping: descriptor.format),
                "usage": Int(clamping: descriptor.usage),
            ]
        }
        if let first = resource.firstExecutionIndex, let last = resource.lastExecutionIndex {
            object["lifetime"] = ["firstExecutionIndex": first, "lastExecutionIndex": last]
        }
        if let slot = resource.aliasSlot {
            object["aliasSlot"] = "transient:\(slot)"
        }
        if let logicalBytes = resource.logicalBytes {
            object["memory"] = ["availability": "available", "logicalBytes": logicalBytes]
        }
        return object
    }

    private static func edgeJSON(_ edge: RenderGraphInspectionSnapshot.Edge) -> [String: Any] {
        [
            "from": edge.from,
            "to": edge.to,
            "resource": edge.resource,
            "hazard": edge.hazard.rawValue,
        ]
    }

    private static func edgeSortKey(_ edge: RenderGraphInspectionSnapshot.Edge) -> String {
        "\(edge.from)|\(edge.to)|\(edge.resource)|\(edge.hazard.rawValue)"
    }
}

//
//  RenderSnapshotInspection.swift
//  AtomicBase
//
//  Created by Artem Shuba on 17/07/2025.
//

import Foundation

/// Read-only inspection of a `RenderFrameSnapshot` — the exact immutable per-frame state submitted to
/// the renderer — emitted as an `atomic.world-inspection@1` object with `world.kind = "render"`.
///
/// Unlike ``AuthoringWorldInspector`` (the live scene graph), this reports only what is present in the
/// captured frame: the render items that survived collection/culling, their world transforms, mesh
/// keys, bounds, material kind, and the frame's lights. A snapshot can be produced headlessly with
/// `RenderFrameSnapshot.make(scene:camera:)`, so this works offline with no window or GPU frame.
public enum RenderSnapshotInspector {
    /// The schema name for world-inspection payloads.
    public static let schema = "atomic.world-inspection"

    /// Inspects `snapshot`, returning the payload as a JSON object.
    /// - Parameters:
    ///   - snapshot: The captured frame snapshot.
    ///   - sourcePath: Optional source, recorded as the capture correlation id.
    ///   - detail: How much per-entity detail to include.
    ///   - filter: Name-glob and limit filters (component filter does not apply to render items).
    @MainActor
    public static func inspect(
        snapshot: RenderFrameSnapshot,
        sourcePath: String? = nil,
        detail: InspectionDetail = .standard,
        filter: AuthoringWorldFilter = AuthoringWorldFilter(),
        source: DiagnosticSource = .offline
    ) -> [String: Any] {
        let store = snapshot.visibleItems
        let total = store.hot.count

        var matchedIndices: [Int] = []
        matchedIndices.reserveCapacity(total)
        for index in 0..<total where nameMatches(store.cold[index].nodeName, globs: filter.nameGlobs) {
            matchedIndices.append(index)
        }
        let returnedIndices = filter.limit.map { Array(matchedIndices.prefix(max(0, $0))) } ?? matchedIndices
        let entities = returnedIndices.map { renderEntity(store.hot[$0], cold: store.cold[$0], index: $0, detail: detail) }

        let capture = DiagnosticCaptureInfo(
            id: "capture:\(source.rawValue)",
            sessionId: "session:\(source.rawValue)",
            correlationId: sourcePath,
            source: source
        )
        var payload = DiagnosticEnvelope(schema: schema, capture: capture).header()
        payload["world"] = [
            "kind": "render",
            "model": "frameSnapshot",
            "coordinateSystem": ["up": "+Y", "handedness": "right", "units": "meters"],
        ]
        payload["renderer"] = [
            "viewport": ["width": snapshot.target.width, "height": snapshot.target.height],
            "sceneTriangleCount": snapshot.sceneTriangleCount,
            "culledMeshCount": snapshot.culledMeshCount,
        ]
        payload["summary"] = [
            "totalEntityCount": total,
            "matchedEntityCount": matchedIndices.count,
            "returnedEntityCount": entities.count,
            "truncated": entities.count < matchedIndices.count,
        ]
        payload["entities"] = entities
        payload["lights"] = snapshot.lights.map(light)
        return payload
    }

    /// Serializes ``inspect(snapshot:sourcePath:detail:filter:)`` to canonical JSON bytes.
    @MainActor
    public static func inspectJSON(
        snapshot: RenderFrameSnapshot,
        sourcePath: String? = nil,
        detail: InspectionDetail = .standard,
        filter: AuthoringWorldFilter = AuthoringWorldFilter(),
        pretty: Bool = true
    ) throws -> Data {
        try DiagnosticJSON.data(inspect(snapshot: snapshot, sourcePath: sourcePath, detail: detail, filter: filter), pretty: pretty)
    }

    // MARK: - Entities

    private static func renderEntity(_ hot: RasterRenderItemHot, cold: RasterRenderItemCold, index: Int, detail: InspectionDetail) -> [String: Any] {
        var object: [String: Any] = [
            "id": "render-instance:\(index)",
            "name": cold.nodeName,
        ]
        if detail != .ids {
            object["traversalIndex"] = hot.traversalIndex
            let translation = hot.worldMatrix * Vector4(0, 0, 0, 1)
            object["worldPosition"] = DiagnosticJSON.vector(Vector3(translation.x, translation.y, translation.z))
        }
        if detail == .standard || detail == .full {
            object["renderLayer"] = String(describing: hot.renderLayer)
            object["materialKind"] = String(describing: hot.materialKind)
            object["mesh"] = [
                "contentVersion": Int(clamping: hot.mesh.contentVersion),
                "vertexCount": hot.vertexCount,
                "triangleCount": hot.triangleCount,
            ]
            if let bounds = hot.worldBounds {
                object["worldBounds"] = [
                    "min": DiagnosticJSON.vector(bounds.min),
                    "max": DiagnosticJSON.vector(bounds.max),
                ]
            }
        }
        return object
    }

    private static func light(_ light: RenderLight) -> [String: Any] {
        [
            "type": String(describing: light.type),
            "position": DiagnosticJSON.vector(light.position),
            "direction": DiagnosticJSON.vector(light.direction),
            "color": DiagnosticJSON.vector(light.color),
            "intensity": DiagnosticJSON.number(Double(light.intensity)),
            "range": DiagnosticJSON.number(Double(light.range)),
            "castsShadows": light.castsShadows,
        ]
    }

    private static func nameMatches(_ name: String, globs: [String]) -> Bool {
        guard !globs.isEmpty else { return true }
        return globs.contains { glob($0, matches: name) }
    }

    private static func glob(_ pattern: String, matches name: String) -> Bool {
        if pattern == "*" { return true }
        let hasLeading = pattern.hasPrefix("*")
        let hasTrailing = pattern.hasSuffix("*")
        let core = pattern.trimmingCharacters(in: CharacterSet(charactersIn: "*"))
        switch (hasLeading, hasTrailing) {
        case (true, true): return name.contains(core)
        case (true, false): return name.hasSuffix(core)
        case (false, true): return name.hasPrefix(core)
        case (false, false): return name == pattern
        }
    }
}

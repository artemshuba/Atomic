//
//  DiagnosticsRequestRouter.swift
//  AtomicBase
//
//  Created by Artem Shuba on 17/07/2025.
//

import Foundation

/// Live state a ``DiagnosticsRequestRouter`` reads on the main actor to answer an attached request.
/// A host (the editor) supplies these accessors for its current document; the engine never reaches
/// into host state on its own.
public struct DiagnosticsCaptureSource: Sendable {
    /// The current live scene, or `nil` if none is loaded.
    public var scene: @MainActor () -> Scene?
    /// The camera node that drives the current viewport (override, else scene active camera).
    public var camera: @MainActor () -> Node?
    /// Captures one live frame graph inspection snapshot (arm + render + take), or `nil` if
    /// unavailable. Host-provided because forcing a frame is host/render-loop policy.
    public var captureRenderGraph: @MainActor () async -> RenderGraphInspectionSnapshot?

    /// Creates a capture source.
    public init(
        scene: @escaping @MainActor () -> Scene?,
        camera: @escaping @MainActor () -> Node?,
        captureRenderGraph: @escaping @MainActor () async -> RenderGraphInspectionSnapshot?
    ) {
        self.scene = scene
        self.camera = camera
        self.captureRenderGraph = captureRenderGraph
    }
}

/// Decodes an attached diagnostics request and produces the response JSON by capturing the host's
/// live state through a ``DiagnosticsCaptureSource``. The same read-only inspectors used offline serve
/// the attached case; only the capture `source` differs (`attached`).
///
/// Request shape: `{ "op": "inspect-world", "world": "authoring"|"render", "detail": ..., "name": [..],
/// "has": [..], "limit": N }` or `{ "op": "graph-render" }`. Errors return an `atomic.error@1` object.
public enum DiagnosticsRequestRouter {
    @MainActor
    public static func handle(_ requestBytes: Data, source: DiagnosticsCaptureSource) async -> Data {
        guard let object = (try? JSONSerialization.jsonObject(with: requestBytes)) as? [String: Any],
              let op = object["op"] as? String else {
            return errorResponse(code: "badRequest", message: "request must be a JSON object with an 'op'")
        }

        switch op {
        case "inspect-world":
            return inspectWorld(object, source: source)
        case "graph-render":
            guard let snapshot = await source.captureRenderGraph() else {
                return errorResponse(code: "captureUnavailable", message: "no frame graph could be captured")
            }
            let payload = RenderGraphInspector.inspect(
                snapshot, state: "completed", backend: "metal", path: "liveViewport", source: .attached
            )
            return encode(payload)
        default:
            return errorResponse(code: "unknownOp", message: "unknown op '\(op)'")
        }
    }

    @MainActor
    private static func inspectWorld(_ object: [String: Any], source: DiagnosticsCaptureSource) -> Data {
        guard let scene = source.scene() else {
            return errorResponse(code: "noScene", message: "no live scene is loaded")
        }
        let world = object["world"] as? String ?? "authoring"
        let detail = (object["detail"] as? String).flatMap(InspectionDetail.init(rawValue:)) ?? .standard
        let filter = decodeFilter(object)

        switch world {
        case "authoring":
            return encode(AuthoringWorldInspector.inspect(scene: scene, detail: detail, filter: filter, source: .attached))
        case "render":
            guard let camera = source.camera()?.getComponent(CameraComponent.self) else {
                return errorResponse(code: "noCamera", message: "no active camera for a render-world capture")
            }
            let snapshot = RenderFrameSnapshot.make(scene: scene, camera: camera)
            return encode(RenderSnapshotInspector.inspect(snapshot: snapshot, detail: detail, filter: filter, source: .attached))
        default:
            return errorResponse(code: "badWorld", message: "world must be 'authoring' or 'render'")
        }
    }

    private static func decodeFilter(_ object: [String: Any]) -> AuthoringWorldFilter {
        func strings(_ key: String) -> [String] {
            if let array = object[key] as? [String] { return array }
            if let single = object[key] as? String { return [single] }
            return []
        }
        return AuthoringWorldFilter(
            nameGlobs: strings("name"),
            requiredComponents: strings("has"),
            limit: (object["limit"] as? NSNumber)?.intValue
        )
    }

    private static func encode(_ payload: [String: Any]) -> Data {
        (try? DiagnosticJSON.data(payload, pretty: false)) ?? errorResponse(code: "encodeFailed", message: "could not encode response")
    }

    private static func errorResponse(code: String, message: String) -> Data {
        let object: [String: Any] = [
            "schema": "atomic.error",
            "schemaVersion": ["major": 1, "minor": 0],
            "error": ["code": code, "message": message],
        ]
        return (try? DiagnosticJSON.data(object, pretty: false)) ?? Data(#"{"error":"encodeFailed"}"#.utf8)
    }
}

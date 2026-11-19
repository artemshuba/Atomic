//
//  AuthoringWorldInspection.swift
//  AtomicBase
//
//  Created by Artem Shuba on 17/07/2025.
//

import Foundation

/// How much per-entity detail an inspection emits.
public enum InspectionDetail: String, Sendable {
    /// Ids and names only.
    case ids
    /// Adds parent, visibility, and child count.
    case summary
    /// Adds world transform, component summaries, and bounds.
    case standard
    /// Adds local transform, revisions, and heavier component fields.
    case full

    fileprivate var rank: Int {
        switch self {
        case .ids: return 0
        case .summary: return 1
        case .standard: return 2
        case .full: return 3
        }
    }

    fileprivate func includes(_ other: InspectionDetail) -> Bool {
        rank >= other.rank
    }
}

/// Filters applied to an authoring-world inspection before the entity limit.
public struct AuthoringWorldFilter: Sendable {
    /// Glob patterns (`*` wildcard); an entity matches if its name matches any. Empty = all names.
    public var nameGlobs: [String]
    /// Required component type names (AND); an entity must have every one. Empty = no requirement.
    public var requiredComponents: [String]
    /// Maximum entities returned after filtering (`nil` = no limit).
    public var limit: Int?

    /// Creates a filter (permissive by default).
    public init(nameGlobs: [String] = [], requiredComponents: [String] = [], limit: Int? = nil) {
        self.nameGlobs = nameGlobs
        self.requiredComponents = requiredComponents
        self.limit = limit
    }
}

/// Read-only inspection of a `Scene`'s authoring hierarchy: nodes, transforms, components, and bounds,
/// emitted as an `atomic.world-inspection@1` JSON object. Offline and deterministic — the same scene
/// produces byte-identical output — so it suits golden tests, CI, and automation.
public enum AuthoringWorldInspector {
    /// The schema name for world-inspection payloads.
    public static let schema = "atomic.world-inspection"

    /// Inspects `scene`, returning the payload as a JSON object.
    /// - Parameters:
    ///   - scene: The scene to walk (pre-order from the root).
    ///   - sourcePath: Optional source file, recorded as the capture correlation id.
    ///   - detail: How much per-entity detail to include.
    ///   - filter: Name/component/limit filters applied before truncation.
    @MainActor
    public static func inspect(
        scene: Scene,
        sourcePath: String? = nil,
        detail: InspectionDetail = .standard,
        filter: AuthoringWorldFilter = AuthoringWorldFilter(),
        source: DiagnosticSource = .offline
    ) -> [String: Any] {
        // Stable pre-order traversal assigns entity ids and parent references.
        var flat: [(node: Node, index: Int, parent: Int?)] = []
        func walk(_ node: Node, parent: Int?) {
            let index = flat.count
            flat.append((node, index, parent))
            for child in node.children {
                walk(child, parent: index)
            }
        }
        walk(scene.root, parent: nil)

        let matched = flat.filter { matches($0.node, filter: filter) }
        let returned = filter.limit.map { Array(matched.prefix(max(0, $0))) } ?? matched
        let entities = returned.map { entity($0.node, index: $0.index, parent: $0.parent, detail: detail) }

        let capture = DiagnosticCaptureInfo(
            id: "capture:\(source.rawValue)",
            sessionId: "session:\(source.rawValue)",
            correlationId: sourcePath,
            source: source
        )
        var payload = DiagnosticEnvelope(schema: schema, capture: capture).header()
        payload["world"] = [
            "kind": "authoring",
            "model": "sceneGraph",
            "contentRevision": Int(clamping: scene.revisions.contentRevision),
            "coordinateSystem": ["up": "+Y", "handedness": "right", "units": "meters"],
        ]
        payload["summary"] = [
            "totalEntityCount": flat.count,
            "matchedEntityCount": matched.count,
            "returnedEntityCount": entities.count,
            "truncated": entities.count < matched.count,
        ]
        payload["entities"] = entities
        return payload
    }

    /// Serializes ``inspect(scene:sourcePath:detail:filter:)`` to canonical JSON bytes.
    @MainActor
    public static func inspectJSON(
        scene: Scene,
        sourcePath: String? = nil,
        detail: InspectionDetail = .standard,
        filter: AuthoringWorldFilter = AuthoringWorldFilter(),
        source: DiagnosticSource = .offline,
        pretty: Bool = true
    ) throws -> Data {
        try DiagnosticJSON.data(inspect(scene: scene, sourcePath: sourcePath, detail: detail, filter: filter, source: source), pretty: pretty)
    }

    // MARK: - Entity

    @MainActor
    private static func entity(_ node: Node, index: Int, parent: Int?, detail: InspectionDetail) -> [String: Any] {
        var object: [String: Any] = [
            "id": "entity:\(index)",
            "name": node.name,
        ]
        if let parent {
            object["parent"] = "entity:\(parent)"
        }
        if detail.includes(.summary) {
            object["visible"] = node.isVisible
            object["selectable"] = node.isSelectable
            object["childCount"] = node.children.count
        }
        if detail.includes(.standard) {
            object["worldPosition"] = DiagnosticJSON.vector(node.worldPosition)
            let components = node.components.map { component($0, detail: detail) }
            object["components"] = components
            if let bounds = node.getComponent(MeshComponent.self)?.worldBounds {
                object["worldBounds"] = [
                    "min": DiagnosticJSON.vector(bounds.min),
                    "max": DiagnosticJSON.vector(bounds.max),
                ]
            }
        }
        if detail.includes(.full) {
            object["localTransform"] = [
                "position": DiagnosticJSON.vector(node.position),
                "rotationEuler": DiagnosticJSON.vector(node.rotation),
                "scale": DiagnosticJSON.vector(node.scale),
            ]
            object["worldTransformVersion"] = Int(clamping: node.worldTransformVersion)
        }
        return object
    }

    @MainActor
    private static func component(_ component: Component, detail: InspectionDetail) -> [String: Any] {
        var object: [String: Any] = ["type": typeName(component)]
        switch component {
        case let mesh as MeshComponent:
            if let bounds = mesh.worldBounds {
                object["worldBounds"] = [
                    "min": DiagnosticJSON.vector(bounds.min),
                    "max": DiagnosticJSON.vector(bounds.max),
                ]
            }
            if detail.includes(.full) {
                object["triangleCount"] = mesh.mesh.indices.count / 3
            }
        case let camera as CameraComponent:
            object["fovYDegrees"] = DiagnosticJSON.number(Double(camera.fieldOfViewYDegrees))
            object["fovDegrees"] = DiagnosticJSON.number(Double(camera.fieldOfViewDegrees))
            object["fovAxis"] = camera.fieldOfViewAxis.rawValue
            object["near"] = DiagnosticJSON.number(Double(camera.near))
            object["far"] = DiagnosticJSON.number(Double(camera.far))
            object["aspect"] = DiagnosticJSON.number(Double(camera.aspect))
        case is LightComponent:
            object["detailsAvailability"] = "minimal"
        default:
            object["detailsAvailability"] = "unregistered"
        }
        return object
    }

    // MARK: - Matching

    @MainActor
    private static func matches(_ node: Node, filter: AuthoringWorldFilter) -> Bool {
        if !filter.nameGlobs.isEmpty, !filter.nameGlobs.contains(where: { glob($0, matches: node.name) }) {
            return false
        }
        if !filter.requiredComponents.isEmpty {
            let present = Set(node.components.map { typeName($0) })
            if !filter.requiredComponents.allSatisfy({ present.contains($0) }) {
                return false
            }
        }
        return true
    }

    /// A stable wire type name for a component: neutral names for engine built-ins, else the Swift
    /// type name. No reflection of a component's fields.
    private static func typeName(_ component: Component) -> String {
        if component is MeshComponent { return "meshRenderer" }
        if component is CameraComponent { return "camera" }
        if component is LightComponent { return "light" }
        return String(describing: type(of: component))
    }

    /// Minimal glob: `*` matches any run. Supports `*`, `prefix*`, `*suffix`, `*mid*`, and exact.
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

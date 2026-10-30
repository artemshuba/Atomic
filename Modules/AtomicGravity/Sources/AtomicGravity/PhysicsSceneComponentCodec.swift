import Foundation
import AtomicBase

/// Bridges AtomicGravity runtime components to the opaque `.ascene` component-bag channel.
///
/// `AtomicBase` deliberately treats scene component payloads as namespaced JSON. This codec is the
/// AtomicGravity-owned schema for rigid bodies and colliders: the editor can save live components into
/// the bag, and scene loading can rebuild live components from the bag through a builder registry.
@MainActor
public enum PhysicsSceneComponentCodec {
    public static let rigidBodyNamespace = "gravity.rigidBody"
    public static let colliderNamespace = "gravity.collider"

    public static func makeBuilderRegistry() -> SceneComponentBuilderRegistry {
        let registry = SceneComponentBuilderRegistry()
        registerBuilders(in: registry)
        return registry
    }

    public static func registerBuilders(in registry: SceneComponentBuilderRegistry) {
        registry.register(namespace: rigidBodyNamespace) { payload, node in
            let decoded = try decodeRigidBody(payload)
            if let existing = node.getComponent(RigidBodyComponent.self) {
                apply(decoded, to: existing)
            } else {
                node.addComponent(decoded)
            }
        }

        registry.register(namespace: colliderNamespace) { payload, node in
            let decoded = try decodeCollider(payload)
            if let existing = node.getComponent(ColliderComponent.self) {
                apply(decoded, to: existing)
            } else {
                node.addComponent(decoded)
            }
        }
    }

    /// Returns component-bag entries with any live AtomicGravity components encoded over the preserved
    /// opaque entries. Existing physics entries are left alone when no live component exists; explicit
    /// editor add/remove paths call ``syncPhysicsComponentPayloads(on:)`` to remove stale entries.
    public static func componentEntries(
        for node: Node,
        preserving preserved: [String: JSONValue]
    ) -> [String: JSONValue] {
        var entries = preserved
        if let rigidBody = node.getComponent(RigidBodyComponent.self) {
            entries[rigidBodyNamespace] = encode(rigidBody)
        }
        if let collider = node.getComponent(ColliderComponent.self) {
            entries[colliderNamespace] = encode(collider)
        }
        return entries
    }

    /// Synchronizes the node's persisted physics payloads with its current live physics components.
    ///
    /// Use after editor add/remove/undo/redo/value edits so a removed component does not survive in the
    /// opaque bag and reappear on the next reload.
    public static func syncPhysicsComponentPayloads(on node: Node) {
        var bag = node.sceneComponentBag
        if let rigidBody = node.getComponent(RigidBodyComponent.self) {
            bag.setPayload(encode(rigidBody), for: rigidBodyNamespace)
        } else {
            bag.removePayload(for: rigidBodyNamespace)
        }

        if let collider = node.getComponent(ColliderComponent.self) {
            bag.setPayload(encode(collider), for: colliderNamespace)
        } else {
            bag.removePayload(for: colliderNamespace)
        }
        node.setSceneComponentBag(bag)
    }

    public static func syncPhysicsComponentPayloadIfNeeded(for component: AnyObject) {
        if let rigidBody = component as? RigidBodyComponent, let node = rigidBody.node {
            syncPhysicsComponentPayloads(on: node)
        } else if let collider = component as? ColliderComponent, let node = collider.node {
            syncPhysicsComponentPayloads(on: node)
        }
    }
}

private extension PhysicsSceneComponentCodec {
    static func encode(_ body: RigidBodyComponent) -> JSONValue {
        .object([
            "version": .number(1),
            "type": .string(encode(body.bodyType)),
            "mass": .number(Double(body.mass)),
            "linearVelocity": vector(body.linearVelocity),
            "angularVelocity": vector(body.angularVelocity),
            "linearDamping": .number(Double(body.linearDamping)),
            "angularDamping": .number(Double(body.angularDamping)),
            "gravityScale": .number(Double(body.gravityScale)),
            "simulate": .bool(body.isSimulationEnabled)
        ])
    }

    static func decodeRigidBody(_ payload: JSONValue) throws -> RigidBodyComponent {
        let object = try object(payload)
        return RigidBodyComponent(
            bodyType: try decodeBodyType(optionalString(object["type"]) ?? "dynamic"),
            mass: optionalFloat(object["mass"]) ?? 1,
            linearVelocity: optionalVector(object["linearVelocity"]) ?? .zero,
            angularVelocity: optionalVector(object["angularVelocity"]) ?? .zero,
            linearDamping: optionalFloat(object["linearDamping"]) ?? 0.02,
            angularDamping: optionalFloat(object["angularDamping"]) ?? 0.02,
            gravityScale: optionalFloat(object["gravityScale"]) ?? 1,
            isSimulationEnabled: optionalBool(object["simulate"]) ?? true
        )
    }

    static func apply(_ source: RigidBodyComponent, to target: RigidBodyComponent) {
        target.bodyType = source.bodyType
        target.mass = source.mass
        target.linearVelocity = source.linearVelocity
        target.angularVelocity = source.angularVelocity
        target.linearDamping = source.linearDamping
        target.angularDamping = source.angularDamping
        target.gravityScale = source.gravityScale
        target.isSimulationEnabled = source.isSimulationEnabled
    }

    static func encode(_ collider: ColliderComponent) -> JSONValue {
        .object([
            "version": .number(1),
            "center": vector(collider.center),
            "shape": encode(collider.shape),
            "material": encode(collider.material),
            "trigger": .bool(collider.isTrigger)
        ])
    }

    static func decodeCollider(_ payload: JSONValue) throws -> ColliderComponent {
        let object = try object(payload)
        return ColliderComponent(
            shape: try decodeShape(required(object["shape"], "shape")),
            center: optionalVector(object["center"]) ?? .zero,
            material: try object["material"].map(decodeMaterial) ?? PhysicsMaterial(),
            isTrigger: optionalBool(object["trigger"]) ?? false
        )
    }

    static func apply(_ source: ColliderComponent, to target: ColliderComponent) {
        target.center = source.center
        target.shape = source.shape
        target.material = source.material
        target.isTrigger = source.isTrigger
    }

    static func encode(_ shape: CollisionShape) -> JSONValue {
        switch shape {
        case let .sphere(radius):
            return .object(["type": .string("sphere"), "radius": .number(Double(radius))])
        case let .box(size):
            return .object(["type": .string("box"), "size": vector(size)])
        case let .plane(normal, offset):
            return .object(["type": .string("plane"), "normal": vector(normal), "offset": .number(Double(offset))])
        case let .convexHull(hull):
            return .object([
                "type": .string("convexHull"),
                "vertices": .array(hull.vertices.map(vector)),
                "faces": .array(hull.faces.map { face in
                    .object([
                        "normal": vector(face.normal),
                        "indices": .array(face.indices.map { .number(Double($0)) })
                    ])
                })
            ])
        case let .compound(children):
            return .object([
                "type": .string("compound"),
                "children": .array(children.map { child in
                    .object([
                        "shape": encode(child.shape),
                        "center": vector(child.center)
                    ])
                })
            ])
        case let .capsule(radius, height):
            return .object([
                "type": .string("capsule"),
                "radius": .number(Double(radius)),
                "height": .number(Double(height))
            ])
        case let .triangleMesh(mesh):
            // Inline flat arrays (x, y, z per vertex; three indices per triangle). Large meshes make
            // large scene files; a mesh asset reference is the follow-up once collision assets exist.
            return .object([
                "type": .string("triangleMesh"),
                "positions": .array(mesh.positions.flatMap { [
                    .number(Double($0.x)), .number(Double($0.y)), .number(Double($0.z))
                ] }),
                "indices": .array(mesh.indices.map { .number(Double($0)) })
            ])
        }
    }

    static func decodeShape(_ payload: JSONValue) throws -> CollisionShape {
        let shapeObject = try object(payload)
        let type = optionalString(shapeObject["type"]) ?? "box"
        switch type {
        case "sphere":
            return .sphere(radius: optionalFloat(shapeObject["radius"]) ?? 0.5)
        case "box":
            return .box(size: optionalVector(shapeObject["size"]) ?? Vector3(1, 1, 1))
        case "plane":
            return .plane(
                normal: optionalVector(shapeObject["normal"]) ?? Vector3(0, 1, 0),
                offset: optionalFloat(shapeObject["offset"]) ?? 0
            )
        case "convexHull":
            let vertices = try array(required(shapeObject["vertices"], "vertices")).map { try vector($0) }
            let faces = try array(required(shapeObject["faces"], "faces")).map { payload in
                let face = try object(payload)
                return ConvexHull.Face(
                    normal: optionalVector(face["normal"]) ?? .zero,
                    indices: try array(required(face["indices"], "indices")).map { try int($0) }
                )
            }
            return .convexHull(ConvexHull(vertices: vertices, faces: faces))
        case "compound":
            let children = try array(shapeObject["children"] ?? .array([])).map { payload in
                let child = try object(payload)
                return CompoundChild(
                    shape: try decodeShape(required(child["shape"], "shape")),
                    center: optionalVector(child["center"]) ?? .zero
                )
            }
            return .compound(children: children)
        case "capsule":
            return .capsule(
                radius: optionalFloat(shapeObject["radius"]) ?? 0.5,
                height: optionalFloat(shapeObject["height"]) ?? 2
            )
        case "triangleMesh":
            let coordinates = try array(required(shapeObject["positions"], "positions")).map { payload in
                guard let value = optionalFloat(payload) else {
                    throw PhysicsSceneComponentCodecError.invalidPayload("Expected numeric mesh positions.")
                }
                return value
            }
            guard coordinates.count.isMultiple(of: 3) else {
                throw PhysicsSceneComponentCodecError.invalidPayload("Mesh positions must be x, y, z triples.")
            }
            let positions = stride(from: 0, to: coordinates.count, by: 3).map {
                Vector3(coordinates[$0], coordinates[$0 + 1], coordinates[$0 + 2])
            }
            let indices = try array(required(shapeObject["indices"], "indices")).map { try int($0) }
            do {
                return .triangleMesh(try TriangleMeshShape(positions: positions, indices: indices))
            } catch {
                throw PhysicsSceneComponentCodecError.invalidPayload(
                    "Invalid triangle mesh: \(error.localizedDescription)"
                )
            }
        default:
            throw PhysicsSceneComponentCodecError.unsupportedShape(type)
        }
    }

    static func encode(_ material: PhysicsMaterial) -> JSONValue {
        .object([
            "friction": .number(Double(material.friction)),
            "restitution": .number(Double(material.restitution)),
            "density": .number(Double(material.density))
        ])
    }

    static func decodeMaterial(_ payload: JSONValue) throws -> PhysicsMaterial {
        let object = try object(payload)
        return PhysicsMaterial(
            friction: optionalFloat(object["friction"]) ?? 0.6,
            restitution: optionalFloat(object["restitution"]) ?? 0.1,
            density: optionalFloat(object["density"]) ?? 1
        )
    }

    static func encode(_ type: RigidBodyType) -> String {
        switch type {
        case .static: return "static"
        case .dynamic: return "dynamic"
        case .kinematic: return "kinematic"
        }
    }

    static func decodeBodyType(_ value: String) throws -> RigidBodyType {
        switch value {
        case "static": return .static
        case "dynamic": return .dynamic
        case "kinematic": return .kinematic
        default: throw PhysicsSceneComponentCodecError.unsupportedBodyType(value)
        }
    }

    static func vector(_ value: Vector3) -> JSONValue {
        .array([.number(Double(value.x)), .number(Double(value.y)), .number(Double(value.z))])
    }

    static func vector(_ payload: JSONValue) throws -> Vector3 {
        let values = try array(payload)
        guard values.count >= 3,
              let x = optionalFloat(values[0]),
              let y = optionalFloat(values[1]),
              let z = optionalFloat(values[2]) else {
            throw PhysicsSceneComponentCodecError.invalidPayload("Expected a 3-number vector.")
        }
        return Vector3(x, y, z)
    }

    static func optionalVector(_ payload: JSONValue?) -> Vector3? {
        guard let payload else { return nil }
        return try? vector(payload)
    }

    static func object(_ payload: JSONValue) throws -> [String: JSONValue] {
        guard case let .object(value) = payload else {
            throw PhysicsSceneComponentCodecError.invalidPayload("Expected object payload.")
        }
        return value
    }

    static func array(_ payload: JSONValue) throws -> [JSONValue] {
        guard case let .array(value) = payload else {
            throw PhysicsSceneComponentCodecError.invalidPayload("Expected array payload.")
        }
        return value
    }

    static func required(_ payload: JSONValue?, _ key: String) throws -> JSONValue {
        guard let payload else {
            throw PhysicsSceneComponentCodecError.missingKey(key)
        }
        return payload
    }

    static func optionalString(_ payload: JSONValue?) -> String? {
        guard case let .string(value) = payload else { return nil }
        return value
    }

    static func optionalFloat(_ payload: JSONValue?) -> Float? {
        guard case let .number(value) = payload else { return nil }
        return Float(value)
    }

    static func optionalBool(_ payload: JSONValue?) -> Bool? {
        guard case let .bool(value) = payload else { return nil }
        return value
    }

    static func int(_ payload: JSONValue) throws -> Int {
        guard case let .number(value) = payload else {
            throw PhysicsSceneComponentCodecError.invalidPayload("Expected integer number.")
        }
        return Int(value)
    }
}

enum PhysicsSceneComponentCodecError: Error, LocalizedError, Equatable {
    case missingKey(String)
    case unsupportedBodyType(String)
    case unsupportedShape(String)
    case invalidPayload(String)

    var errorDescription: String? {
        switch self {
        case .missingKey(let key):
            return "Missing physics component key '\(key)'."
        case .unsupportedBodyType(let type):
            return "Unsupported rigid body type '\(type)'."
        case .unsupportedShape(let shape):
            return "Unsupported collision shape '\(shape)'."
        case .invalidPayload(let message):
            return message
        }
    }
}

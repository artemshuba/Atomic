import Foundation

// atomic-feature: assets.swift_authoring

/// A reusable Swift definition that evaluates to an ordinary Atomic recipe subtree.
/// Evaluation happens during generation, never on the renderer's frame path. Keep bodies pure;
/// pass all variation explicitly rather than reading time, global state or system randomness.
public protocol Asset {
    associatedtype Body: Asset
    @AssetBuilder var body: Body { get }
    /// Lowers the definition to immutable authoring values. Custom components normally use `body`.
    func assetNodes() -> [AssetNode]
}

public extension Asset {
    func assetNodes() -> [AssetNode] { body.assetNodes() }

    /// Adds a parent-relative translation in metres. Modifier order is hierarchy order.
    func offset(x: Float = 0, y: Float = 0, z: Float = 0) -> AssetGroup {
        AssetGroup(nodes: [AssetNode(position: [x, y, z], children: assetNodes())])
    }

    /// Adds XYZ Euler rotation in radians, using Atomic's Z·Y·X convention.
    func rotated(x: Float = 0, y: Float = 0, z: Float = 0) -> AssetGroup {
        AssetGroup(nodes: [AssetNode(rotation: [x, y, z], children: assetNodes())])
    }

    /// Gives the component a named parent in the generated hierarchy.
    func named(_ name: String) -> AssetGroup {
        AssetGroup(nodes: [AssetNode(name: name, children: assetNodes())])
    }

    /// Applies a material to each geometric leaf, preserving composition and transforms.
    func material(_ material: AssetMaterial) -> AssetGroup {
        func applying(_ node: AssetNode) -> AssetNode {
            var node = node
            if node.procedural != nil { node.material = material }
            node.children = node.children?.map(applying)
            return node
        }
        return AssetGroup(nodes: assetNodes().map(applying))
    }
}

/// Collects components, conditionals and bounded host-authored loops into an ordered tree.
@resultBuilder
public enum AssetBuilder {
    public static func buildExpression<A: Asset>(_ asset: A) -> AssetGroup { AssetGroup(nodes: asset.assetNodes()) }
    public static func buildBlock(_ groups: AssetGroup...) -> AssetGroup { AssetGroup(nodes: groups.flatMap(\.nodes)) }
    public static func buildOptional(_ group: AssetGroup?) -> AssetGroup { group ?? AssetGroup(nodes: []) }
    public static func buildEither(first: AssetGroup) -> AssetGroup { first }
    public static func buildEither(second: AssetGroup) -> AssetGroup { second }
    public static func buildArray(_ groups: [AssetGroup]) -> AssetGroup { AssetGroup(nodes: groups.flatMap(\.nodes)) }
    public static func buildLimitedAvailability(_ group: AssetGroup) -> AssetGroup { group }
}

/// A concrete ordered collection. It carries no live scene objects or GPU resources.
public struct AssetGroup: Asset, Sendable {
    public var nodes: [AssetNode]
    public init(nodes: [AssetNode]) { self.nodes = nodes }
    public init(@AssetBuilder _ content: () -> AssetGroup) { self = content() }
    public var body: AssetGroup { self }
    public func assetNodes() -> [AssetNode] { nodes }
}

/// A concrete subset of the native `.arecipe` node grammar. Distances are metres, angles radians.
public struct AssetNode: Codable, Sendable, Equatable {
    public var name: String?
    public var position: [Float]?
    public var rotation: [Float]?
    public var procedural: AssetPartSource?
    public var material: AssetMaterial?
    public var children: [AssetNode]?

    public init(name: String? = nil, position: [Float]? = nil, rotation: [Float]? = nil,
                procedural: AssetPartSource? = nil, material: AssetMaterial? = nil, children: [AssetNode]? = nil) {
        self.name = name; self.position = position; self.rotation = rotation
        self.procedural = procedural; self.material = material; self.children = children
    }
}

/// Native generator payload, deliberately geometric rather than game-specific.
public struct AssetPartSource: Codable, Sendable, Equatable {
    public var type: String
    public var parameters: [String: Float]
    private enum CodingKeys: String, CodingKey { case type; case parameters = "data" }
    public init(type: String, parameters: [String: Float]) { self.type = type; self.parameters = parameters }
}

/// Basic PBR material in the native recipe format. Color is authored sRGB.
public struct AssetMaterial: Codable, Sendable, Equatable {
    public var type: String = "basic"
    public var color: [Float]
    public var roughness: Float
    public var metallic: Float
    public init(red: Float, green: Float, blue: Float, roughness: Float = 0.8, metallic: Float = 0) {
        color = [red, green, blue]; self.roughness = roughness; self.metallic = metallic
    }
}

/// A cylinder centred at the origin with its length along local Y. Rotate to orient a log.
public struct Cylinder: Asset {
    public var radius: Float
    public var length: Float
    public var segments: Int
    public var capped: Bool
    public init(radius: Float, length: Float, segments: Int = 16, capped: Bool = true) {
        self.radius = radius; self.length = length; self.segments = segments; self.capped = capped
    }
    public var body: AssetGroup {
        AssetGroup(nodes: [AssetNode(procedural: AssetPartSource(type: "cylinder", parameters: [
            "radius": radius, "height": length, "segments": Float(segments), "capped": capped ? 1 : 0
        ]))])
    }
}

/// A box centred at the origin, using full dimensions in metres.
public struct Box: Asset {
    public var width: Float
    public var height: Float
    public var depth: Float
    public init(width: Float, height: Float, depth: Float) {
        self.width = width; self.height = height; self.depth = depth
    }
    public var body: AssetGroup {
        AssetGroup(nodes: [AssetNode(procedural: AssetPartSource(type: "box", parameters: [
            "width": width, "height": height, "depth": depth
        ]))])
    }
}

/// Stateless deterministic variation, addressed by authored part ID and channel.
/// Stable integer mixing ensures that inserting a different component cannot reshuffle this value.
public enum AssetVariation {
    public static func value(seed: Int, id: String, channel: String = "", in range: ClosedRange<Float>) -> Float {
        var h: UInt64 = 0xcbf29ce484222325
        for byte in (id + "\u{0}" + channel).utf8 { h = (h ^ UInt64(byte)) &* 0x100000001b3 }
        h ^= UInt64(bitPattern: Int64(seed)) &* 0x9e3779b97f4a7c15
        h = (h ^ (h >> 30)) &* 0xbf58476d1ce4e5b9
        h = (h ^ (h >> 27)) &* 0x94d049bb133111eb
        h ^= h >> 31
        let fraction = Float(h >> 40) / Float(1 << 24)
        return range.lowerBound + (range.upperBound - range.lowerBound) * fraction
    }
}

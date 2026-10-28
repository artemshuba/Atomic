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
    public var particles: AssetParticleSettings?
    public var light: AssetPointLight?
    public var lightAnimation: AssetLightAnimation?
    public var children: [AssetNode]?
    // Kept in memory until recipe validation; never emitted as native geometry.
    var authoringError: String?
    private enum CodingKeys: String, CodingKey {
        case name, position, rotation, procedural, material, children, particles, light, lightAnimation
    }

    /// Encoding also rejects deferred authoring failures when a caller uses JSONEncoder directly.
    public func encode(to encoder: any Encoder) throws {
        if let authoringError { throw AssetPreviewError.invalid(authoringError) }
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encodeIfPresent(name, forKey: .name)
        try container.encodeIfPresent(position, forKey: .position)
        try container.encodeIfPresent(rotation, forKey: .rotation)
        try container.encodeIfPresent(procedural, forKey: .procedural)
        try container.encodeIfPresent(material, forKey: .material)
        try particles?.validate()
        try container.encodeIfPresent(particles, forKey: .particles)
        try container.encodeIfPresent(light, forKey: .light)
        try container.encodeIfPresent(lightAnimation, forKey: .lightAnimation)
        try container.encodeIfPresent(children, forKey: .children)
    }

    public init(name: String? = nil, position: [Float]? = nil, rotation: [Float]? = nil,
                procedural: AssetPartSource? = nil, material: AssetMaterial? = nil, children: [AssetNode]? = nil,
                particles: AssetParticleSettings? = nil, light: AssetPointLight? = nil, lightAnimation: AssetLightAnimation? = nil) {
        self.name = name; self.position = position; self.rotation = rotation
        self.procedural = procedural; self.material = material; self.children = children
        self.particles = particles; self.light = light; self.lightAnimation = lightAnimation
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

/// A cylinder centred at the origin. Length follows the selected axis (Y by default).
/// Native recipe loading clamps dimensions to 0.001...1000 metres and subdivisions to 3...256.
public struct Cylinder: Asset {
    public var radius: Float
    public var length: Float
    public var segments: Int
    public var capped: Bool
    public var axis: AssetAxis
    public init(radius: Float, length: Float, segments: Int = 16, capped: Bool = true, along axis: AssetAxis = .y) {
        self.radius = radius; self.length = length; self.segments = segments; self.capped = capped; self.axis = axis
    }
    public var body: AssetGroup {
        orient(AssetGroup(nodes: [source(capped: capped)]))
    }

    /// Assigns the shell and both end faces independently. Open cylinders omit the ends.
    /// A later `.material` still overrides all surfaces, just as it does for any other component.
    public func materials(side: AssetMaterial, ends: AssetMaterial) -> AssetGroup {
        guard radius.isFinite, radius > 0, length.isFinite, length > 0 else {
            return .failure("Cylinder materials require positive finite dimensions")
        }
        let halfLength = min(1000, max(0.001, length)) / 2
        var shell = source(capped: false)
        shell.material = side
        shell.name = "Side"
        let group = AssetGroup {
            AssetGroup(nodes: [shell])
            if capped {
                Disk(radius: radius, segments: segments)
                    .material(ends).offset(y: halfLength).named("End +Y")
                Disk(radius: radius, segments: segments)
                    .material(ends).rotated(x: .pi).offset(y: -halfLength).named("End -Y")
            }
        }
        return orient(group)
    }

    private func source(capped: Bool) -> AssetNode {
        AssetNode(procedural: AssetPartSource(type: "cylinder", parameters: [
            "radius": radius, "height": length, "segments": Float(segments), "capped": capped ? 1 : 0
        ]))
    }

    private func orient(_ group: AssetGroup) -> AssetGroup {
        switch axis {
        case .x: return group.rotated(z: -.pi / 2)
        case .y: return group
        case .z: return group.rotated(x: .pi / 2)
        }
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
public struct AssetVariation: Sendable {
    public let seed: Int
    public let id: String

    /// Creates a context for one stable, authored component identity.
    public init(seed: Int, id: String) { self.seed = seed; self.id = id }

    /// Samples a named channel without consuming or changing any random state.
    public func value(_ channel: String, in range: ClosedRange<Float>) -> Float {
        Self.value(seed: seed, id: id, channel: channel, in: range)
    }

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

/// A flat disk in the XZ plane, centred at the origin and facing +Y. One-sided, with no thickness.
/// Shares the cylinder's radial tessellation so it can close an open shell without seams.
/// Native recipe loading clamps radius to 0.001...1000 metres and subdivisions to 3...256.
public struct Disk: Asset {
    public var radius: Float
    public var segments: Int
    public init(radius: Float, segments: Int = 16) { self.radius = radius; self.segments = segments }
    public var body: AssetGroup {
        AssetGroup(nodes: [AssetNode(procedural: .init(type: "disk", parameters: [
            "radius": radius, "segments": Float(segments)
        ]))])
    }
}

public extension AssetMaterial {
    /// Multiplies authored sRGB components, preserving roughness and metallic. Values clamp to 0...1.
    func tone(_ factor: Float) -> Self {
        var result = self
        result.color = color.map { min(1, max(0, $0 * factor)) }
        return result
    }
}

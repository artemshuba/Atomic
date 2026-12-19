// atomic-feature: renderer.direct_passes

/// The host's own passes in the frames of a direct view or still, between the stock picture and the output.
///
/// Declare the textures the passes hand on and add the passes, in any order: the engine orders them by what
/// they read and write. ``check()`` says ahead whether the graph can run; making a view or a still from one
/// that cannot throws the same ``DirectPassError`` before anything is encoded.
///
/// ```swift
/// var graph = DirectPassGraph()
/// let blurred = graph.makeTexture("blurred", scale: 0.5)
/// graph.addPass(DirectFramePass("blur", reads: [.sceneColor], writes: [blurred.version(1)], encode: blur))
/// graph.addPass(DirectFramePass("mix", reads: [.sceneColor, blurred.version(1)], writes: [.output], encode: mix))
/// ```
///
/// Each view and each still has textures of its own for the graph, so views may share it.
public struct DirectPassGraph: Sendable {
    /// A texture as it was declared.
    struct TextureDeclaration: Sendable {
        let texture: DirectPassTexture
        let format: DirectPassFormat
        let scale: Float
    }

    /// The most textures one pass may draw into, a limit of Metal's.
    public static let maximumTargetCount = 8

    /// The host's passes, in the order they were added.
    public private(set) var passes: [DirectFramePass] = []

    private(set) var textures: [UInt64: TextureDeclaration] = [:]

    /// Creates a graph without passes: the stock picture is the output.
    public init() {}

    /// Declares a texture of this graph, its width and height `scale` times the output's.
    public mutating func makeTexture(_ name: String, format: DirectPassFormat = .output,
                                     scale: Float = 1) -> DirectPassTexture {
        let texture = DirectPassTexture(name: name)
        textures[texture.id] = TextureDeclaration(texture: texture, format: format, scale: scale)
        return texture
    }

    /// Adds a pass.
    public mutating func addPass(_ pass: DirectFramePass) {
        passes.append(pass)
    }

    /// Checks that the graph can run and tells how.
    ///
    /// - Throws: The first fault found. Passes that would be left out are checked as well.
    @discardableResult
    public func check() throws(DirectPassError) -> DirectPassOrder {
        // Any size does, if it keeps the scales apart, and any values that keep the formats apart.
        let formats = DirectPassFormat.allCases
        let plan = try DirectPassPlan(graph: self, width: Self.nominalSize, height: Self.nominalSize, usageToken: 0) {
            UInt(formats.firstIndex(of: $0) ?? formats.count)
        }

        return DirectPassOrder(
            passes: plan.steps.map { step in
                switch step {
                case .stock: DirectPassOrder.stockPassName
                case .host(let index): passes[index].name
                }
            },
            unusedPasses: plan.unusedPasses.map { passes[$0].name },
            textureCount: plan.slotDescriptors.count)
    }

    private static let nominalSize = 4096

    /// The format `resource` was declared in, the output's for those that are not declared.
    func format(of resource: DirectPassResource) -> DirectPassFormat {
        switch resource.content {
        case .sceneColor, .output: .output
        case .texture(let texture, _): textures[texture.id]?.format ?? .output
        }
    }

    /// The scale `resource` is drawn at; nil for a texture of another graph.
    func scale(of resource: DirectPassResource) -> Float? {
        switch resource.content {
        case .sceneColor, .output: 1
        case .texture(let texture, _): textures[texture.id]?.scale
        }
    }
}

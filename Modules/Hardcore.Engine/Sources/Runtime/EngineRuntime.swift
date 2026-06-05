import Foundation
import Metal

@MainActor
public struct EngineRuntimeContext {
    public let renderer: any Renderer
    public let resources: AssetRegistry

    public var device: MTLDevice {
        renderer.device
    }

    public var textureLoader: TextureLoader {
        TextureLoader(device: device)
    }
}

public typealias EngineSceneBuilder = @MainActor (EngineRuntimeContext) throws -> Scene

@MainActor
public final class EngineRuntime {
    public let engine: Engine
    public let renderer: any Renderer
    public let resources: AssetRegistry

    public init(
        renderer: (any Renderer)? = nil,
        resources: AssetRegistry = AssetRegistry(),
        sceneBuilder: EngineSceneBuilder? = nil
    ) throws {
        let renderer = try renderer ?? MetalRenderer()
        self.renderer = renderer
        self.resources = resources
        self.engine = Engine(renderer: renderer)

        if let sceneBuilder {
            try rebuildScene(using: sceneBuilder)
        }
    }

    public convenience init(sceneBuilder: EngineSceneBuilder? = nil) throws {
        try self.init(renderer: nil, resources: AssetRegistry(), sceneBuilder: sceneBuilder)
    }

    public var context: EngineRuntimeContext {
        EngineRuntimeContext(renderer: renderer, resources: resources)
    }

    public func setScene(_ scene: Scene) {
        engine.setScene(scene)
    }

    public func loadLevel(_ level: Level) {
        engine.loadLevel(level)
    }

    public func rebuildScene(using builder: EngineSceneBuilder) throws {
        let scene = try builder(context)
        setScene(scene)
    }
}

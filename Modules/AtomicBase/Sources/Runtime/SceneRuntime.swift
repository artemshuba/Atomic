import Foundation
import Metal

@MainActor
public struct SceneRuntimeContext {
    public let renderer: any Renderer
    public let resources: AssetRegistry

    public var device: MTLDevice {
        renderer.device
    }

    public var textureLoader: TextureLoader {
        TextureLoader(device: device)
    }
}

public typealias SceneRuntimeBuilder = @MainActor (SceneRuntimeContext) throws -> Scene

@MainActor
public final class SceneRuntime {
    public let renderLoop: RenderLoop
    public let renderer: any Renderer
    public let resources: AssetRegistry

    public init(
        renderer: (any Renderer)? = nil,
        resources: AssetRegistry = AssetRegistry(),
        sceneBuilder: SceneRuntimeBuilder? = nil
    ) throws {
        let renderer = try renderer ?? MetalRenderer()
        self.renderer = renderer
        self.resources = resources
        self.renderLoop = RenderLoop(renderer: renderer)

        if let sceneBuilder {
            try rebuildScene(using: sceneBuilder)
        }
    }

    public convenience init(sceneBuilder: SceneRuntimeBuilder? = nil) throws {
        try self.init(renderer: nil, resources: AssetRegistry(), sceneBuilder: sceneBuilder)
    }

    public var context: SceneRuntimeContext {
        SceneRuntimeContext(renderer: renderer, resources: resources)
    }

    public func setScene(_ scene: Scene) {
        renderLoop.setScene(scene)
    }

    public func requestRender() {
        renderLoop.requestRender()
    }

    public func requestContinuousRendering(for duration: TimeInterval = RenderLoop.defaultContinuousRenderDuration) {
        renderLoop.requestContinuousRendering(for: duration)
    }

    public func rebuildScene(using builder: SceneRuntimeBuilder) throws {
        let scene = try builder(context)
        setScene(scene)
    }
}

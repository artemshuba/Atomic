// Snapshot-derived cache keys shared by the GPU path-tracer pass (MetalPathTracerPass) and the
// Metal RT acceleration builder to decide when geometry/lighting/camera state has changed and the
// progressive accumulation must restart. (Extracted from the removed CPU PathTracerWorker.)
import Foundation

struct PathTracerAccelerationKey: Equatable, Sendable {
    struct Item: Equatable, Sendable {
        var meshID: UUID
        var meshContentVersion: UInt64
        var worldMatrix: [Float]
        var material: RenderMaterialSnapshot
    }

    var items: [Item]

    init(snapshot: SceneRenderSnapshot) {
        self.items = snapshot.items.map { item in
            Item(
                meshID: item.meshID,
                meshContentVersion: item.meshContentVersion,
                worldMatrix: item.worldMatrix.m,
                material: item.material
            )
        }
    }
}

struct PathTracerGeometryKey: Equatable, Sendable {
    struct Item: Equatable, Sendable {
        var meshID: UUID
        var meshContentVersion: UInt64
        var worldMatrix: [Float]
    }

    var items: [Item]

    init(snapshot: SceneRenderSnapshot) {
        self.items = snapshot.items.map { item in
            Item(
                meshID: item.meshID,
                meshContentVersion: item.meshContentVersion,
                worldMatrix: item.worldMatrix.m
            )
        }
    }
}

struct PathTracerFrameKey: Equatable, Sendable {
    struct Camera: Equatable, Sendable {
        var position: Vector3
        var forward: Vector3
        var right: Vector3
        var up: Vector3
        var fieldOfViewYRadians: Float
        var aspectRatio: Float
        var nearClip: Float
        var farClip: Float
        var principalPointOffset: SIMD2<Float>
        // Lens params: a depth-of-field change must invalidate the accumulated buffer so the new bokeh
        // re-converges instead of blending onto stale samples.
        var aperture: Float
        var focusDistance: Float
    }

    var accelerationKey: PathTracerAccelerationKey
    var camera: Camera
    var lights: [RenderLight]
    var environment: SceneEnvironment
    var ambientLight: Vector3
    var exposure: Float
    var toneMappingMode: RendererToneMappingMode

    init(snapshot: SceneRenderSnapshot, exposure: Float = 0, toneMappingMode: RendererToneMappingMode = .none) {
        self.accelerationKey = PathTracerAccelerationKey(snapshot: snapshot)
        self.camera = Camera(
            position: snapshot.camera.position,
            forward: snapshot.camera.forward,
            right: snapshot.camera.right,
            up: snapshot.camera.up,
            fieldOfViewYRadians: snapshot.camera.fieldOfViewYRadians,
            aspectRatio: snapshot.camera.aspectRatio,
            nearClip: snapshot.camera.nearClip,
            farClip: snapshot.camera.farClip,
            principalPointOffset: snapshot.camera.principalPointOffset,
            aperture: snapshot.camera.aperture,
            focusDistance: snapshot.camera.focusDistance
        )
        self.lights = snapshot.lights
        self.environment = snapshot.environment
        self.ambientLight = snapshot.ambientLight
        self.exposure = exposure
        self.toneMappingMode = toneMappingMode
    }
}

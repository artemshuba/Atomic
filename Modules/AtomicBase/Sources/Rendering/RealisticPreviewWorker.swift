import Foundation

struct RealisticPreviewAccelerationKey: Equatable, Sendable {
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

struct RealisticPreviewGeometryKey: Equatable, Sendable {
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

struct RealisticPreviewFrameKey: Equatable, Sendable {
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
    }

    var accelerationKey: RealisticPreviewAccelerationKey
    var camera: Camera
    var lights: [RenderLight]
    var environment: SceneEnvironment
    var ambientLight: Vector3
    var exposure: Float
    var toneMappingMode: RendererToneMappingMode

    init(snapshot: SceneRenderSnapshot, exposure: Float = 0, toneMappingMode: RendererToneMappingMode = .none) {
        self.accelerationKey = RealisticPreviewAccelerationKey(snapshot: snapshot)
        self.camera = Camera(
            position: snapshot.camera.position,
            forward: snapshot.camera.forward,
            right: snapshot.camera.right,
            up: snapshot.camera.up,
            fieldOfViewYRadians: snapshot.camera.fieldOfViewYRadians,
            aspectRatio: snapshot.camera.aspectRatio,
            nearClip: snapshot.camera.nearClip,
            farClip: snapshot.camera.farClip,
            principalPointOffset: snapshot.camera.principalPointOffset
        )
        self.lights = snapshot.lights
        self.environment = snapshot.environment
        self.ambientLight = snapshot.ambientLight
        self.exposure = exposure
        self.toneMappingMode = toneMappingMode
    }
}

struct RealisticPreviewRequestKey: Equatable, Sendable {
    var frameKey: RealisticPreviewFrameKey
    var width: Int
    var height: Int

    init(
        snapshot: SceneRenderSnapshot,
        renderer: FirstHitPreviewRenderer,
        requestedWidth: Int,
        requestedHeight: Int,
        exposure: Float = 0,
        toneMappingMode: RendererToneMappingMode = .none
    ) {
        let size = renderer.renderSize(requestedWidth: requestedWidth, requestedHeight: requestedHeight)
        self.frameKey = RealisticPreviewFrameKey(
            snapshot: snapshot,
            exposure: exposure,
            toneMappingMode: toneMappingMode
        )
        self.width = size.width
        self.height = size.height
    }
}

/// Computes CPU realistic-preview samples away from the renderer/main actor.
///
/// The worker renders at most one progressive sample per request. That keeps viewport input
/// responsive while still allowing the preview to converge as the host render loop keeps asking
/// for the current snapshot.
final class RealisticPreviewWorker: @unchecked Sendable {
    struct CompletedFrame: Sendable {
        var key: RealisticPreviewRequestKey
        var image: RenderedImage
        var attributes: [FirstHitPreviewPixelAttributes]
        var sampleCount: Int
    }

    private struct Request: Sendable {
        var snapshot: SceneRenderSnapshot
        var key: RealisticPreviewRequestKey
        var generation: UInt64
    }

    private var renderer: FirstHitPreviewRenderer
    private let queue: DispatchQueue
    private let lock = NSLock()

    private var latestRequest: Request?
    private var completedFrame: CompletedFrame?
    private var isRendering = false
    private var generation: UInt64 = 0

    // Access only from `queue`.
    private var queuedRequestKey: RealisticPreviewRequestKey?
    private var queuedAccelerationKey: RealisticPreviewAccelerationKey?
    private var queuedAccelerationStructure: RenderAccelerationStructure?
    private var queuedAccumulator = FirstHitPreviewAccumulator()

    init(
        renderer: FirstHitPreviewRenderer = FirstHitPreviewRenderer(),
        label: String = "AtomicBase.RealisticPreviewWorker"
    ) {
        self.renderer = renderer
        self.queue = DispatchQueue(label: label, qos: .userInitiated)
    }

    @discardableResult
    func request(
        snapshot: SceneRenderSnapshot,
        requestedWidth: Int,
        requestedHeight: Int,
        exposure: Float = 0,
        toneMappingMode: RendererToneMappingMode = .none
    ) -> RealisticPreviewRequestKey {
        lock.lock()
        let key = RealisticPreviewRequestKey(
            snapshot: snapshot,
            renderer: renderer,
            requestedWidth: requestedWidth,
            requestedHeight: requestedHeight,
            exposure: exposure,
            toneMappingMode: toneMappingMode
        )
        var shouldStartRendering = false

        latestRequest = Request(snapshot: snapshot, key: key, generation: generation)
        if !isRendering {
            isRendering = true
            shouldStartRendering = true
        }
        lock.unlock()

        if shouldStartRendering {
            queue.async { [self] in
                renderOneSample()
            }
        }

        return key
    }

    func completedFrame(for key: RealisticPreviewRequestKey) -> CompletedFrame? {
        lock.lock()
        defer { lock.unlock() }
        guard completedFrame?.key == key else { return nil }
        return completedFrame
    }

    func latestCompletedFrame() -> CompletedFrame? {
        lock.lock()
        defer { lock.unlock() }
        return completedFrame
    }

    func setMaximumDimension(_ dimension: Int) {
        lock.lock()
        renderer.maximumDimension = max(32, dimension)
        generation &+= 1
        latestRequest = nil
        completedFrame = nil
        lock.unlock()

        queue.async { [self] in
            queuedRequestKey = nil
            queuedAccelerationKey = nil
            queuedAccelerationStructure = nil
            queuedAccumulator.reset()
        }
    }

    func reset() {
        lock.lock()
        generation &+= 1
        latestRequest = nil
        completedFrame = nil
        lock.unlock()

        queue.async { [self] in
            queuedRequestKey = nil
            queuedAccelerationKey = nil
            queuedAccelerationStructure = nil
            queuedAccumulator.reset()
        }
    }

    private func renderOneSample() {
        lock.lock()
        guard let request = latestRequest else {
            isRendering = false
            lock.unlock()
            return
        }
        lock.unlock()

        guard let frame = renderFrame(for: request) else {
            scheduleLatestRequestAfterCancellation()
            return
        }

        var shouldRenderLatestRequest = false

        lock.lock()
        if latestRequest?.generation == request.generation, latestRequest?.key == request.key {
            completedFrame = CompletedFrame(
                key: request.key,
                image: frame.image,
                attributes: frame.attributes,
                sampleCount: frame.sampleCount
            )
            isRendering = false
        } else {
            shouldRenderLatestRequest = true
        }
        lock.unlock()

        if shouldRenderLatestRequest {
            queue.async { [self] in
                renderOneSample()
            }
        }
    }

    private func scheduleLatestRequestAfterCancellation() {
        var shouldRenderLatestRequest = false
        lock.lock()
        if latestRequest == nil {
            isRendering = false
        } else {
            shouldRenderLatestRequest = true
        }
        lock.unlock()

        if shouldRenderLatestRequest {
            queue.async { [self] in
                renderOneSample()
            }
        }
    }

    private func renderFrame(for request: Request) -> FirstHitPreviewFrame? {
        if queuedRequestKey != request.key {
            queuedRequestKey = request.key
            queuedAccumulator.reset()
        }

        let accelerationKey = request.key.frameKey.accelerationKey
        if queuedAccelerationKey != accelerationKey || queuedAccelerationStructure == nil {
            queuedAccelerationStructure = RenderAccelerationStructure(snapshot: request.snapshot)
            queuedAccelerationKey = accelerationKey
        }

        let accelerationStructure = queuedAccelerationStructure ?? RenderAccelerationStructure(snapshot: request.snapshot)
        let renderer = currentRenderer()
        return renderer.renderProgressiveFrame(
            snapshot: request.snapshot,
            accelerationStructure: accelerationStructure,
            requestedWidth: request.key.width,
            requestedHeight: request.key.height,
            accumulator: &queuedAccumulator,
            exposure: request.key.frameKey.exposure,
            toneMappingMode: request.key.frameKey.toneMappingMode,
            shouldCancel: { [self] in isRequestStale(request) }
        )
    }

    private func currentRenderer() -> FirstHitPreviewRenderer {
        lock.lock()
        defer { lock.unlock() }
        return renderer
    }

    private func isRequestStale(_ request: Request) -> Bool {
        lock.lock()
        defer { lock.unlock() }
        return latestRequest?.generation != request.generation || latestRequest?.key != request.key
    }
}

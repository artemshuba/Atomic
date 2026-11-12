import Foundation

/// The GPU resources a renderer should make resident before content that uses them enters the scene.
///
/// A request is a value: it names textures and captures mesh values, so it can be built on the main
/// actor from a detached subtree and handed to ``Renderer/prepareResources(for:priority:)`` without
/// keeping live scene objects. Mesh generations are identified by ``Mesh/id`` plus
/// ``Mesh/contentVersion``, exactly like the renderer's buffer cache; editing a mesh after the request
/// was built prepares the captured generation, not the edited one.
///
/// Dynamic and external textures are skipped: dynamic textures are uploaded by the frame that pins
/// their revision, and an external texture is already a GPU texture. An animated texture contributes
/// every resident frame.
public struct ResourcePreparationRequest: Sendable {
    /// Textures to load, decode and upload. Order is preparation order; duplicates are ignored.
    public var textures: [TextureReference]
    /// Mesh generations to upload. Duplicates (same ID and content version) are ignored.
    public var meshes: [Mesh]

    /// Creates a request from explicit resources.
    public init(textures: [TextureReference] = [], meshes: [Mesh] = []) {
        self.textures = textures
        self.meshes = meshes
    }

    /// Creates a request for everything the raster frame path would bind for `root` and its
    /// descendants: each ``MeshComponent``'s mesh and level-of-detail meshes, and every texture of its
    /// material (the same collection the frame uses to keep textures resident). Hidden nodes are
    /// included, so toggling visibility after attach does not load on the frame path.
    ///
    /// - Performance: Walks the subtree once and copies mesh values (copy-on-write, no vertex copy).
    @MainActor
    public init(subtree root: Node) {
        self.init()
        add(subtree: root)
    }

    /// Adds the resources of `root` and its descendants (see ``init(subtree:)``).
    @MainActor
    public mutating func add(subtree root: Node) {
        var references = Set<TextureReference>()
        var stack: [Node] = [root]
        while let node = stack.popLast() {
            if let component = node.getComponent(MeshComponent.self) {
                meshes.append(component.mesh)
                meshes.append(contentsOf: component.levelsOfDetail.map(\.mesh))
                SceneRenderCollector.collectTextureReferences(from: component.material, into: &references)
            }
            stack.append(contentsOf: node.children.reversed())
        }
        SceneRenderCollector.expandAnimatedFrames(in: &references)
        // Deterministic order for a deterministic preparation sequence.
        textures.append(contentsOf: references.sorted { $0.preparationSortKey < $1.preparationSortKey })
    }

    /// Whether the request names no resources.
    public var isEmpty: Bool { textures.isEmpty && meshes.isEmpty }
}

private extension TextureReference {
    var preparationSortKey: String {
        switch source {
        case .file(let url): return "f:" + url.path + ":\(colorEncoding)"
        default: return "x:\(hashValue)"
        }
    }
}

/// Scheduling priority of a ``ResourcePreparationTicket``: higher-priority requests start their
/// decode work first. Priority never preempts work that already started.
public enum ResourcePreparationPriority: Int, Sendable, Comparable, CaseIterable {
    case low
    case normal
    case high

    public static func < (lhs: Self, rhs: Self) -> Bool { lhs.rawValue < rhs.rawValue }
}

/// What a frame does when it reaches a static texture or mesh the renderer has not prepared.
public enum UnpreparedResourcePolicy: Sendable, Equatable {
    /// Load, decode and upload it synchronously inside frame encoding (the default, and the
    /// renderer's behavior before off-frame preparation existed). The cost appears in
    /// ``RendererStats/synchronousTextureLoadCount`` and ``RendererStats/framePathUploadByteCount``.
    case loadSynchronously
    /// Start off-frame preparation for it and draw without it until it is ready: an unprepared texture
    /// binds the material's placeholder, and an unprepared mesh is skipped by every raster pass. Each
    /// frame counts them in ``RendererStats/deferredTextureCount`` and ``RendererStats/deferredMeshCount``.
    /// The path tracer is not affected: it reads mesh values, not cached buffers.
    case deferWithPlaceholder
}

/// Why a ``ResourcePreparationTicket`` did not prepare everything it was asked for.
public enum ResourcePreparationError: Error, Equatable, Sendable {
    /// Some resources could not be loaded or uploaded. The others were published. A failed texture is
    /// remembered like a failed synchronous load (its material slot uses the placeholder).
    case failed(textures: [TextureReference], meshCount: Int)
    /// ``Renderer/clearResourceCache()`` ran while the ticket was in flight; nothing it prepared after
    /// that point was published.
    case superseded
}

/// A handle to one off-frame preparation started by ``Renderer/prepareResources(for:priority:)``.
///
/// ``value`` returns once every requested resource is decoded, uploaded, **complete on the GPU** and
/// published to the renderer's cache, so the frame that first draws content attached afterwards does
/// no load or upload work. Published resources stay resident until a frame references all of them
/// (the scene then owns them, and they are released when it stops referencing them) or the ticket is
/// cancelled.
///
/// ``cancel()`` is safe at any time and from any thread. Work that has not started is skipped; work in
/// flight finishes but never publishes, even if its GPU upload completes later (publication is
/// ABA-safe: a cancelled request, or one superseded by a newer request for the same resource or by
/// ``Renderer/clearResourceCache()``, never writes the cache). Cancelling a prepared ticket releases
/// the resources no frame has referenced yet, at the next frame.
///
/// - Important: A prepared ticket whose content is never attached keeps its resources resident until
///   it is cancelled. Cancel tickets for content you abandon.
public final class ResourcePreparationTicket: @unchecked Sendable {
    /// Lifecycle of a ticket. Terminal states never change.
    public enum State: Sendable, Equatable {
        /// Decode, upload or GPU completion is still pending.
        case preparing
        /// Everything was published (resources superseded by a newer request for the same resource
        /// are that request's to publish).
        case prepared
        /// Finished with an error (see ``ResourcePreparationError``); successful resources were published.
        case failed
        /// ``cancel()`` ran before the ticket finished.
        case cancelled
    }

    /// Process-unique identity, increasing in creation order.
    public let id: UInt64
    /// The priority the ticket was scheduled with.
    public let priority: ResourcePreparationPriority

    private let lock = NSLock()
    private var currentState: State = .preparing
    private var error: (any Error)?
    private var waiters: [CheckedContinuation<Void, any Error>] = []
    private var cancellationHandler: (@Sendable () -> Void)?
    private var workSettled = false
    private var settleWaiters: [CheckedContinuation<Void, Never>] = []

    private static let idLock = NSLock()
    nonisolated(unsafe) private static var lastID: UInt64 = 0

    /// Creates a preparing ticket. The backend installs its cancellation work with
    /// ``setCancellationHandler(_:)`` and ends the ticket with ``finish(_:)``.
    init(priority: ResourcePreparationPriority) {
        Self.idLock.lock()
        Self.lastID &+= 1
        id = Self.lastID
        Self.idLock.unlock()
        self.priority = priority
    }

    /// A ticket that is already prepared: for renderers that load on first use, and empty requests.
    static func alreadyPrepared(priority: ResourcePreparationPriority) -> ResourcePreparationTicket {
        let ticket = ResourcePreparationTicket(priority: priority)
        ticket.finish(.success(()))
        ticket.markWorkSettled()
        return ticket
    }

    /// The ticket's current state. Polling it is cheap; hosts that drive streaming per tick read it
    /// instead of awaiting ``value``.
    public var state: State {
        lock.lock()
        defer { lock.unlock() }
        return currentState
    }

    /// Whether the ticket reached a terminal state.
    public var isFinished: Bool { state != .preparing }

    /// Waits until the resources are published to the renderer cache.
    ///
    /// - Throws: `CancellationError` when the ticket was cancelled, ``ResourcePreparationError``
    ///   otherwise. Cancelling the awaiting task does not cancel the ticket; call ``cancel()``.
    public var value: Void {
        get async throws {
            try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<Void, any Error>) in
                lock.lock()
                switch currentState {
                case .preparing:
                    waiters.append(continuation)
                    lock.unlock()
                case .prepared:
                    lock.unlock()
                    continuation.resume()
                case .failed, .cancelled:
                    let error = self.error ?? CancellationError()
                    lock.unlock()
                    continuation.resume(throwing: error)
                }
            }
        }
    }

    /// Cancels the preparation (see the type documentation). Idempotent.
    public func cancel() {
        lock.lock()
        let handler = cancellationHandler
        cancellationHandler = nil
        let resumed: [CheckedContinuation<Void, any Error>]
        if currentState == .preparing {
            currentState = .cancelled
            error = CancellationError()
            resumed = waiters
            waiters = []
        } else {
            resumed = []
        }
        lock.unlock()
        for waiter in resumed { waiter.resume(throwing: CancellationError()) }
        handler?()
    }

    /// Installs the backend's cancellation work. It runs once, on the first ``cancel()``, also after
    /// the ticket finished (a prepared ticket's cancel releases its unreferenced resources). Runs at
    /// once if the ticket was already cancelled.
    func setCancellationHandler(_ handler: @escaping @Sendable () -> Void) {
        lock.lock()
        if currentState == .cancelled {
            lock.unlock()
            handler()
            return
        }
        cancellationHandler = handler
        lock.unlock()
    }

    /// Ends a preparing ticket. Has no effect once the ticket is cancelled.
    func finish(_ result: Result<Void, any Error>) {
        lock.lock()
        guard currentState == .preparing else {
            lock.unlock()
            return
        }
        let resumed = waiters
        waiters = []
        switch result {
        case .success:
            currentState = .prepared
        case .failure(let failure):
            currentState = .failed
            error = failure
        }
        lock.unlock()
        for waiter in resumed {
            switch result {
            case .success: waiter.resume()
            case .failure(let failure): waiter.resume(throwing: failure)
            }
        }
    }

    /// Records that no background or GPU work for this ticket is outstanding any more, including the
    /// work of a cancelled ticket (which never publishes).
    func markWorkSettled() {
        lock.lock()
        workSettled = true
        let resumed = settleWaiters
        settleWaiters = []
        lock.unlock()
        for waiter in resumed { waiter.resume() }
    }

    /// Waits until ``markWorkSettled()``: lets tests observe that a cancelled ticket's in-flight upload
    /// completed on the GPU without publishing.
    func waitUntilWorkSettled() async {
        await withCheckedContinuation { (continuation: CheckedContinuation<Void, Never>) in
            lock.lock()
            if workSettled {
                lock.unlock()
                continuation.resume()
            } else {
                settleWaiters.append(continuation)
                lock.unlock()
            }
        }
    }
}

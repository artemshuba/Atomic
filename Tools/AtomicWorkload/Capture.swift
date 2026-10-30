import AtomicBase
import Darwin
import Foundation
import Synchronization

struct PresentationRow: Codable, Sendable {
    let tick: Int
    let frameIndex: UInt64
    let drawableID: UInt64
    let time: Double?
    let status: String
}

/// Fixed admission budget; a broken/repeated callback cannot grow storage without bound.
final class PresentationCapture: Sendable {
    struct State: Sendable {
        var rows: [PresentationRow] = []
        var overflow = 0
        var validTimestampCount = 0
    }
    let limit: Int
    let state: Mutex<State>
    init(limit: Int) {
        self.limit = limit
        var initial = State()
        initial.rows.reserveCapacity(limit)
        state = Mutex(initial)
    }
    func append(_ sample: RenderPresentationSample, tick: Int) {
        state.withLock {
            guard $0.rows.count < limit else { $0.overflow += 1; return }
            $0.rows.append(PresentationRow(tick: tick, frameIndex: sample.frameIndex,
                drawableID: sample.drawableID, time: sample.presentedTimeSeconds, status: sample.status.rawValue))
            if let time = sample.presentedTimeSeconds, time.isFinite, time > 0 {
                $0.validTimestampCount += 1
            }
        }
    }
}

struct LightTilingRow: Codable, Sendable {
    let frameIndex: UInt64
    let gpuGridCount: Int
    let gpuTileCount: Int
    let gpuOverflowCount: Int?
    init(_ sample: RenderLightTilingSample) {
        frameIndex = sample.frameIndex
        gpuGridCount = sample.gpuGridCount
        gpuTileCount = sample.gpuTileCount
        gpuOverflowCount = sample.gpuOverflowCount
    }
}

final class LightTilingCapture: Sendable {
    struct State: Sendable {
        var rows: [LightTilingRow] = []
        var overflow = 0
    }
    private let limit: Int
    let state: Mutex<State>
    init(limit: Int) {
        self.limit = limit
        var initial = State()
        initial.rows.reserveCapacity(limit)
        state = Mutex(initial)
    }
    func append(_ sample: RenderLightTilingSample) {
        state.withLock {
            guard $0.rows.count < limit else { $0.overflow += 1; return }
            $0.rows.append(LightTilingRow(sample))
        }
    }
}

struct FrameRow: Codable {
    let tick: Int
    let startTime: Double
    var submissionSeconds: Double = 0
    var completionTime: Double?
    var outcome: String?
}

struct FrameStatsRow: Codable {
    // A separately indexed stats observation. GPU time is explicitly a lagged measurement, not
    // silently attributed to this request or the presentation callback's frame index.
    var statsFrameIndex: UInt64 = 0
    var cpuMainPreparationSeconds: Double = 0
    var cpuWorkerEncodeSeconds: Double = 0
    var workerDrawableWaitSeconds: Double = 0
    var laggedGPUSeconds: Double?
    var meshUploads = 0
    var textureUploads = 0
    var meshIndexUploads = 0
    var forwardDrawBufferAllocations = 0
    var particleBufferAllocations = 0
    var particleBufferUploadBytes = 0
    var meshCacheCount = 0
    var textureCacheCount = 0
    var drawCalls = 0
    var renderedInstances = 0
    var forwardDraws = 0
    var instancedDraws = 0
    var shadowDraws = 0
    var shadowInstancedDraws = 0
    var particleInstances = 0
    var droppedParticles = 0
    var lightCount = 0
    var droppedLights = 0
    var tileOverflow: Int?
    var cpuTileOverflow = 0
    var usedGPULightTiling = false
    var sceneTriangles = 0
    var triangles = 0
    var width = 0
    var height = 0
    var samples = 0
    // Frame-path resource counters (world-streaming referee).
    var syncTextureLoads = 0
    var syncTextureLoadMilliseconds = 0.0
    var framePathUploadBytes = 0
    var textureRedecodes = 0
    var meshReuploads = 0
    var indexRebuilds = 0
    var textureBytes = 0
    var meshBufferBytes = 0

    init(_ stats: RendererStats) {
        statsFrameIndex = stats.frameIndex
        cpuMainPreparationSeconds = stats.cpuMainPreparationTimeSeconds
        cpuWorkerEncodeSeconds = stats.cpuWorkerEncodeTimeSeconds
        workerDrawableWaitSeconds = stats.cpuWorkerDrawableWaitTimeSeconds
        laggedGPUSeconds = stats.gpuFrameTimeSeconds > 0 ? stats.gpuFrameTimeSeconds : nil
        meshUploads = stats.meshUploadCount
        textureUploads = stats.textureUploadCount
        meshIndexUploads = stats.meshIndexUploadCount
        forwardDrawBufferAllocations = stats.forwardDrawBufferAllocationCount
        particleBufferAllocations = stats.particleBufferAllocationCount
        particleBufferUploadBytes = stats.particleBufferUploadByteCount
        meshCacheCount = stats.meshBufferCacheCount
        textureCacheCount = stats.textureResourceCacheCount
        drawCalls = stats.drawCallCount
        renderedInstances = stats.drawnMeshInstanceCount
        forwardDraws = stats.forwardMeshDrawCallCount
        instancedDraws = stats.instancedDrawCallCount
        shadowDraws = stats.shadowDrawCallCount
        shadowInstancedDraws = stats.shadowInstancedDrawCallCount
        particleInstances = stats.particleInstanceCount
        droppedParticles = stats.particleDroppedInstanceCount
        lightCount = stats.lightCount
        droppedLights = stats.droppedLightCount
        cpuTileOverflow = stats.forwardTileLightOverflowCount
        usedGPULightTiling = stats.usedGPULightTiling
        // CPU overflow is published after this frame encodes. GPU totals arrive separately in
        // completion-fenced LightTilingRows; this CPU field cannot certify their value.
        tileOverflow = stats.usedGPULightTiling ? nil : stats.forwardTileLightOverflowCount
        sceneTriangles = stats.sceneTriangleCount
        triangles = stats.drawnTriangleCount
        width = stats.rasterRenderWidth
        height = stats.rasterRenderHeight
        samples = stats.rasterSampleCount
        syncTextureLoads = stats.synchronousTextureLoadCount
        syncTextureLoadMilliseconds = stats.synchronousTextureLoadMilliseconds
        framePathUploadBytes = stats.framePathUploadByteCount
        textureRedecodes = stats.textureRedecodeCount
        meshReuploads = stats.meshBufferReuploadCount
        indexRebuilds = stats.indexRebuildCount
        textureBytes = stats.textureResourceMemoryByteCount
        meshBufferBytes = stats.meshBufferMemoryByteCount
    }
}

struct MemoryRow: Codable {
    let tick: Int
    let physicalFootprintBytes: UInt64?
    let deviceAllocatedBytes: Int

    static func footprint() -> UInt64? {
        var info = task_vm_info_data_t()
        var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<integer_t>.size)
        let status = withUnsafeMutablePointer(to: &info) { pointer in
            pointer.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
            }
        }
        return status == KERN_SUCCESS ? info.phys_footprint : nil
    }
}

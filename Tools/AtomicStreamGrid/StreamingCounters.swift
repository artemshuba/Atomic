import AtomicBase
import Foundation

/// Frame-path streaming counters summed over the frames of one leg (or a whole run). Built from
/// ``RendererStats`` rows plus the driver's attach/detach bookkeeping.
package struct StreamingCounters: Sendable, Equatable, Codable {
    package var frames = 0
    /// Ticks on which at least one cell attached or detached.
    package var structuralTicks = 0
    package var attachedCells = 0
    package var detachedCells = 0
    /// Attached cells that had been attached and released before.
    package var reattachedCells = 0
    package var synchronousTextureLoads = 0
    package var synchronousTextureLoadMilliseconds = 0.0
    /// Worst single frame's synchronous texture-load time.
    package var maxFrameSynchronousTextureLoadMilliseconds = 0.0
    package var framePathUploadBytes = 0
    package var textureRedecodes = 0
    package var meshReuploads = 0
    package var indexRebuilds = 0
    /// Worst single frame's active CPU time (main preparation + worker encode + main completion).
    package var maxFrameCPUActiveMilliseconds = 0.0
    /// Peak resident texture and mesh-buffer bytes (published with `collectsDetailedStats`).
    package var peakTextureBytes = 0
    package var peakMeshBufferBytes = 0

    package init() {}

    package mutating func record(_ update: NaiveStreamingDriver.Update) {
        if update.isStructuralChange { structuralTicks += 1 }
        attachedCells += update.attached.count
        detachedCells += update.detached.count
        reattachedCells += update.reattached.count
    }

    package mutating func record(_ stats: RendererStats) {
        frames += 1
        synchronousTextureLoads += stats.synchronousTextureLoadCount
        synchronousTextureLoadMilliseconds += stats.synchronousTextureLoadMilliseconds
        maxFrameSynchronousTextureLoadMilliseconds = max(maxFrameSynchronousTextureLoadMilliseconds,
                                                         stats.synchronousTextureLoadMilliseconds)
        framePathUploadBytes += stats.framePathUploadByteCount
        textureRedecodes += stats.textureRedecodeCount
        meshReuploads += stats.meshBufferReuploadCount
        indexRebuilds += stats.indexRebuildCount
        maxFrameCPUActiveMilliseconds = max(maxFrameCPUActiveMilliseconds, stats.cpuActiveFrameTimeSeconds * 1000)
        peakTextureBytes = max(peakTextureBytes, stats.textureResourceMemoryByteCount)
        peakMeshBufferBytes = max(peakMeshBufferBytes, stats.meshBufferMemoryByteCount)
    }

    package static func + (lhs: Self, rhs: Self) -> Self {
        var sum = lhs
        sum.frames += rhs.frames
        sum.structuralTicks += rhs.structuralTicks
        sum.attachedCells += rhs.attachedCells
        sum.detachedCells += rhs.detachedCells
        sum.reattachedCells += rhs.reattachedCells
        sum.synchronousTextureLoads += rhs.synchronousTextureLoads
        sum.synchronousTextureLoadMilliseconds += rhs.synchronousTextureLoadMilliseconds
        sum.maxFrameSynchronousTextureLoadMilliseconds = max(lhs.maxFrameSynchronousTextureLoadMilliseconds,
                                                             rhs.maxFrameSynchronousTextureLoadMilliseconds)
        sum.framePathUploadBytes += rhs.framePathUploadBytes
        sum.textureRedecodes += rhs.textureRedecodes
        sum.meshReuploads += rhs.meshReuploads
        sum.indexRebuilds += rhs.indexRebuilds
        sum.maxFrameCPUActiveMilliseconds = max(lhs.maxFrameCPUActiveMilliseconds, rhs.maxFrameCPUActiveMilliseconds)
        sum.peakTextureBytes = max(lhs.peakTextureBytes, rhs.peakTextureBytes)
        sum.peakMeshBufferBytes = max(lhs.peakMeshBufferBytes, rhs.peakMeshBufferBytes)
        return sum
    }

    /// One table row: `leg | frames | loads | load ms (max) | upload MiB | re-decodes | mesh re-uploads | rebuilds/structural ticks`.
    package func reportRow(_ label: String) -> String {
        String(format: "%@ | %d | %d | %.1f (%.1f) | %.2f | %d | %d | %d/%d | %.1f",
               label, frames, synchronousTextureLoads, synchronousTextureLoadMilliseconds,
               maxFrameSynchronousTextureLoadMilliseconds, Double(framePathUploadBytes) / 1_048_576,
               textureRedecodes, meshReuploads, indexRebuilds, structuralTicks, maxFrameCPUActiveMilliseconds)
    }

    package static let reportHeader =
        "leg | frames | sync loads | load ms (worst frame) | upload MiB | tex re-decodes | mesh re-uploads | rebuilds/structural ticks | worst CPU ms"
}

/// Per-leg counters for one pass of the camera path.
package struct StreamingRunRecord: Sendable, Equatable, Codable {
    package private(set) var legs: [StreamGridLeg: StreamingCounters] = [:]

    package init() {}

    package subscript(leg: StreamGridLeg) -> StreamingCounters {
        get { legs[leg] ?? StreamingCounters() }
        set { legs[leg] = newValue }
    }

    package var total: StreamingCounters {
        StreamGridLeg.allCases.reduce(StreamingCounters()) { $0 + self[$1] }
    }

    package var report: String {
        ([StreamingCounters.reportHeader]
            + StreamGridLeg.allCases.map { self[$0].reportRow($0.rawValue) }
            + [total.reportRow("total")]).joined(separator: "\n")
    }
}

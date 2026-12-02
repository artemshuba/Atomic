import Foundation
import Metal

/// A few large heaps that hold the renderer's long-lived mesh buffers and material textures.
///
/// Every command buffer carries a list of the allocations its passes touch, and the kernel walks that
/// list on each submission. A scene of a few hundred meshes, each with its own vertex and index
/// buffer, and a hundred material textures made that walk a large share of a frame's submission cost
/// (and the driver's per-bind bookkeeping a share of encoding). A resource placed in a heap counts as
/// its heap, so the list shrinks to a handful of entries.
///
/// The heaps use shared storage, like the separate allocations they replace, and keep Metal's
/// automatic hazard tracking, so nothing else about how the resources are written or read changes.
/// Placement is automatic: a released resource frees its range for the next one. A resource too large
/// to share a heap, or one that finds no room when a new heap cannot be made, gets its own allocation
/// from the device, exactly as before.
final class MetalResourceHeapArena: @unchecked Sendable {
    /// Size of each heap: a typical house fits in a few, and an unused tail stays a small share of the
    /// GPU memory a scene uses.
    static let heapByteCount = 64 << 20
    /// Resources larger than this get their own allocation, so that one large texture does not leave
    /// most of a heap unusable for everything else.
    static let largestPlacedByteCount = 16 << 20

    private let device: MTLDevice
    private let lock = NSLock()
    private var heaps: [MTLHeap] = []

    init(device: MTLDevice) {
        self.device = device
    }

    /// Heaps the arena holds now.
    var heapCount: Int {
        lock.lock()
        defer { lock.unlock() }
        return heaps.count
    }

    /// A shared buffer holding a copy of `byteCount` bytes from `bytes`.
    func makeBuffer(bytes: UnsafeRawPointer, byteCount: Int) -> MTLBuffer? {
        let options: MTLResourceOptions = .storageModeShared
        let placement = device.heapBufferSizeAndAlign(length: byteCount, options: options)
        let placed = place(size: placement.size, alignment: placement.align) { heap in
            heap.makeBuffer(length: byteCount, options: options)
        }
        guard let buffer = placed else {
            return device.makeBuffer(bytes: bytes, length: byteCount, options: options)
        }
        buffer.contents().copyMemory(from: bytes, byteCount: byteCount)
        return buffer
    }

    /// A shared-storage texture for `descriptor`, placed in a heap when it fits one.
    func makeTexture(descriptor: MTLTextureDescriptor) -> MTLTexture? {
        guard descriptor.storageMode == .shared else { return device.makeTexture(descriptor: descriptor) }
        let placement = device.heapTextureSizeAndAlign(descriptor: descriptor)
        return place(size: placement.size, alignment: placement.align) { heap in
            heap.makeTexture(descriptor: descriptor)
        } ?? device.makeTexture(descriptor: descriptor)
    }

    /// Lets go of heaps that no longer hold anything, keeping one for the next resource.
    func releaseEmptyHeaps() {
        lock.lock()
        defer { lock.unlock() }
        var keptEmpty = false
        heaps.removeAll { heap in
            guard heap.usedSize == 0 else { return false }
            defer { keptEmpty = true }
            return keptEmpty
        }
    }

    /// Makes a resource in the first heap with room for it, adding a heap when none has.
    private func place<Resource>(size: Int, alignment: Int, make: (MTLHeap) -> Resource?) -> Resource? {
        guard size <= Self.largestPlacedByteCount else { return nil }

        lock.lock()
        defer { lock.unlock() }
        for heap in heaps where heap.maxAvailableSize(alignment: alignment) >= size {
            if let resource = make(heap) { return resource }
        }
        guard let heap = makeHeap() else { return nil }
        heaps.append(heap)
        return make(heap)
    }

    private func makeHeap() -> MTLHeap? {
        let descriptor = MTLHeapDescriptor()
        descriptor.type = .automatic
        descriptor.size = Self.heapByteCount
        descriptor.storageMode = .shared
        descriptor.hazardTrackingMode = .tracked
        let heap = device.makeHeap(descriptor: descriptor)
        heap?.label = "Resource Heap \(heaps.count)"
        return heap
    }
}

import Foundation
import Metal

/// Reusable CPU-written draw-uniform buffers, isolated by the renderer's caller-owned frame slot.
///
/// Slots `0...2` are the live frames-in-flight and slot `3` is reserved for offscreen
/// stills, which render one at a time. The ring does not advance itself: callers must pass the slot whose GPU work has
/// completed before rewriting it. Extra or negative slot values wrap deterministically, matching
/// the other frame-slot Metal resources.
///
/// Each slot grows geometrically and never shrinks. A failed or over-limit growth returns `nil`
/// without replacing or partially rewriting the slot's previous allocation. The caller must then
/// use the scalar draw path; instance data is never silently truncated.
final class MetalDrawUniformRing: @unchecked Sendable {
    static let liveFrameSlotCount = 3
    static let offscreenFrameSlot = liveFrameSlotCount
    static let defaultFrameSlotCount = liveFrameSlotCount + 1

    static let elementStride = MemoryLayout<GPUDrawUniforms>.stride

    struct Binding {
        let buffer: MTLBuffer
        let instanceCount: Int
        let elementCapacity: Int
        /// True only for the prepare call that allocated this slot generation.
        let didAllocate: Bool

        /// The entire caller-visible payload starts at buffer offset zero.
        let offset = 0

        var usedByteCount: Int {
            instanceCount * MetalDrawUniformRing.elementStride
        }

        var capacityByteCount: Int {
            elementCapacity * MetalDrawUniformRing.elementStride
        }
    }

    typealias BufferAllocator = (_ length: Int) -> MTLBuffer?

    private struct Slot {
        var buffer: MTLBuffer?
        var elementCapacity = 0
    }

    private let initialElementCapacity: Int
    private let maximumBufferLength: Int
    private let bufferAllocator: BufferAllocator
    /// Offscreen encoding may overlap a live worker frame. Slots own distinct buffers, but the slot
    /// table itself is shared Swift storage, so allocation/lookup is serialized while payload copies
    /// can proceed concurrently into different slot buffers.
    private let slotLock = NSLock()
    private var slots: [Slot]

    convenience init(
        device: MTLDevice,
        frameSlotCount: Int = MetalDrawUniformRing.defaultFrameSlotCount,
        initialElementCapacity: Int = 256,
        maximumBufferLength: Int? = nil
    ) {
        let limit = min(maximumBufferLength ?? device.maxBufferLength, device.maxBufferLength)
        self.init(
            frameSlotCount: frameSlotCount,
            initialElementCapacity: initialElementCapacity,
            maximumBufferLength: limit,
            bufferAllocator: { length in
                device.makeBuffer(length: length, options: .storageModeShared)
            }
        )
    }

    /// Injection point used by deterministic tests to record requested lengths, constrain the
    /// maximum independently of the host GPU, and force allocation failure.
    init(
        frameSlotCount: Int = MetalDrawUniformRing.defaultFrameSlotCount,
        initialElementCapacity: Int = 256,
        maximumBufferLength: Int,
        bufferAllocator: @escaping BufferAllocator
    ) {
        self.initialElementCapacity = max(1, initialElementCapacity)
        self.maximumBufferLength = max(0, maximumBufferLength)
        self.bufferAllocator = bufferAllocator
        self.slots = Array(repeating: Slot(), count: max(1, frameSlotCount))
    }

    /// Ensures one frame slot can hold every requested instance and returns its whole-buffer
    /// binding. `nil` means the caller must encode those objects with the scalar fallback path.
    /// No partial reservation is ever returned.
    func prepare(instanceCount: Int, frameSlot: Int) -> Binding? {
        guard instanceCount > 0,
              Self.elementStride > 0,
              instanceCount <= maximumBufferLength / Self.elementStride else {
            return nil
        }

        slotLock.lock()
        defer { slotLock.unlock() }

        let slotIndex = normalizedSlot(frameSlot)
        var didAllocate = false
        if slots[slotIndex].buffer == nil || slots[slotIndex].elementCapacity < instanceCount {
            guard let newCapacity = grownCapacity(
                from: slots[slotIndex].elementCapacity,
                required: instanceCount
            ) else {
                return nil
            }

            let (newByteCount, overflow) = newCapacity.multipliedReportingOverflow(by: Self.elementStride)
            guard !overflow,
                  newByteCount <= maximumBufferLength,
                  let newBuffer = bufferAllocator(newByteCount),
                  newBuffer.length >= newByteCount else {
                return nil
            }

            newBuffer.label = "Atomic.DrawUniforms.FrameSlot\(slotIndex)"
            slots[slotIndex] = Slot(buffer: newBuffer, elementCapacity: newCapacity)
            didAllocate = true
        }

        guard let buffer = slots[slotIndex].buffer else { return nil }
        return Binding(
            buffer: buffer,
            instanceCount: instanceCount,
            elementCapacity: slots[slotIndex].elementCapacity,
            didAllocate: didAllocate
        )
    }

    /// Uploads a complete, contiguous instance-uniform array into the selected frame slot.
    /// Allocation is resolved before the copy, so failure leaves the previous contents untouched.
    func upload(_ uniforms: [GPUDrawUniforms], frameSlot: Int) -> Binding? {
        uniforms.withUnsafeBufferPointer { pointer in
            upload(pointer, frameSlot: frameSlot)
        }
    }

    /// Buffer-pointer overload for callers that already own reusable CPU staging storage.
    func upload(
        _ uniforms: UnsafeBufferPointer<GPUDrawUniforms>,
        frameSlot: Int
    ) -> Binding? {
        guard let binding = prepare(instanceCount: uniforms.count, frameSlot: frameSlot),
              let source = uniforms.baseAddress else {
            return nil
        }
        memcpy(binding.buffer.contents(), source, binding.usedByteCount)
        return binding
    }

    private func normalizedSlot(_ frameSlot: Int) -> Int {
        ((frameSlot % slots.count) + slots.count) % slots.count
    }

    /// Deterministic doubling with a final clamp to the injected/device maximum. Clamping permits a
    /// valid non-power-of-two maximum without rejecting a request that still fits the device.
    private func grownCapacity(from currentCapacity: Int, required: Int) -> Int? {
        let maximumElementCapacity = maximumBufferLength / Self.elementStride
        guard required > 0, required <= maximumElementCapacity else { return nil }

        var capacity = max(currentCapacity, min(initialElementCapacity, maximumElementCapacity))
        while capacity < required {
            if capacity > maximumElementCapacity / 2 {
                capacity = maximumElementCapacity
            } else {
                capacity *= 2
            }
        }
        return capacity
    }
}

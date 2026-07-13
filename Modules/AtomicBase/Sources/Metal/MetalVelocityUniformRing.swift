import Foundation
import Metal

/// Frame-slot-isolated draw-uniform buffers for the instanced velocity pass, mirroring
/// ``MetalDrawUniformRing`` but for ``GPUVelocityDrawUniforms`` (the velocity pass carries
/// `model` + `prevModel`, not the forward `model` + `normalMatrix`, so it needs its own ring).
///
/// The velocity pass encodes once per frame on the live render worker, so only the live
/// frames-in-flight slots are needed. Callers pass the frame slot whose GPU work has completed;
/// each slot grows geometrically and never shrinks. A failed/over-limit growth returns `nil`
/// without disturbing the slot's previous contents — the caller then uses the scalar path.
final class MetalVelocityUniformRing: @unchecked Sendable {
    static let elementStride = MemoryLayout<GPUVelocityDrawUniforms>.stride

    struct Binding {
        let buffer: MTLBuffer
        let instanceCount: Int
    }

    private struct Slot {
        var buffer: MTLBuffer?
        var elementCapacity = 0
    }

    private let device: MTLDevice
    private let initialElementCapacity: Int
    private let maximumBufferLength: Int
    private let slotLock = NSLock()
    private var slots: [Slot]

    init(device: MTLDevice, frameSlotCount: Int, initialElementCapacity: Int = 256) {
        self.device = device
        self.initialElementCapacity = max(1, initialElementCapacity)
        self.maximumBufferLength = device.maxBufferLength
        self.slots = Array(repeating: Slot(), count: max(1, frameSlotCount))
    }

    /// Uploads a complete instance-uniform array into `frameSlot`, growing the slot if needed.
    /// `nil` means the caller must use the scalar velocity path; the previous slot contents are
    /// never partially overwritten.
    func upload(_ uniforms: [GPUVelocityDrawUniforms], frameSlot: Int) -> Binding? {
        guard !uniforms.isEmpty, Self.elementStride > 0,
              uniforms.count <= maximumBufferLength / Self.elementStride else {
            return nil
        }
        slotLock.lock()
        defer { slotLock.unlock() }

        let slotIndex = ((frameSlot % slots.count) + slots.count) % slots.count
        if slots[slotIndex].buffer == nil || slots[slotIndex].elementCapacity < uniforms.count {
            guard let capacity = grownCapacity(from: slots[slotIndex].elementCapacity, required: uniforms.count) else {
                return nil
            }
            let byteCount = capacity * Self.elementStride
            guard byteCount <= maximumBufferLength,
                  let buffer = device.makeBuffer(length: byteCount, options: .storageModeShared) else {
                return nil
            }
            buffer.label = "Atomic.VelocityDrawUniforms.FrameSlot\(slotIndex)"
            slots[slotIndex] = Slot(buffer: buffer, elementCapacity: capacity)
        }
        guard let buffer = slots[slotIndex].buffer else { return nil }
        uniforms.withUnsafeBytes { source in
            if let base = source.baseAddress {
                memcpy(buffer.contents(), base, uniforms.count * Self.elementStride)
            }
        }
        return Binding(buffer: buffer, instanceCount: uniforms.count)
    }

    func reset() {
        slotLock.lock()
        defer { slotLock.unlock() }
        for index in slots.indices { slots[index] = Slot() }
    }

    private func grownCapacity(from currentCapacity: Int, required: Int) -> Int? {
        let maximumElementCapacity = maximumBufferLength / Self.elementStride
        guard required > 0, required <= maximumElementCapacity else { return nil }
        var capacity = max(currentCapacity, min(initialElementCapacity, maximumElementCapacity))
        while capacity < required {
            capacity = capacity > maximumElementCapacity / 2 ? maximumElementCapacity : capacity * 2
        }
        return capacity
    }
}

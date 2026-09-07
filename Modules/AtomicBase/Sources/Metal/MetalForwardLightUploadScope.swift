import Metal

/// Frame-owned light publication memo. Used only within the renderer's exclusive encoding interval.
/// The first publication may use a completion-fenced ring slot. Later versions use fresh storage;
/// retaining a scope beyond that frame does not extend the ring slot's GPU lease.
final class MetalForwardLightUploadScope {
    struct Key: Equatable {
        let pass: ObjectIdentifier
        let frameSlot: Int
        let lights: ArraySlice<RenderLight>
        let pointSlices: [Int]
        let spotSlices: [Int]
        let rtLayers: [Int]
        let ltcTablesAvailable: Bool
    }

    private struct Entry {
        let key: Key
        let buffer: MTLBuffer
    }
    private var first: Entry?
    private var additional: [Entry] = []

    func resolve(key: Key, upload: (_ reusesSlotBuffer: Bool) -> MTLBuffer?) -> MTLBuffer? {
        if let first, first.key == key { return first.buffer }
        if let entry = additional.first(where: { $0.key == key }) { return entry.buffer }
        guard let buffer = upload(first == nil) else { return nil }
        let entry = Entry(key: key, buffer: buffer)
        if first == nil { first = entry } else { additional.append(entry) }
        return buffer
    }
}

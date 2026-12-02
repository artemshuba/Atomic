/// A value worked out from a frame's render items, kept while later frames hand over the very same
/// items.
///
/// A frame whose scene did not change reuses the previous frame's item stores
/// (``RenderFrameSnapshot/reusedItemStores``): the same arrays, not equal copies. A pass that derives
/// something from every item (a hash of the shadow casters, say) can then skip the scan. The memo
/// tells the same array by its storage and holds on to it, so the storage cannot be freed and handed
/// to a different array while the memo compares against it. Anything else, an equal array included,
/// works the value out again.
struct RasterItemStoreMemo<Key: Equatable, Value> {
    private var items: [RasterRenderItemHot]?
    private var key: Key?
    private var value: Value?

    /// The value for `items` and `key`: the kept one when both are what it was made from, otherwise
    /// `make()`, which is then kept.
    mutating func value(for items: [RasterRenderItemHot], key: Key, make: () -> Value) -> Value {
        if let value, let kept = self.items, self.key == key, Self.isSameStorage(kept, items) {
            return value
        }
        let made = make()
        self.items = items
        self.key = key
        value = made
        return made
    }

    /// Forgets the kept value and lets go of its items.
    mutating func reset() {
        items = nil
        key = nil
        value = nil
    }

    private static func isSameStorage(_ lhs: [RasterRenderItemHot], _ rhs: [RasterRenderItemHot]) -> Bool {
        guard lhs.count == rhs.count else { return false }
        return lhs.withUnsafeBufferPointer { left in
            rhs.withUnsafeBufferPointer { right in left.baseAddress == right.baseAddress }
        }
    }
}

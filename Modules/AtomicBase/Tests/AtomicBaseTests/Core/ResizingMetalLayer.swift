import ObjectiveC
import QuartzCore
import Synchronization

/// A view's own layer that takes a new size once, as its next drawable is asked for: a window resized between a frame's
/// preparation on the main actor and the render worker's `nextDrawable()`.
final class ResizingMetalLayer: CAMetalLayer {
    /// The size to take; a layer turned into this class can have no stored properties of its own.
    private static let pendingSize = Mutex<CGSize?>(nil)

    /// Has `layer` take `size` at its next `nextDrawable()`.
    static func resize(_ layer: CAMetalLayer, to size: CGSize) {
        pendingSize.withLock { $0 = size }
        object_setClass(layer, ResizingMetalLayer.self)
    }

    override func nextDrawable() -> (any CAMetalDrawable)? {
        let size = Self.pendingSize.withLock { pending in
            defer { pending = nil }
            return pending
        }
        if let size { drawableSize = size }
        return super.nextDrawable()
    }
}

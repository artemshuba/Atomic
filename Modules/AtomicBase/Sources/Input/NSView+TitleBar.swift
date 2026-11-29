//
//  NSView+TitleBar.swift
//  AtomicBase
//

#if os(macOS)
import AppKit

extension NSView {
    /// Whether `point`, in the superview's coordinates, is in the window's title bar: the band a window with a
    /// full-size content view lays its content under, above `NSWindow.contentLayoutRect`.
    ///
    /// A transparent title bar lets a click there through to the content under it. A view that would take that click
    /// keeps the window from being dragged or zoomed by its title bar, and in a viewport the camera turns as the
    /// window moves; returning nil from `hitTest(_:)` here leaves the band to the window.
    func liesUnderTitleBar(_ point: NSPoint) -> Bool {
        guard let window, window.styleMask.contains(.fullSizeContentView), let superview else { return false }
        return superview.convert(point, to: nil).y > window.contentLayoutRect.maxY
    }
}
#endif

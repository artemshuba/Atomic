extension KeyCode {
    /// The key code of a key that a hardware keyboard reports by its USB HID usage, as UIKit does, or nil for
    /// a key without one here.
    ///
    /// Key codes are the ones AppKit reports on every platform, so a host's bindings need no second table.
    static func code(forHIDUsage usage: Int) -> UInt16? {
        codesByHIDUsage[usage]
    }

    /// Keyboard page (0x07) of the USB HID usage tables, against the macOS virtual key codes.
    private static let codesByHIDUsage: [Int: UInt16] = [
        // Letters, A to Z.
        0x04: a, 0x05: 11, 0x06: c, 0x07: d, 0x08: e, 0x09: f, 0x0A: 5, 0x0B: 4, 0x0C: 34, 0x0D: 38,
        0x0E: 40, 0x0F: 37, 0x10: m, 0x11: 45, 0x12: 31, 0x13: 35, 0x14: q, 0x15: r, 0x16: s, 0x17: 17,
        0x18: 32, 0x19: v, 0x1A: w, 0x1B: 7, 0x1C: 16, 0x1D: 6,
        // Digits, 1 to 9 and 0.
        0x1E: 18, 0x1F: 19, 0x20: 20, 0x21: 21, 0x22: 23, 0x23: 22, 0x24: 26, 0x25: 28, 0x26: 25, 0x27: 29,
        // Return, Escape, Delete, Tab and Space.
        0x28: 36, 0x29: escape, 0x2A: delete, 0x2B: 48, 0x2C: space, 0x4C: forwardDelete,
        // Minus, equals, brackets, backslash, semicolon, quote, grave, comma, period and slash.
        0x2D: 27, 0x2E: 24, 0x2F: 33, 0x30: 30, 0x31: 42, 0x33: 41, 0x34: 39, 0x35: 50, 0x36: 43, 0x37: 47, 0x38: 44,
        // Arrows.
        0x4F: rightArrow, 0x50: leftArrow, 0x51: downArrow, 0x52: upArrow,
        // Modifiers. ``Input`` tells no side, so the right ones report the left ones' codes.
        0xE0: control, 0xE1: shift, 0xE2: option, 0xE3: command,
        0xE4: control, 0xE5: shift, 0xE6: option, 0xE7: command
    ]
}

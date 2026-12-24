/// A gain that moves to its target in a straight line, so that a change is not heard as a click.
struct SoundRamp {
    private(set) var value: Float = 0
    private(set) var target: Float = 0
    /// Frames left until the target.
    private(set) var remaining = 0
    private let length: Int
    private var step: Float = 0

    /// - Parameter length: Frames one change takes.
    init(length: Int) {
        self.length = max(1, length)
    }

    mutating func jump(to gain: Float) {
        value = gain
        target = gain
        remaining = 0
    }

    mutating func move(to gain: Float) {
        guard gain != target else { return }

        target = gain
        remaining = length
        step = (gain - value) / Float(length)
    }

    mutating func next() -> Float {
        guard remaining > 0 else { return value }

        remaining -= 1
        value = remaining == 0 ? target : value + step
        return value
    }
}

import Foundation

/// A grab dot on its way to the arrow that says which way it is pulled: a disc at `amount` 0, an arrow at 1, and what
/// lies between on the way. ``HandleShape/stretchArrow(axis:amount:)`` draws it, and so may hosts that draw handles of
/// their own.
public struct StretchArrowOutline: Sendable, Equatable {
    /// Where the arrow's tail and tip are along the axis, its shaft's and its head's half widths, of the dot's diameter.
    private static let tail: Float = -0.6
    private static let tip: Float = 1.15
    private static let shaftHalfWidth: Float = 0.17
    private static let headHalfWidth: Float = 0.46
    /// Where the head begins, of the way from the tail to the tip.
    private static let headStart: Float = 0.62
    /// How many slices the disc is cut into, and the arrow's rounded tail.
    private static let sliceCount = 40
    private static let tailSliceCount = 8

    /// The outline's upper edge from the tail to the tip: along the axis and off it, in the dot's diameter. The lower
    /// edge mirrors it.
    public let upperEdge: [SIMD2<Float>]

    /// - Parameter amount: 0 for the disc, 1 for the arrow.
    public init(amount: Float) {
        let amount = min(max(amount, 0), 1)
        upperEdge = Self.slices.map { slice in
            let disc = SIMD2(slice - 0.5, (slice * (1 - slice)).squareRoot())
            let arrow = SIMD2(Self.tail + (Self.tip - Self.tail) * slice, Self.arrowHalfWidth(at: slice))
            return disc + (arrow - disc) * amount
        }
    }

    /// Where the outline is cut, 0 to 1 from the tail: evenly round the disc, closely round the arrow's tail, and on
    /// both sides of where its head begins.
    private static let slices: [Float] = {
        let step: Float = 0.0005
        let round = (0...sliceCount).map { (1 - cos(Float($0) / Float(sliceCount) * .pi)) / 2 }
        let tail = (1...tailSliceCount).map { Float($0) / Float(tailSliceCount) * tailLength }
        return (round + tail + [headStart, headStart + step]).sorted()
    }()

    /// How long the rounded tail is, of the arrow.
    private static let tailLength = shaftHalfWidth / (tip - tail)

    private static func arrowHalfWidth(at slice: Float) -> Float {
        if slice > headStart { return headHalfWidth * (1 - slice) / (1 - headStart) }
        guard slice < tailLength else { return shaftHalfWidth }

        let back = 1 - slice / tailLength
        return shaftHalfWidth * (1 - back * back).squareRoot()
    }
}

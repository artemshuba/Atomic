import Foundation

/// A grab dot on its way to the arrow that says which way it is pulled: a disc at `amount` 0, a double-headed arrow at
/// 1, and what lies between on the way. ``HandleShape/stretchArrow(axis:amount:)`` draws it, and so may hosts that draw
/// handles of their own.
public struct StretchArrowOutline: Sendable, Equatable {
    /// Half the arrow's length, its shaft's and its heads' half widths, of the dot's diameter.
    private static let arrowHalfLength: Float = 0.95
    private static let shaftHalfWidth: Float = 0.14
    private static let headHalfWidth: Float = 0.42
    /// Where a head begins, of half the length.
    private static let headStart: Float = 0.46
    /// How many slices the half outline is cut into, between the disc's ends.
    private static let sliceCount = 48

    /// The outline's upper edge from the one tip to the other: along the axis and off it, in the dot's diameter. The
    /// lower edge mirrors it.
    public let upperEdge: [SIMD2<Float>]

    /// - Parameter amount: 0 for the disc, 1 for the arrow.
    public init(amount: Float) {
        let amount = min(max(amount, 0), 1)
        let halfLength = 0.5 + (Self.arrowHalfLength - 0.5) * amount
        upperEdge = Self.slices.map { slice in
            let disc = (1 - slice * slice).squareRoot() / 2
            let offset = disc + (Self.arrowHalfWidth(at: abs(slice)) - disc) * amount
            return SIMD2(slice * halfLength, offset)
        }
    }

    /// Where the outline is cut, -1 to 1: evenly round the disc, and closely on both sides of where the heads begin.
    private static let slices: [Float] = {
        let step: Float = 0.001
        let round = (0...sliceCount).map { -cos(Float($0) / Float(sliceCount) * .pi) }
        let steps = [headStart, headStart + step].flatMap { [$0, -$0] }
        return (round + steps).map { min(max($0, -1), 1) }.sorted()
    }()

    private static func arrowHalfWidth(at distance: Float) -> Float {
        distance > headStart ? headHalfWidth * (1 - distance) / (1 - headStart) : shaftHalfWidth
    }
}

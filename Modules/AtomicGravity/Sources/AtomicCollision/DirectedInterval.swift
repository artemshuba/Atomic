import Foundation

/// A closed Double interval whose operations round outwards.
///
/// This is intentionally internal. Public collision certificates expose only the final scalar
/// bounds, not the arithmetic representation used to construct them.
struct DirectedInterval: Sendable, Equatable {
    let lower: Double
    let upper: Double

    init(exact value: Double) {
        precondition(value.isFinite)
        lower = value
        upper = value
    }

    init(lower: Double, upper: Double) {
        precondition(lower.isFinite && upper.isFinite && lower <= upper)
        self.lower = lower
        self.upper = upper
    }

    static func + (lhs: DirectedInterval, rhs: DirectedInterval) -> DirectedInterval {
        DirectedInterval(
            lower: DirectedRounding.addDown(lhs.lower, rhs.lower),
            upper: DirectedRounding.addUp(lhs.upper, rhs.upper)
        )
    }

    static func - (lhs: DirectedInterval, rhs: DirectedInterval) -> DirectedInterval {
        DirectedInterval(
            lower: DirectedRounding.subtractDown(lhs.lower, rhs.upper),
            upper: DirectedRounding.subtractUp(lhs.upper, rhs.lower)
        )
    }

    static prefix func - (value: DirectedInterval) -> DirectedInterval {
        DirectedInterval(lower: -value.upper, upper: -value.lower)
    }

    static func * (lhs: DirectedInterval, rhs: DirectedInterval) -> DirectedInterval {
        let lowerProducts = [
            DirectedRounding.multiplyDown(lhs.lower, rhs.lower),
            DirectedRounding.multiplyDown(lhs.lower, rhs.upper),
            DirectedRounding.multiplyDown(lhs.upper, rhs.lower),
            DirectedRounding.multiplyDown(lhs.upper, rhs.upper)
        ]
        let upperProducts = [
            DirectedRounding.multiplyUp(lhs.lower, rhs.lower),
            DirectedRounding.multiplyUp(lhs.lower, rhs.upper),
            DirectedRounding.multiplyUp(lhs.upper, rhs.lower),
            DirectedRounding.multiplyUp(lhs.upper, rhs.upper)
        ]
        return DirectedInterval(
            lower: lowerProducts.min()!,
            upper: upperProducts.max()!
        )
    }

    func square() -> DirectedInterval {
        if lower <= 0, upper >= 0 {
            return DirectedInterval(
                lower: 0,
                upper: max(
                    DirectedRounding.multiplyUp(lower, lower),
                    DirectedRounding.multiplyUp(upper, upper)
                )
            )
        }
        let firstLower = DirectedRounding.multiplyDown(lower, lower)
        let secondLower = DirectedRounding.multiplyDown(upper, upper)
        let firstUpper = DirectedRounding.multiplyUp(lower, lower)
        let secondUpper = DirectedRounding.multiplyUp(upper, upper)
        return DirectedInterval(
            lower: max(0, min(firstLower, secondLower)),
            upper: max(firstUpper, secondUpper)
        )
    }
}

struct DirectedInterval3: Sendable, Equatable {
    let x: DirectedInterval
    let y: DirectedInterval
    let z: DirectedInterval

    init(exactX x: Double, y: Double, z: Double) {
        self.x = DirectedInterval(exact: x)
        self.y = DirectedInterval(exact: y)
        self.z = DirectedInterval(exact: z)
    }

    static func + (lhs: DirectedInterval3, rhs: DirectedInterval3) -> DirectedInterval3 {
        DirectedInterval3(x: lhs.x + rhs.x, y: lhs.y + rhs.y, z: lhs.z + rhs.z)
    }

    static func - (lhs: DirectedInterval3, rhs: DirectedInterval3) -> DirectedInterval3 {
        DirectedInterval3(x: lhs.x - rhs.x, y: lhs.y - rhs.y, z: lhs.z - rhs.z)
    }

    static func * (lhs: DirectedInterval3, rhs: DirectedInterval) -> DirectedInterval3 {
        DirectedInterval3(x: lhs.x * rhs, y: lhs.y * rhs, z: lhs.z * rhs)
    }

    static func dot(_ lhs: DirectedInterval3, _ rhs: DirectedInterval3) -> DirectedInterval {
        lhs.x * rhs.x + lhs.y * rhs.y + lhs.z * rhs.z
    }

    func squaredNorm() -> DirectedInterval {
        x.square() + y.square() + z.square()
    }

    init(x: DirectedInterval, y: DirectedInterval, z: DirectedInterval) {
        self.x = x
        self.y = y
        self.z = z
    }
}

enum DirectedRounding {
    static func addDown(_ lhs: Double, _ rhs: Double) -> Double {
        let (value, error) = twoSum(lhs, rhs)
        guard value.isFinite else { return value }
        return error < 0 ? value.nextDown : value
    }

    static func addUp(_ lhs: Double, _ rhs: Double) -> Double {
        let (value, error) = twoSum(lhs, rhs)
        guard value.isFinite else { return value }
        return error > 0 ? value.nextUp : value
    }

    static func subtractDown(_ lhs: Double, _ rhs: Double) -> Double {
        addDown(lhs, -rhs)
    }

    static func subtractUp(_ lhs: Double, _ rhs: Double) -> Double {
        addUp(lhs, -rhs)
    }

    static func multiplyDown(_ lhs: Double, _ rhs: Double) -> Double {
        let value = lhs * rhs
        guard value.isFinite else { return value }
        if lhs == 0 || rhs == 0 { return value }
        // `addingProduct` is `self + lhs * rhs`, so this is the exact-product residual
        // `lhs * rhs - value`, rounded once by the fused operation.
        let error = (-value).addingProduct(lhs, rhs)
        if error < 0 { return value.nextDown }
        if error > 0 { return value }
        // A zero FMA residual can itself have underflowed. Expanding by one representable value keeps
        // the result conservative without assuming an exact product.
        return value.nextDown
    }

    static func multiplyUp(_ lhs: Double, _ rhs: Double) -> Double {
        let value = lhs * rhs
        guard value.isFinite else { return value }
        if lhs == 0 || rhs == 0 { return value }
        let error = (-value).addingProduct(lhs, rhs)
        if error > 0 { return value.nextUp }
        if error < 0 { return value }
        return value.nextUp
    }

    static func sqrtDown(_ value: Double) -> Double {
        precondition(value.isFinite && value >= 0)
        if value == 0 { return 0 }
        return sqrt(value).nextDown
    }

    static func sqrtUp(_ value: Double) -> Double {
        precondition(value.isFinite && value >= 0)
        if value == 0 { return 0 }
        return sqrt(value).nextUp
    }

    private static func twoSum(_ lhs: Double, _ rhs: Double) -> (sum: Double, error: Double) {
        let sum = lhs + rhs
        guard sum.isFinite else { return (sum, 0) }
        let rhsVirtual = sum - lhs
        let error = (lhs - (sum - rhsVirtual)) + (rhs - rhsVirtual)
        return (sum, error)
    }
}

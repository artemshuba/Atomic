import AtomicBase
import simd

/// A position and an orthonormal orientation. Forward is -Z and up is +Y, in the engine and in PHASE alike.
struct SoundPose: Equatable {
    /// Directions shorter than this have no usable orientation.
    private static let shortestDirection: Float = 1e-6

    let position: SIMD3<Float>
    let right: SIMD3<Float>
    let up: SIMD3<Float>

    var forward: SIMD3<Float> { simd_cross(up, right) }
    var matrix: simd_float4x4 {
        simd_float4x4(SIMD4(right, 0), SIMD4(up, 0), SIMD4(-forward, 0), SIMD4(position, 1))
    }

    /// Straightens `up` against `forward`. Parallel or empty directions fall back to an arbitrary valid orientation.
    init(position: Vector3, forward: Vector3 = Vector3(0, 0, -1), up: Vector3 = Vector3(0, 1, 0)) {
        let ahead = Self.direction(forward) ?? SIMD3(0, 0, -1)
        let sideways = Self.direction(simd_cross(ahead, Self.vector(up)))
            ?? simd_normalize(simd_cross(ahead, abs(ahead.y) < 0.9 ? SIMD3(0, 1, 0) : SIMD3(1, 0, 0)))

        self.position = Self.vector(position)
        right = sideways
        self.up = simd_cross(sideways, ahead)
    }

    /// The world pose of a node, without its scale.
    @MainActor
    init(_ node: Node) {
        self.init(position: node.worldPosition, forward: node.forward, up: node.up)
    }

    private static func vector(_ value: Vector3) -> SIMD3<Float> {
        SIMD3(value.x, value.y, value.z)
    }

    private static func direction(_ value: Vector3) -> SIMD3<Float>? {
        direction(vector(value))
    }

    private static func direction(_ value: SIMD3<Float>) -> SIMD3<Float>? {
        let length = simd_length(value)
        return length.isFinite && length > shortestDirection ? value / length : nil
    }
}

import AtomicBase
import Testing
import simd
@testable import AtomicSound

@MainActor
struct SoundPoseTests {
    private func expect(
        _ value: SIMD3<Float>, _ expected: SIMD3<Float>, _ location: SourceLocation = #_sourceLocation
    ) {
        #expect(simd_distance(value, expected) < 0.0001, sourceLocation: location)
    }

    @Test func aTurnedNodeLooksAlongItsAxes() {
        let node = Node()
        node.position = Vector3(1, 2, 3)
        node.rotation = Vector3(0, .pi / 2, 0)
        node.scale = Vector3(5, 5, 5)
        let pose = SoundPose(node)
        // A quarter turn to the left from -Z looks along -X, so the right ear is towards -Z.
        expect(pose.forward, SIMD3(-1, 0, 0))
        expect(pose.right, SIMD3(0, 0, -1))
        expect(pose.up, SIMD3(0, 1, 0))
        #expect(pose.matrix.columns.3 == SIMD4(1, 2, 3, 1))
        #expect(abs(simd_determinant(pose.matrix) - 1) < 0.0001)
    }

    @Test func aTiltedUpIsStraightened() {
        let pose = SoundPose(position: .zero, forward: Vector3(0, 0, -2), up: Vector3(0, 1, -1))
        expect(pose.forward, SIMD3(0, 0, -1))
        expect(pose.up, SIMD3(0, 1, 0))
    }

    @Test(arguments: [Vector3(0, 0, 0), Vector3(0, 1, 0), Vector3(0, -1, 0), Vector3(.nan, 0, 0)])
    func impossibleDirectionsStillGiveARotation(forward: Vector3) {
        let matrix = SoundPose(position: .zero, forward: forward, up: Vector3(0, 1, 0)).matrix
        #expect(abs(simd_determinant(matrix) - 1) < 0.0001)
    }
}

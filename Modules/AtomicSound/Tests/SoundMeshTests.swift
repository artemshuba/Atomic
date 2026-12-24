import AtomicBase
import AtomicSound
import Testing

struct SoundMeshTests {
    @Test func aBoxIsClosedAndFacesOutward() {
        let box = SoundMesh.box(size: Vector3(2, 4, 6))
        #expect(box.indices.count == 36)
        // The signed volume is positive only if every face winds outward.
        var volume: Float = 0
        for corner in stride(from: 0, to: box.indices.count, by: 3) {
            let a = box.positions[Int(box.indices[corner])]
            let b = box.positions[Int(box.indices[corner + 1])]
            let c = box.positions[Int(box.indices[corner + 2])]
            volume += Vector3.dot(a, Vector3.cross(b, c)) / 6
        }
        #expect(abs(volume - 48) < 0.001)
    }

    @Test func brokenTrianglesAreRefused() {
        let corners = [Vector3(0, 0, 0), Vector3(1, 0, 0), Vector3(0, 1, 0)]
        #expect(throws: SoundFailure.self) { try SoundMesh(positions: corners, indices: []) }
        #expect(throws: SoundFailure.self) { try SoundMesh(positions: corners, indices: [0, 1]) }
        #expect(throws: SoundFailure.self) { try SoundMesh(positions: corners, indices: [0, 1, 3]) }
    }

    @Test func theInverseCurveHalvesAtTwiceTheReference() {
        let curve = SoundAttenuation.inverse(reference: 2)
        #expect(curve.gain(at: 1) == 1)
        #expect(curve.gain(at: 4) == 0.5)
        #expect(SoundAttenuation { _ in -.infinity }.gain(at: 1) == 0)
    }
}

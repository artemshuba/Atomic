import AtomicBase

/// The triangles of an occluder, in the space of the node that carries it.
public struct SoundMesh: Sendable {
    /// Corners of the triangles.
    public let positions: [Vector3]
    /// Three indices into ``positions`` per triangle.
    public let indices: [UInt32]

    /// - Throws: ``SoundFailure`` if there is no whole triangle, or if an index is out of range.
    public init(positions: [Vector3], indices: [UInt32]) throws {
        guard !indices.isEmpty, indices.count.isMultiple(of: 3), indices.allSatisfy({ $0 < positions.count })
        else { throw SoundFailure(.occluder, reason: "An occluder needs whole triangles with indices in range.") }

        self.positions = positions
        self.indices = indices
    }

    /// An axis-aligned box around the origin.
    public static func box(size: Vector3) -> SoundMesh {
        let half = size * 0.5
        let positions = (0..<8).map { corner in
            Vector3(
                corner & 1 == 0 ? -half.x : half.x,
                corner & 2 == 0 ? -half.y : half.y,
                corner & 4 == 0 ? -half.z : half.z)
        }

        return SoundMesh(uncheckedPositions: positions, indices: [
            0, 2, 3, 0, 3, 1, 4, 5, 7, 4, 7, 6,
            0, 1, 5, 0, 5, 4, 2, 6, 7, 2, 7, 3,
            0, 4, 6, 0, 6, 2, 1, 3, 7, 1, 7, 5
        ])
    }

    private init(uncheckedPositions positions: [Vector3], indices: [UInt32]) {
        self.positions = positions
        self.indices = indices
    }
}

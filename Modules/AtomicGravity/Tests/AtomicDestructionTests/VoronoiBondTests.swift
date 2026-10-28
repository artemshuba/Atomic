import XCTest
import AtomicBase
import AtomicGravity
@testable import AtomicDestruction

/// Phase B2: the Voronoi baker persists cell adjacency (bonds) alongside the chunks it already
/// produced. These tests exercise the bond rule
/// ("Bond strength = material toughness ×
/// shared-face area from the Voronoi bake — the baker already knows the cell adjacency — persist
/// it").
final class VoronoiBondTests: XCTestCase {

    /// Two seeds placed symmetrically about the cube center along x share exactly one bond: the
    /// bisector plane is then precisely the cube's x-midplane, so its area is the full cross-section
    /// (`size²`) and its centroid is the cube center.
    @MainActor
    func testTwoSeedsProduceSingleBondAtMidplane() {
        let bake = bakeTwoSeedsSymmetricAlongX(size: 2)

        XCTAssertEqual(bake.chunks.count, 2)
        XCTAssertEqual(bake.bonds.count, 1)

        let bond = bake.bonds[0]
        XCTAssertEqual(bond.chunkA, 0)
        XCTAssertEqual(bond.chunkB, 1)
        XCTAssertEqual(bond.area, 4.0, accuracy: 1e-3, "size² for a size-2 cube's full midplane cross-section")
        XCTAssertEqual(bond.centroid.x, 0, accuracy: 1e-3)
        XCTAssertEqual(bond.centroid.y, 0, accuracy: 1e-3)
        XCTAssertEqual(bond.centroid.z, 0, accuracy: 1e-3)
    }

    /// Areas are computed in unwarped (final) space: stretching along the bisector normal moves the
    /// cells' thickness, not the shared midplane's cross-section, so the bond area is unchanged by
    /// anisotropy.
    @MainActor
    func testAnisotropyDoesNotChangeMidplaneBondArea() {
        let bake = bakeTwoSeedsSymmetricAlongX(size: 2, anisotropy: 3)

        XCTAssertEqual(bake.bonds.count, 1)
        let bond = bake.bonds[0]
        XCTAssertEqual(bond.area, 4.0, accuracy: 1e-3)
        XCTAssertEqual(bond.centroid.x, 0, accuracy: 1e-3)
        XCTAssertEqual(bond.centroid.y, 0, accuracy: 1e-3)
        XCTAssertEqual(bond.centroid.z, 0, accuracy: 1e-3)
    }

    /// For a multi-seed bake, every bond must reference valid, ordered, non-duplicated chunk indices.
    @MainActor
    func testBondIndexingIsSymmetricOrderedAndInBounds() {
        let bake = VoronoiFracture.bakeCube(size: 1, chunkCount: 16, color: Vector3(1, 1, 1), seed: 7)

        var seenPairs = Set<[Int]>()
        for bond in bake.bonds {
            XCTAssertLessThan(bond.chunkA, bond.chunkB, "bonds must be emitted with chunkA < chunkB")
            XCTAssertGreaterThanOrEqual(bond.chunkA, 0)
            XCTAssertLessThan(bond.chunkA, bake.chunks.count)
            XCTAssertLessThan(bond.chunkB, bake.chunks.count)

            let pair = [bond.chunkA, bond.chunkB]
            XCTAssertFalse(seenPairs.contains(pair), "no duplicate bonds for the same chunk pair")
            seenPairs.insert(pair)
        }
    }

    /// The same seed must always produce the same chunks and the same bonds, in the same order.
    @MainActor
    func testDeterministicBondsForSameSeed() {
        let bakeA = VoronoiFracture.bakeCube(size: 1, chunkCount: 12, color: Vector3(1, 1, 1), seed: 99)
        let bakeB = VoronoiFracture.bakeCube(size: 1, chunkCount: 12, color: Vector3(1, 1, 1), seed: 99)

        XCTAssertEqual(bakeA.chunks.count, bakeB.chunks.count)
        XCTAssertEqual(bakeA.bonds, bakeB.bonds)
    }

    /// A Voronoi partition of a convex volume is connected, so with several seeds the bond graph must
    /// span at least `chunkCount - 1` edges, and every bond must carry a strictly positive area.
    @MainActor
    func testMultiSeedBakeIsConnectedWithPositiveAreaBonds() {
        let bake = VoronoiFracture.bakeCube(size: 1, chunkCount: 10, color: Vector3(1, 1, 1), seed: 123)

        for bond in bake.bonds {
            XCTAssertGreaterThan(bond.area, 0)
        }
        XCTAssertGreaterThanOrEqual(bake.bonds.count, bake.chunks.count - 1)
    }

    /// `fractureCube` (the pre-B2 API) must keep compiling and behaving identically to
    /// `bakeCube(...).chunks` — existing callers (`FractureComponent`, `DestructionSystem`) rely on it.
    @MainActor
    func testFractureCubeMatchesBakeCubeChunks() {
        let chunks = VoronoiFracture.fractureCube(size: 1, chunkCount: 16, color: Vector3(1, 1, 1), seed: 42)
        let bake = VoronoiFracture.bakeCube(size: 1, chunkCount: 16, color: Vector3(1, 1, 1), seed: 42)

        XCTAssertEqual(chunks.count, bake.chunks.count)
        for (a, b) in zip(chunks, bake.chunks) {
            XCTAssertEqual(a.volume, b.volume)
            XCTAssertEqual(a.localCenter, b.localCenter)
        }
    }

    // MARK: - Helpers

    /// Bakes a cube with exactly two seeds placed symmetrically about the center along x — the
    /// bisector plane between them is then exactly the cube's x = 0 midplane.
    ///
    /// Uses the internal ``VoronoiFracture/bake(size:seeds:color:axis:anisotropy:)`` seam so the
    /// geometry is exact rather than searched for: two seeds at ±¼·size along x give the x = 0
    /// midplane bond directly. The warp axis is x, so `anisotropy > 1` stretches *across* the bond —
    /// the case `testAnisotropyDoesNotChangeMidplaneBondArea` checks the area is invariant to.
    @MainActor
    private func bakeTwoSeedsSymmetricAlongX(size: Float, anisotropy: Float = 1) -> FractureBake {
        VoronoiFracture.bake(
            size: size,
            seeds: [Vector3(-size * 0.25, 0, 0), Vector3(size * 0.25, 0, 0)],
            color: Vector3(1, 1, 1),
            axis: Vector3(1, 0, 0),
            anisotropy: anisotropy
        )
    }
}

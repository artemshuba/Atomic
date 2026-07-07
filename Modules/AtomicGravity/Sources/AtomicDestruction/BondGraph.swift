import Foundation
import AtomicBase

/// The outcome of applying one impact to a bond graph: how the structure re-partitions and which
/// bonds survived.
///
/// This is pure topology — no physics, no nodes — so it is exhaustively unit-testable on its own and
/// is the seam the ``BondGraphSystem`` drives node rebuilds from. A later, more physical stress model
/// (a support-graph linear solve) can replace ``BondGraph/fracture(members:bonds:supported:hitChunk:impulse:toughness:falloff:maxRingDepth:)``
/// without touching the partition/rebuild code.
public struct BondGraphFractureResult: Equatable {
    /// One resulting connected component after the break.
    public struct Component: Equatable {
        /// Member chunk indices (into the structure's chunk array), ascending.
        public let chunks: [Int]
        /// True if the component still contains at least one supported (anchored) chunk.
        public let isSupported: Bool
    }

    /// The connected components the structure fell into, ordered by their smallest chunk index. A
    /// single element means the structure stayed in one piece (though bonds may still have broken —
    /// see ``brokenBondCount``, that is progressive weakening).
    public let components: [Component]
    /// The bonds that did not break, so the caller can persist the weakened graph.
    public let survivingBonds: [FractureBond]
    /// How many bonds this impact broke.
    public let brokenBondCount: Int
}

/// Pure bond-graph fracture logic: an impact enters at one chunk, stress decays along bonds, overloaded
/// bonds break, and the surviving bonds define the new connected components.
public enum BondGraph {
    /// Applies an impact at `hitChunk` and returns the resulting partition.
    ///
    /// Stress model (the simplest correct form — breadth-first ring decay): a breadth-first walk from
    /// `hitChunk` over the bond graph assigns each reachable chunk a *ring* (its bond distance from the
    /// hit). A bond spanning rings receives `impulse · falloff^r`, where `r` is the smaller ring of its
    /// two endpoints, and breaks when that exceeds its strength `toughness · bond.area`. Bonds farther
    /// than `maxRingDepth`, and bonds in a part of the graph not reachable from the hit, are left
    /// intact. Nearest bonds break first; a larger `impulse` reaches farther rings (bigger detached
    /// region); a higher `toughness` breaks fewer bonds — which is what gives energy scaling and
    /// material differentiation.
    ///
    /// - Parameters:
    ///   - members: the chunk indices this structure currently owns (ascending or not; used as the
    ///     universe for the partition).
    ///   - bonds: the structure's induced bonds (both endpoints are members).
    ///   - supported: the subset of `members` anchored to static geometry.
    ///   - hitChunk: the struck chunk (a member); if not a member, nothing breaks.
    ///   - impulse: the contact impulse magnitude entering at `hitChunk`.
    ///   - toughness: material toughness; bond strength is `toughness · area`.
    ///   - falloff: per-ring stress multiplier in `(0, 1]`.
    ///   - maxRingDepth: rings beyond this are not traversed (their bonds never break).
    /// - Returns: the connected components (deterministically ordered) plus the surviving bonds.
    public static func fracture(
        members: [Int],
        bonds: [FractureBond],
        supported: Set<Int>,
        hitChunk: Int,
        impulse: Float,
        toughness: Float,
        falloff: Float,
        maxRingDepth: Int
    ) -> BondGraphFractureResult {
        let memberSet = Set(members)
        let clampedFalloff = max(0, min(1, falloff))

        // Adjacency over member-internal bonds, neighbours kept sorted for deterministic BFS.
        var adjacency: [Int: [Int]] = [:]
        for bond in bonds where memberSet.contains(bond.chunkA) && memberSet.contains(bond.chunkB) {
            adjacency[bond.chunkA, default: []].append(bond.chunkB)
            adjacency[bond.chunkB, default: []].append(bond.chunkA)
        }
        for key in adjacency.keys { adjacency[key]?.sort() }

        // Breadth-first ring assignment from the hit chunk (unreachable chunks stay absent = ∞ ring).
        var ring: [Int: Int] = [:]
        if memberSet.contains(hitChunk) {
            ring[hitChunk] = 0
            var frontier = [hitChunk]
            while !frontier.isEmpty {
                var next: [Int] = []
                for chunk in frontier {
                    let depth = ring[chunk] ?? 0
                    guard depth < maxRingDepth else { continue }
                    for neighbour in adjacency[chunk] ?? [] where ring[neighbour] == nil {
                        ring[neighbour] = depth + 1
                        next.append(neighbour)
                    }
                }
                frontier = next
            }
        }

        // Break overloaded bonds within reach; keep everything else.
        var survivingBonds: [FractureBond] = []
        var brokenBondCount = 0
        for bond in bonds {
            guard memberSet.contains(bond.chunkA), memberSet.contains(bond.chunkB) else {
                survivingBonds.append(bond)
                continue
            }
            let ringA = ring[bond.chunkA]
            let ringB = ring[bond.chunkB]
            // A bond is only stressed if at least one endpoint was reached by the impact.
            guard let nearRing = minRing(ringA, ringB) else {
                survivingBonds.append(bond)
                continue
            }
            let received = impulse * pow(clampedFalloff, Float(nearRing))
            let strength = toughness * bond.area
            if received > strength {
                brokenBondCount += 1
            } else {
                survivingBonds.append(bond)
            }
        }

        let components = partition(members: members, bonds: survivingBonds, supported: supported)
        return BondGraphFractureResult(
            components: components,
            survivingBonds: survivingBonds,
            brokenBondCount: brokenBondCount
        )
    }

    /// Connected components of `members` under `bonds` (union-find), each tagged supported if it holds
    /// any supported chunk, ordered by smallest member index for determinism.
    static func partition(
        members: [Int],
        bonds: [FractureBond],
        supported: Set<Int>
    ) -> [BondGraphFractureResult.Component] {
        var parent: [Int: Int] = [:]
        for member in members { parent[member] = member }

        func find(_ x: Int) -> Int {
            var root = x
            while let p = parent[root], p != root { root = p }
            // Path compression.
            var node = x
            while let p = parent[node], p != root {
                parent[node] = root
                node = p
            }
            return root
        }
        func union(_ a: Int, _ b: Int) {
            let ra = find(a), rb = find(b)
            if ra != rb { parent[max(ra, rb)] = min(ra, rb) }
        }

        for bond in bonds where parent[bond.chunkA] != nil && parent[bond.chunkB] != nil {
            union(bond.chunkA, bond.chunkB)
        }

        var groups: [Int: [Int]] = [:]
        for member in members { groups[find(member), default: []].append(member) }

        return groups
            .map { _, chunks in
                let sorted = chunks.sorted()
                return BondGraphFractureResult.Component(
                    chunks: sorted,
                    isSupported: sorted.contains { supported.contains($0) }
                )
            }
            .sorted { ($0.chunks.first ?? 0) < ($1.chunks.first ?? 0) }
    }

    private static func minRing(_ a: Int?, _ b: Int?) -> Int? {
        switch (a, b) {
        case let (x?, y?): return min(x, y)
        case let (x?, nil): return x
        case let (nil, y?): return y
        case (nil, nil): return nil
        }
    }
}

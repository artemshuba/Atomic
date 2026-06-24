import Foundation

/// A static, flattened bounding-volume hierarchy over world-space AABBs, used as a broad phase for
/// culling: a single node-bounds test accepts or rejects a whole subtree, so cost scales with what
/// survives rather than the number of entries. Built once over a set of entries (e.g. the scene's
/// meshes) and queried per frame; rebuild when the entry set or its bounds change.
///
/// Built with a median centroid split on the largest-extent axis (balanced, cheap to build — good
/// enough for a broad phase). Nodes are flattened: an interior node's left child is the next node in
/// `nodes`, its right child index is stored; a leaf owns a contiguous range of `orderedEntries`.
public struct BoundingVolumeHierarchy {
    struct Node {
        var bounds: AxisAlignedBoundingBox
        var rightChild: Int32
        var entryStart: Int32
        var entryCount: Int32
        var isLeaf: Bool { entryCount > 0 }
    }

    private var nodes: [Node] = []
    /// Caller entry indices, reordered so each leaf owns a contiguous range.
    public private(set) var orderedEntries: [Int] = []

    /// Whether the hierarchy contains no nodes.
    public var isEmpty: Bool { nodes.isEmpty }
    /// Number of flattened nodes in the hierarchy.
    public var nodeCount: Int { nodes.count }

    private struct BuildEntry {
        var index: Int
        var bounds: AxisAlignedBoundingBox
        var centroid: Vector3
    }

    /// Builds a BVH over `bounds`; each entry's payload is its index into `bounds`.
    public init(bounds: [AxisAlignedBoundingBox], maxLeafSize: Int = 4) {
        guard !bounds.isEmpty else { return }
        let leafSize = max(1, maxLeafSize)
        var entries = bounds.enumerated().map {
            BuildEntry(index: $0.offset, bounds: $0.element, centroid: $0.element.center)
        }
        orderedEntries.reserveCapacity(bounds.count)
        nodes.reserveCapacity(2 * (bounds.count / leafSize + 1))
        _ = build(&entries, range: 0 ..< entries.count, maxLeafSize: leafSize)
    }

    private mutating func build(_ entries: inout [BuildEntry], range: Range<Int>, maxLeafSize: Int) -> Int32 {
        let nodeBounds = Self.union(of: entries, range: range)
        let nodeIndex = nodes.count

        if range.count <= maxLeafSize {
            let start = orderedEntries.count
            for i in range { orderedEntries.append(entries[i].index) }
            nodes.append(Node(bounds: nodeBounds, rightChild: 0,
                              entryStart: Int32(start), entryCount: Int32(range.count)))
            return Int32(nodeIndex)
        }

        // Reserve this interior slot, then split by the median centroid on the widest axis.
        nodes.append(Node(bounds: nodeBounds, rightChild: 0, entryStart: 0, entryCount: 0))
        let axis = Self.widestCentroidAxis(of: entries, range: range)
        entries[range].sort { Self.component($0.centroid, axis) < Self.component($1.centroid, axis) }
        let mid = range.lowerBound + range.count / 2

        _ = build(&entries, range: range.lowerBound ..< mid, maxLeafSize: maxLeafSize) // left = nodeIndex + 1
        let rightChild = build(&entries, range: mid ..< range.upperBound, maxLeafSize: maxLeafSize)
        nodes[nodeIndex].rightChild = rightChild
        return Int32(nodeIndex)
    }

    /// Visits each entry index whose leaf survives `accept` for the node and all its ancestors.
    /// `accept` is the broad-phase predicate (e.g. `frustum.intersects`).
    public func traverse(accept: (AxisAlignedBoundingBox) -> Bool, visit: (Int) -> Void) {
        guard !nodes.isEmpty else { return }
        var stack = [Int32]()
        stack.append(0)
        while let nodeIndex = stack.popLast() {
            let node = nodes[Int(nodeIndex)]
            guard accept(node.bounds) else { continue }
            if node.isLeaf {
                let start = Int(node.entryStart)
                for i in start ..< start + Int(node.entryCount) {
                    visit(orderedEntries[i])
                }
            } else {
                stack.append(nodeIndex + 1)     // left child
                stack.append(node.rightChild)   // right child
            }
        }
    }

    private static func union(of entries: [BuildEntry], range: Range<Int>) -> AxisAlignedBoundingBox {
        var minimum = entries[range.lowerBound].bounds.min
        var maximum = entries[range.lowerBound].bounds.max
        for i in (range.lowerBound + 1) ..< range.upperBound {
            let b = entries[i].bounds
            minimum = Vector3(Swift.min(minimum.x, b.min.x), Swift.min(minimum.y, b.min.y), Swift.min(minimum.z, b.min.z))
            maximum = Vector3(Swift.max(maximum.x, b.max.x), Swift.max(maximum.y, b.max.y), Swift.max(maximum.z, b.max.z))
        }
        return AxisAlignedBoundingBox(min: minimum, max: maximum)
    }

    private static func widestCentroidAxis(of entries: [BuildEntry], range: Range<Int>) -> Int {
        var minC = entries[range.lowerBound].centroid
        var maxC = minC
        for i in (range.lowerBound + 1) ..< range.upperBound {
            let c = entries[i].centroid
            minC = Vector3(Swift.min(minC.x, c.x), Swift.min(minC.y, c.y), Swift.min(minC.z, c.z))
            maxC = Vector3(Swift.max(maxC.x, c.x), Swift.max(maxC.y, c.y), Swift.max(maxC.z, c.z))
        }
        let extent = Vector3(maxC.x - minC.x, maxC.y - minC.y, maxC.z - minC.z)
        if extent.x >= extent.y && extent.x >= extent.z { return 0 }
        return extent.y >= extent.z ? 1 : 2
    }

    private static func component(_ v: Vector3, _ axis: Int) -> Float {
        switch axis {
        case 0: return v.x
        case 1: return v.y
        default: return v.z
        }
    }
}

import Foundation

/// A finite Float AABB expanded by one representable value where that expansion stays finite.
///
/// The bounds retain Float storage so callers can audit their exact bit patterns. At either finite
/// Float extreme the matching bound saturates at that extreme; it still contains the exact input.
public struct TriangleAABB: Sendable, Equatable {
    public let minimum: SIMD3<Float>
    public let maximum: SIMD3<Float>

    init(_ first: SIMD3<Float>, _ second: SIMD3<Float>, _ third: SIMD3<Float>) {
        minimum = SIMD3<Float>(
            Self.expandedMinimum(first.x, second.x, third.x),
            Self.expandedMinimum(first.y, second.y, third.y),
            Self.expandedMinimum(first.z, second.z, third.z)
        )
        maximum = SIMD3<Float>(
            Self.expandedMaximum(first.x, second.x, third.x),
            Self.expandedMaximum(first.y, second.y, third.y),
            Self.expandedMaximum(first.z, second.z, third.z)
        )
    }

    init(enclosing first: TriangleAABB, _ second: TriangleAABB) {
        minimum = SIMD3<Float>(
            min(first.minimum.x, second.minimum.x),
            min(first.minimum.y, second.minimum.y),
            min(first.minimum.z, second.minimum.z)
        )
        maximum = SIMD3<Float>(
            max(first.maximum.x, second.maximum.x),
            max(first.maximum.y, second.maximum.y),
            max(first.maximum.z, second.maximum.z)
        )
    }

    func overlaps(_ other: TriangleAABB) -> Bool {
        minimum.x <= other.maximum.x && other.minimum.x <= maximum.x
            && minimum.y <= other.maximum.y && other.minimum.y <= maximum.y
            && minimum.z <= other.maximum.z && other.minimum.z <= maximum.z
    }

    private static func expandedMinimum(_ first: Float, _ second: Float, _ third: Float) -> Float {
        let value = min(first, min(second, third))
        return value == -Float.greatestFiniteMagnitude ? value : value.nextDown
    }

    private static func expandedMaximum(_ first: Float, _ second: Float, _ third: Float) -> Float {
        let value = max(first, max(second, third))
        return value == Float.greatestFiniteMagnitude ? value : value.nextUp
    }
}

/// One validated triangle in original index-buffer order.
public struct IndexedSurfaceTriangle: Sendable, Equatable {
    /// Stable ordinal from the caller's index buffer.
    public let ordinal: Int
    /// Three render-vertex indices in caller-provided winding order.
    public let renderVertexIndices: SIMD3<Int>
    /// Source IDs corresponding to ``renderVertexIndices`` in the same order.
    public let sourceVertexIDs: SIMD3<Int>
    /// Outward-expanded finite Float bounds for the three positions.
    public let aabb: TriangleAABB

    init(
        ordinal: Int,
        renderVertexIndices: SIMD3<Int>,
        sourceVertexIDs: SIMD3<Int>,
        aabb: TriangleAABB
    ) {
        self.ordinal = ordinal
        self.renderVertexIndices = renderVertexIndices
        self.sourceVertexIDs = sourceVertexIDs
        self.aabb = aabb
    }
}

/// Immutable indexed triangle input with explicit render-to-source vertex provenance.
///
/// Positions, index order, winding, source-ID order, and Float bits are preserved exactly. An empty
/// surface is valid when positions, mapping, and indices are empty; its source domain may be zero or
/// any positive count. A nonempty render vertex array cannot use a zero-sized source domain because
/// every render vertex must carry an in-range source ID.
public struct IndexedTriangleSurface: Sendable, Equatable {
    public let positions: [SIMD3<Float>]
    public let triangleVertexIndices: [Int]
    public let renderVertexSourceIDs: [Int]
    public let sourceVertexCount: Int
    public let triangles: [IndexedSurfaceTriangle]

    public var triangleCount: Int { triangles.count }
    public var isEmpty: Bool { triangles.isEmpty }

    public init(
        positions: [SIMD3<Float>],
        triangleVertexIndices: [Int],
        renderVertexSourceIDs: [Int],
        sourceVertexCount: Int
    ) throws {
        guard sourceVertexCount >= 0 else {
            throw IndexedTriangleSurfaceError.invalidSourceVertexCount(sourceVertexCount)
        }
        guard renderVertexSourceIDs.count == positions.count else {
            throw IndexedTriangleSurfaceError.sourceMappingCountMismatch(
                renderVertexCount: positions.count,
                mappingCount: renderVertexSourceIDs.count
            )
        }
        for (renderVertexIndex, position) in positions.enumerated() {
            for componentIndex in 0..<3 where !position[componentIndex].isFinite {
                throw IndexedTriangleSurfaceError.nonFinitePosition(
                    renderVertexIndex: renderVertexIndex,
                    componentIndex: componentIndex
                )
            }
        }
        for (renderVertexIndex, sourceVertexID) in renderVertexSourceIDs.enumerated() {
            guard sourceVertexID >= 0, sourceVertexID < sourceVertexCount else {
                throw IndexedTriangleSurfaceError.sourceVertexIDOutOfRange(
                    renderVertexIndex: renderVertexIndex,
                    sourceVertexID: sourceVertexID,
                    sourceVertexCount: sourceVertexCount
                )
            }
        }
        guard triangleVertexIndices.count.isMultiple(of: 3) else {
            throw IndexedTriangleSurfaceError.triangleIndexCountNotMultipleOfThree(
                triangleVertexIndices.count
            )
        }

        var validatedTriangles: [IndexedSurfaceTriangle] = []
        validatedTriangles.reserveCapacity(triangleVertexIndices.count / 3)
        for offset in stride(from: 0, to: triangleVertexIndices.count, by: 3) {
            let ordinal = offset / 3
            let renderIDs = SIMD3<Int>(
                triangleVertexIndices[offset],
                triangleVertexIndices[offset + 1],
                triangleVertexIndices[offset + 2]
            )
            for corner in 0..<3 {
                let renderVertexIndex = renderIDs[corner]
                guard renderVertexIndex >= 0, renderVertexIndex < positions.count else {
                    throw IndexedTriangleSurfaceError.renderVertexIndexOutOfRange(
                        triangleOrdinal: ordinal,
                        corner: corner,
                        renderVertexIndex: renderVertexIndex,
                        renderVertexCount: positions.count
                    )
                }
            }
            if let repeated = Self.repeatedID(in: renderIDs) {
                throw IndexedTriangleSurfaceError.repeatedRenderVertexIndex(
                    triangleOrdinal: ordinal,
                    renderVertexIndex: repeated
                )
            }

            let sourceIDs = SIMD3<Int>(
                renderVertexSourceIDs[renderIDs.x],
                renderVertexSourceIDs[renderIDs.y],
                renderVertexSourceIDs[renderIDs.z]
            )
            if let repeated = Self.repeatedID(in: sourceIDs) {
                throw IndexedTriangleSurfaceError.repeatedSourceVertexID(
                    triangleOrdinal: ordinal,
                    sourceVertexID: repeated
                )
            }
            validatedTriangles.append(IndexedSurfaceTriangle(
                ordinal: ordinal,
                renderVertexIndices: renderIDs,
                sourceVertexIDs: sourceIDs,
                aabb: TriangleAABB(
                    positions[renderIDs.x],
                    positions[renderIDs.y],
                    positions[renderIDs.z]
                )
            ))
        }

        self.positions = positions
        self.triangleVertexIndices = triangleVertexIndices
        self.renderVertexSourceIDs = renderVertexSourceIDs
        self.sourceVertexCount = sourceVertexCount
        triangles = validatedTriangles
    }

    private static func repeatedID(in values: SIMD3<Int>) -> Int? {
        if values.x == values.y || values.x == values.z { return values.x }
        if values.y == values.z { return values.y }
        return nil
    }
}

/// Typed validation failures for ``IndexedTriangleSurface``.
public enum IndexedTriangleSurfaceError: LocalizedError, Sendable, Equatable {
    case invalidSourceVertexCount(Int)
    case sourceMappingCountMismatch(renderVertexCount: Int, mappingCount: Int)
    case nonFinitePosition(renderVertexIndex: Int, componentIndex: Int)
    case triangleIndexCountNotMultipleOfThree(Int)
    case renderVertexIndexOutOfRange(
        triangleOrdinal: Int,
        corner: Int,
        renderVertexIndex: Int,
        renderVertexCount: Int
    )
    case sourceVertexIDOutOfRange(
        renderVertexIndex: Int,
        sourceVertexID: Int,
        sourceVertexCount: Int
    )
    case repeatedRenderVertexIndex(triangleOrdinal: Int, renderVertexIndex: Int)
    case repeatedSourceVertexID(triangleOrdinal: Int, sourceVertexID: Int)

    public var errorDescription: String? {
        switch self {
        case .invalidSourceVertexCount(let count):
            return "Source vertex count must be nonnegative, found \(count)"
        case let .sourceMappingCountMismatch(renderVertexCount, mappingCount):
            return "Source mapping has \(mappingCount) IDs for \(renderVertexCount) render vertices"
        case let .nonFinitePosition(renderVertexIndex, componentIndex):
            return "Render vertex \(renderVertexIndex) has a nonfinite position component \(componentIndex)"
        case .triangleIndexCountNotMultipleOfThree(let count):
            return "Triangle index count must be a multiple of three, found \(count)"
        case let .renderVertexIndexOutOfRange(
            triangleOrdinal,
            corner,
            renderVertexIndex,
            renderVertexCount
        ):
            return "Triangle \(triangleOrdinal) corner \(corner) references render vertex \(renderVertexIndex) outside 0..<\(renderVertexCount)"
        case let .sourceVertexIDOutOfRange(renderVertexIndex, sourceVertexID, sourceVertexCount):
            return "Render vertex \(renderVertexIndex) maps to source vertex \(sourceVertexID) outside 0..<\(sourceVertexCount)"
        case let .repeatedRenderVertexIndex(triangleOrdinal, renderVertexIndex):
            return "Triangle \(triangleOrdinal) repeats render vertex \(renderVertexIndex)"
        case let .repeatedSourceVertexID(triangleOrdinal, sourceVertexID):
            return "Triangle \(triangleOrdinal) repeats source vertex \(sourceVertexID)"
        }
    }
}

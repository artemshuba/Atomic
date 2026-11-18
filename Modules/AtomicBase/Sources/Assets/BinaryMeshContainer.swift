import Foundation

/// Versioned little-endian binary container for `.amesh` geometry: a fixed header (magic, format
/// version, counts, an explicit vertex-layout descriptor, and bounds) followed by a raw vertex blob
/// and a raw index blob that can be uploaded to a `MTLBuffer` without per-vertex decoding.
///
/// This is the performance form of `.amesh`; the JSON `.amesh` document remains the
/// debug/interchange form. A binary file is identified by its magic (``BinaryMeshContainer/magic``),
/// so it shares the `.amesh` extension and existing scene references transparently — see
/// ``AtomicMeshAssetLoader`` for how the extension
/// and the magic bytes select the format.
///
/// The header records the vertex stride and every attribute's semantic/format/offset explicitly
/// rather than trusting `MemoryLayout<Vertex>`; loading verifies that descriptor against the current
/// ``Vertex`` layout and rejects a mismatch (the vertex layout is an unguaranteed ABI
/// assumption). Bumping ``Vertex`` therefore fails a wrong-layout file loudly instead of corrupting
/// draws. Files of the 52-byte layout written before vertices carried a tangent
/// (``legacyVertexLayout``) still load, with ``VertexTangent/none`` tangents.
///
/// - Important: All multi-byte fields are little-endian. The format is designed to grow: the header
///   ends with a `vertexBlobOffset` field so new fixed-header fields can be appended within the same
///   ``BinaryMeshContainer/formatVersion`` as long as the blob offset is honored; a change that is
///   not backward compatible bumps the version.
public enum BinaryMeshContainer {
    /// 8-byte file magic identifying a binary `.amesh` container.
    public static let magic: [UInt8] = Array("AMESHBIN".utf8)

    /// Current container format version. Bumped only on a backward-incompatible header change.
    public static let formatVersion: UInt32 = 1

    /// The identity (semantic, scalar format, byte width) of one vertex attribute, as recorded in
    /// the header so the reader can validate the on-disk layout against the runtime ``Vertex``.
    public struct AttributeDescriptor: Equatable, Sendable {
        /// A vertex attribute's role, matching a ``Vertex`` field.
        public enum Semantic: UInt32, Sendable {
            case position = 0
            case color = 1
            case normal = 2
            case uv = 3
            case uv1 = 4
            case tangent = 5
        }

        /// A scalar attribute format: packed 32-bit float vectors, and the tangent's packed
        /// `int1010102Normalized`. The enum leaves room for half/compressed formats without a version
        /// bump.
        public enum Format: UInt32, Sendable {
            case float2 = 0
            case float3 = 1
            /// Three 10-bit and one 2-bit signed normalized values in one 32-bit word (``VertexTangent``).
            case int1010102 = 2

            /// Byte width of one attribute of this format.
            public var byteWidth: Int {
                switch self {
                case .float2: return 8
                case .float3: return 12
                case .int1010102: return 4
                }
            }
        }

        /// The attribute's role.
        public var semantic: Semantic
        /// The attribute's scalar format.
        public var format: Format
        /// Byte offset of the attribute within one vertex.
        public var offset: UInt32

        /// Creates an attribute descriptor.
        public init(semantic: Semantic, format: Format, offset: UInt32) {
            self.semantic = semantic
            self.format = format
            self.offset = offset
        }
    }

    /// The on-disk vertex layout for the current ``Vertex`` struct: stride 56 with position/color/
    /// normal as `float3`, uv/uv1 as `float2` and the packed tangent, matching
    /// `VertexLayoutGuardTests`.
    ///
    /// - Important: This mirrors the layout the guard test pins. If ``Vertex`` changes, the guard
    ///   test fails first; update this descriptor with it. The header records the layout, so old
    ///   files are recognised by it: read them as ``legacyVertexLayout`` is, or reject them, but never
    ///   misread them.
    public static let currentVertexLayout: [AttributeDescriptor] = [
        AttributeDescriptor(semantic: .position, format: .float3, offset: 0),
        AttributeDescriptor(semantic: .color, format: .float3, offset: 12),
        AttributeDescriptor(semantic: .normal, format: .float3, offset: 24),
        AttributeDescriptor(semantic: .uv, format: .float2, offset: 36),
        AttributeDescriptor(semantic: .uv1, format: .float2, offset: 44),
        AttributeDescriptor(semantic: .tangent, format: .int1010102, offset: 52)
    ]

    /// Byte stride of one vertex in the current layout.
    public static let currentVertexStride: UInt32 = 56

    /// The layout before vertices carried a tangent: the current one without its last attribute, at
    /// stride 52. Files in it load with ``VertexTangent/none`` tangents.
    public static let legacyVertexLayout = Array(currentVertexLayout.dropLast())

    /// Byte stride of one vertex in ``legacyVertexLayout``.
    public static let legacyVertexStride: UInt32 = 52

    /// Errors thrown while reading a binary mesh container.
    public enum ReadError: Error, Equatable, Sendable {
        /// The data is shorter than a valid header, or a blob extends past the end of the data.
        case truncated
        /// The leading bytes are not the binary-mesh magic (the caller should try the JSON path).
        case notBinaryMesh
        /// The `formatVersion` field is newer/older than this build supports.
        case unsupportedVersion(UInt32)
        /// The header's vertex-layout descriptor does not match the current ``Vertex`` layout.
        case incompatibleVertexLayout(reason: String)
        /// A header count/offset field is inconsistent (e.g. blob offset before the header end).
        case malformedHeader(reason: String)
        /// An index references a vertex outside `[0, vertexCount)`.
        case indexOutOfBounds(index: UInt32, vertexCount: Int)
    }

    // MARK: - Header geometry

    // Fixed-field portion of the header, in bytes: magic(8) + version(4) + flags(4) + id(16)
    // + vertexCount(4) + indexCount(4) + attributeCount(4) + vertexStride(4) + bounds(24)
    // + vertexBlobOffset(4).
    private static let fixedHeaderSize = 8 + 4 + 4 + 16 + 4 + 4 + 4 + 4 + 24 + 4
    // Each attribute descriptor: semantic(4) + format(4) + offset(4).
    private static let attributeDescriptorSize = 12

    /// Detects whether `data` begins with the binary-mesh magic. Cheap enough to call before every
    /// load to route between the binary and JSON paths.
    public static func hasBinaryMagic(_ data: Data) -> Bool {
        guard data.count >= magic.count else { return false }
        return data.prefix(magic.count).elementsEqual(magic)
    }
}

// MARK: - Writing

public extension BinaryMeshContainer {
    /// Encodes a mesh into a binary `.amesh` container.
    ///
    /// The result is `hasBinaryMagic`-detectable and round-trips through ``decode(_:)`` /
    /// ``AtomicMeshAssetLoader`` to an equal ``MeshAsset`` (all vertex fields, indices, and the
    /// recomputed bounds). Bounds are stored for header consumers; the loader recomputes geometry
    /// from the vertex blob, so the stored bounds are advisory metadata, not a trust boundary.
    ///
    /// - Parameters:
    ///   - vertices: Vertices to serialize, in the current ``Vertex`` layout.
    ///   - indices: Triangle indices; each must be `< vertices.count`.
    ///   - id: Stable mesh identity persisted in the header.
    /// - Returns: Little-endian container bytes.
    /// - Performance: One contiguous vertex `memcpy` plus one index copy; no per-vertex allocation.
    static func encode(vertices: [Vertex], indices: [UInt32], id: UUID) -> Data {
        let bounds = AxisAlignedBoundingBox.enclosing(vertices: vertices)
        let minCorner = bounds?.min ?? .zero
        let maxCorner = bounds?.max ?? .zero

        var data = Data()
        data.reserveCapacity(
            fixedHeaderSize
                + currentVertexLayout.count * attributeDescriptorSize
                + vertices.count * Int(currentVertexStride)
                + indices.count * MemoryLayout<UInt32>.stride
        )

        data.append(contentsOf: magic)
        data.appendLittleEndian(formatVersion)
        data.appendLittleEndian(UInt32(0)) // flags (reserved)
        data.append(contentsOf: bytes(of: id))
        data.appendLittleEndian(UInt32(vertices.count))
        data.appendLittleEndian(UInt32(indices.count))
        data.appendLittleEndian(UInt32(currentVertexLayout.count))
        data.appendLittleEndian(currentVertexStride)
        data.appendLittleEndian(minCorner.x)
        data.appendLittleEndian(minCorner.y)
        data.appendLittleEndian(minCorner.z)
        data.appendLittleEndian(maxCorner.x)
        data.appendLittleEndian(maxCorner.y)
        data.appendLittleEndian(maxCorner.z)

        let vertexBlobOffset = fixedHeaderSize + currentVertexLayout.count * attributeDescriptorSize
        data.appendLittleEndian(UInt32(vertexBlobOffset))

        for attribute in currentVertexLayout {
            data.appendLittleEndian(attribute.semantic.rawValue)
            data.appendLittleEndian(attribute.format.rawValue)
            data.appendLittleEndian(attribute.offset)
        }

        vertices.withUnsafeBytes { data.append(contentsOf: $0) }
        indices.withUnsafeBytes { data.append(contentsOf: $0) }

        return data
    }

    private static func bytes(of id: UUID) -> [UInt8] {
        let u = id.uuid
        return [u.0, u.1, u.2, u.3, u.4, u.5, u.6, u.7, u.8, u.9, u.10, u.11, u.12, u.13, u.14, u.15]
    }
}

// MARK: - Reading

public extension BinaryMeshContainer {
    /// A decoded binary mesh: identity plus the vertex/index arrays ready for ``MeshAsset``.
    struct Decoded: Sendable {
        /// Persisted mesh identity from the header.
        public var id: UUID
        /// Vertices in the current ``Vertex`` layout.
        public var vertices: [Vertex]
        /// Triangle indices.
        public var indices: [UInt32]
    }

    /// Decodes a binary `.amesh` container.
    ///
    /// Reads the raw vertex and index blobs with a single load each (`withUnsafeBytes` into freshly
    /// sized arrays) — there is no per-vertex parse or allocation, which is the whole point of the
    /// format versus JSON. Validates the magic, version, vertex-layout descriptor, blob sizes, and
    /// index range, throwing a descriptive ``ReadError`` on any inconsistency (never a crash).
    ///
    /// - Parameter data: Container bytes as produced by ``encode(vertices:indices:id:)``.
    /// - Throws: ``ReadError`` (`.notBinaryMesh` if the magic is absent — callers fall back to JSON).
    /// - Performance: Two bulk copies; safe to call on large (≥1M-vertex) meshes off the JSON path.
    static func decode(_ data: Data) throws -> Decoded {
        guard hasBinaryMagic(data) else { throw ReadError.notBinaryMesh }
        guard data.count >= fixedHeaderSize else { throw ReadError.truncated }

        // Read the whole file into a contiguous [UInt8] once so cursor reads are plain index math,
        // independent of the source Data's slice base index.
        let raw = [UInt8](data)
        var cursor = magic.count

        let version = raw.readLittleEndian(UInt32.self, at: &cursor)
        guard version == formatVersion else { throw ReadError.unsupportedVersion(version) }

        _ = raw.readLittleEndian(UInt32.self, at: &cursor) // flags (reserved)

        let id = raw.readUUID(at: &cursor)
        let vertexCount = Int(raw.readLittleEndian(UInt32.self, at: &cursor))
        let indexCount = Int(raw.readLittleEndian(UInt32.self, at: &cursor))
        let attributeCount = Int(raw.readLittleEndian(UInt32.self, at: &cursor))
        let vertexStride = raw.readLittleEndian(UInt32.self, at: &cursor)
        // Bounds are advisory metadata; skip the 6 floats (loader recomputes from geometry).
        cursor += 24
        let vertexBlobOffset = Int(raw.readLittleEndian(UInt32.self, at: &cursor))

        let expectedAttributesEnd = fixedHeaderSize + attributeCount * attributeDescriptorSize
        guard vertexBlobOffset == expectedAttributesEnd else {
            throw ReadError.malformedHeader(
                reason: "vertexBlobOffset \(vertexBlobOffset) does not match header end \(expectedAttributesEnd)"
            )
        }
        guard raw.count >= expectedAttributesEnd else { throw ReadError.truncated }

        var attributes: [AttributeDescriptor] = []
        attributes.reserveCapacity(attributeCount)
        for _ in 0..<attributeCount {
            let semanticRaw = raw.readLittleEndian(UInt32.self, at: &cursor)
            let formatRaw = raw.readLittleEndian(UInt32.self, at: &cursor)
            let offset = raw.readLittleEndian(UInt32.self, at: &cursor)
            guard let semantic = AttributeDescriptor.Semantic(rawValue: semanticRaw),
                  let format = AttributeDescriptor.Format(rawValue: formatRaw) else {
                throw ReadError.incompatibleVertexLayout(
                    reason: "unknown attribute semantic/format (\(semanticRaw)/\(formatRaw))"
                )
            }
            attributes.append(AttributeDescriptor(semantic: semantic, format: format, offset: offset))
        }

        let isLegacy = try validateVertexLayout(stride: vertexStride, attributes: attributes)

        // Vertex blob.
        let vertexBlobLength = vertexCount * Int(vertexStride)
        let indexBlobStart = vertexBlobOffset + vertexBlobLength
        let indexBlobLength = indexCount * MemoryLayout<UInt32>.stride
        guard raw.count >= indexBlobStart + indexBlobLength else { throw ReadError.truncated }

        let vertices = raw.withUnsafeBytes { rawBuffer -> [Vertex] in
            let base = rawBuffer.baseAddress!.advanced(by: vertexBlobOffset)
            return [Vertex](unsafeUninitializedCapacity: vertexCount) { buffer, initialized in
                if isLegacy {
                    widenLegacyVertices(from: base, count: vertexCount, into: buffer.baseAddress!)
                } else if vertexCount > 0 {
                    memcpy(buffer.baseAddress!, base, vertexBlobLength)
                }
                initialized = vertexCount
            }
        }

        let indices = raw.withUnsafeBytes { rawBuffer -> [UInt32] in
            let base = rawBuffer.baseAddress!.advanced(by: indexBlobStart)
            return [UInt32](unsafeUninitializedCapacity: indexCount) { buffer, initialized in
                if indexCount > 0 {
                    memcpy(buffer.baseAddress!, base, indexBlobLength)
                }
                initialized = indexCount
            }
        }

        for index in indices where Int(index) >= vertexCount {
            throw ReadError.indexOutOfBounds(index: index, vertexCount: vertexCount)
        }

        return Decoded(id: id, vertices: vertices, indices: indices)
    }

    /// Checks the header's layout and returns whether it is ``legacyVertexLayout``.
    private static func validateVertexLayout(stride: UInt32, attributes: [AttributeDescriptor]) throws -> Bool {
        if stride == legacyVertexStride, attributes == legacyVertexLayout {
            return true
        }
        guard stride == currentVertexStride else {
            throw ReadError.incompatibleVertexLayout(
                reason: "vertex stride \(stride) != current \(currentVertexStride)"
            )
        }
        guard attributes == currentVertexLayout else {
            throw ReadError.incompatibleVertexLayout(
                reason: "attribute layout does not match the current Vertex layout"
            )
        }

        return false
    }

    /// Copies 52-byte vertices into the current layout, each with no tangent.
    private static func widenLegacyVertices(from source: UnsafeRawPointer, count: Int,
                                            into destination: UnsafeMutablePointer<Vertex>) {
        let legacyStride = Int(legacyVertexStride)
        for index in 0..<count {
            let vertex = destination + index
            vertex.initialize(to: Vertex(position: .zero, color: .zero))
            memcpy(UnsafeMutableRawPointer(vertex), source + index * legacyStride, legacyStride)
        }
    }
}

// MARK: - Little-endian byte helpers

private extension Data {
    mutating func appendLittleEndian(_ value: UInt32) {
        var le = value.littleEndian
        Swift.withUnsafeBytes(of: &le) { append(contentsOf: $0) }
    }

    mutating func appendLittleEndian(_ value: Float) {
        appendLittleEndian(value.bitPattern)
    }
}

private extension Array where Element == UInt8 {
    func readLittleEndian(_ type: UInt32.Type, at cursor: inout Int) -> UInt32 {
        let value = UInt32(self[cursor])
            | (UInt32(self[cursor + 1]) << 8)
            | (UInt32(self[cursor + 2]) << 16)
            | (UInt32(self[cursor + 3]) << 24)
        cursor += 4
        return value
    }

    func readUUID(at cursor: inout Int) -> UUID {
        let uuid = UUID(uuid: (
            self[cursor], self[cursor + 1], self[cursor + 2], self[cursor + 3],
            self[cursor + 4], self[cursor + 5], self[cursor + 6], self[cursor + 7],
            self[cursor + 8], self[cursor + 9], self[cursor + 10], self[cursor + 11],
            self[cursor + 12], self[cursor + 13], self[cursor + 14], self[cursor + 15]
        ))
        cursor += 16
        return uuid
    }
}

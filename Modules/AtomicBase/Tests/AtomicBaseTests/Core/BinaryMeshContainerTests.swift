import MetalKit
import XCTest
@testable import AtomicBase

/// Round-trip, corruption, and scale coverage for the binary `.amesh` container.
final class BinaryMeshContainerTests: XCTestCase {

    // MARK: - Fixtures

    private func goldenVertices() -> [Vertex] {
        [
            Vertex(
                position: Vector3(0, 1, 0),
                color: Vector3(1, 0, 0),
                normal: Vector3(0, 0, 1),
                uv: Vector2(0.5, 1),
                uv1: Vector2(0.25, 0.75),
                tangent: VertexTangent(Vector3(1, 0, 0))
            ),
            Vertex(
                position: Vector3(-1, -1, 0),
                color: Vector3(0, 1, 0),
                normal: Vector3(0, 1, 0),
                uv: Vector2(0, 0),
                uv1: Vector2(0.1, 0.2),
                tangent: VertexTangent(Vector3(0, 0, 1), bitangentSign: -1)
            ),
            Vertex(
                position: Vector3(1, -1, 0),
                color: Vector3(0, 0, 1),
                normal: Vector3(1, 0, 0),
                uv: Vector2(1, 0),
                uv1: .zero
            )
        ]
    }

    // MARK: - Round-trip

    func testEncodeDecodeRoundTripPreservesEveryField() throws {
        let id = UUID()
        let vertices = goldenVertices()
        let indices: [UInt32] = [0, 1, 2]

        let data = BinaryMeshContainer.encode(vertices: vertices, indices: indices, id: id)
        XCTAssertTrue(BinaryMeshContainer.hasBinaryMagic(data))

        let decoded = try BinaryMeshContainer.decode(data)
        XCTAssertEqual(decoded.id, id)
        XCTAssertEqual(decoded.indices, indices)
        XCTAssertEqual(decoded.vertices, vertices, "every vertex field must survive the round-trip")
    }

    /// JSON `.amesh` → model → binary → model equality.
    func testJSONModelBinaryModelEquality() throws {
        let jsonModel = MeshAsset(id: UUID(), vertices: goldenVertices(), indices: [0, 1, 2])

        let binary = jsonModel.encodedAsBinaryContainer()
        let decoded = try BinaryMeshContainer.decode(binary)

        XCTAssertEqual(decoded.id, jsonModel.id)
        XCTAssertEqual(decoded.vertices, jsonModel.vertices)
        XCTAssertEqual(decoded.indices, jsonModel.indices)
    }

    func testBoundsAreStoredInHeader() throws {
        // The stored bounds are advisory metadata; assert they match the enclosing box so header
        // consumers get correct values even though the loader recomputes from geometry.
        let vertices = goldenVertices()
        let data = BinaryMeshContainer.encode(vertices: vertices, indices: [0, 1, 2], id: UUID())
        let expected = try XCTUnwrap(AxisAlignedBoundingBox.enclosing(vertices: vertices))

        let stored = try readStoredBounds(data)
        XCTAssertEqual(stored.min, expected.min)
        XCTAssertEqual(stored.max, expected.max)
    }

    func testEmptyMeshRoundTrips() throws {
        let data = BinaryMeshContainer.encode(vertices: [], indices: [], id: UUID())
        let decoded = try BinaryMeshContainer.decode(data)
        XCTAssertTrue(decoded.vertices.isEmpty)
        XCTAssertTrue(decoded.indices.isEmpty)
    }

    // MARK: - Corruption / validation

    func testNonBinaryDataReportsNotBinaryMesh() {
        let json = Data(#"{"vertices":[]}"#.utf8)
        XCTAssertFalse(BinaryMeshContainer.hasBinaryMagic(json))
        XCTAssertThrowsError(try BinaryMeshContainer.decode(json)) { error in
            XCTAssertEqual(error as? BinaryMeshContainer.ReadError, .notBinaryMesh)
        }
    }

    func testTruncatedHeaderFails() {
        let data = BinaryMeshContainer.encode(vertices: goldenVertices(), indices: [0, 1, 2], id: UUID())
        let truncated = data.prefix(12) // magic + version only
        XCTAssertThrowsError(try BinaryMeshContainer.decode(truncated)) { error in
            XCTAssertEqual(error as? BinaryMeshContainer.ReadError, .truncated)
        }
    }

    func testTruncatedBodyFails() {
        let data = BinaryMeshContainer.encode(vertices: goldenVertices(), indices: [0, 1, 2], id: UUID())
        // Drop the last few bytes of the index blob so the body no longer covers the declared counts.
        let truncated = data.prefix(data.count - 4)
        XCTAssertThrowsError(try BinaryMeshContainer.decode(truncated)) { error in
            XCTAssertEqual(error as? BinaryMeshContainer.ReadError, .truncated)
        }
    }

    func testWrongVersionFails() throws {
        var data = BinaryMeshContainer.encode(vertices: goldenVertices(), indices: [0, 1, 2], id: UUID())
        // Overwrite the version field (little-endian u32 at offset 8) with 999.
        overwriteLittleEndian(&data, at: 8, value: 999)
        XCTAssertThrowsError(try BinaryMeshContainer.decode(data)) { error in
            XCTAssertEqual(error as? BinaryMeshContainer.ReadError, .unsupportedVersion(999))
        }
    }

    func testWrongVertexStrideFails() throws {
        var data = BinaryMeshContainer.encode(vertices: goldenVertices(), indices: [0, 1, 2], id: UUID())
        // vertexStride is the fixed-header field after magic(8)+version(4)+flags(4)+id(16)
        // +vertexCount(4)+indexCount(4)+attributeCount(4) = offset 44.
        overwriteLittleEndian(&data, at: 44, value: 64)
        XCTAssertThrowsError(try BinaryMeshContainer.decode(data)) { error in
            guard case .incompatibleVertexLayout = (error as? BinaryMeshContainer.ReadError) else {
                return XCTFail("Expected incompatibleVertexLayout, got \(error)")
            }
        }
    }

    func testCorruptAttributeSemanticFails() throws {
        var data = BinaryMeshContainer.encode(vertices: goldenVertices(), indices: [0, 1, 2], id: UUID())
        // First attribute descriptor's semantic sits right after the fixed header (offset 76),
        // fixedHeaderSize = 8+4+4+16+4+4+4+4+24+4 = 76. Set it to an unknown value.
        overwriteLittleEndian(&data, at: 76, value: 99)
        XCTAssertThrowsError(try BinaryMeshContainer.decode(data)) { error in
            guard case .incompatibleVertexLayout = (error as? BinaryMeshContainer.ReadError) else {
                return XCTFail("Expected incompatibleVertexLayout, got \(error)")
            }
        }
    }

    func testIndexOutOfBoundsFails() throws {
        var vertices = goldenVertices()
        vertices.removeLast() // now 2 vertices
        let data = BinaryMeshContainer.encode(vertices: vertices, indices: [0, 1, 5], id: UUID())
        XCTAssertThrowsError(try BinaryMeshContainer.decode(data)) { error in
            XCTAssertEqual(
                error as? BinaryMeshContainer.ReadError,
                .indexOutOfBounds(index: 5, vertexCount: 2)
            )
        }
    }

    // MARK: - The 52-byte layout before tangents

    /// A file written before vertices carried a tangent still loads, every other field intact and the
    /// tangent `.none`.
    func testLegacyFileWithoutTangentsLoads() throws {
        let id = UUID()
        let vertices = goldenVertices()
        let legacy = legacyContainer(BinaryMeshContainer.encode(vertices: vertices, indices: [0, 1, 2], id: id),
                                     vertexCount: vertices.count)

        let decoded = try BinaryMeshContainer.decode(legacy)
        var expected = vertices
        for index in expected.indices { expected[index].tangent = .none }
        XCTAssertEqual(decoded.id, id)
        XCTAssertEqual(decoded.indices, [0, 1, 2])
        XCTAssertEqual(decoded.vertices, expected)
    }

    // MARK: - Large mesh (no per-vertex hot path)

    func testLargeSyntheticMeshRoundTrips() throws {
        let vertexCount = 1_000_000
        var vertices = [Vertex]()
        vertices.reserveCapacity(vertexCount)
        for i in 0..<vertexCount {
            let f = Float(i)
            vertices.append(
                Vertex(
                    position: Vector3(f, f * 0.5, f * 0.25),
                    color: Vector3(0.1, 0.2, 0.3),
                    normal: Vector3(0, 1, 0),
                    uv: Vector2(f.truncatingRemainder(dividingBy: 1), 0),
                    uv1: .zero
                )
            )
        }
        // A degenerate index buffer referencing the extremes exercises range validation at scale.
        let indices: [UInt32] = [0, UInt32(vertexCount - 1), UInt32(vertexCount / 2)]
        let id = UUID()

        let encodeStart = Date()
        let data = BinaryMeshContainer.encode(vertices: vertices, indices: indices, id: id)
        let encodeSeconds = Date().timeIntervalSince(encodeStart)

        // Expected size: header + attribute table + raw blobs (proves it is not a JSON expansion).
        let headerAndAttributes = 76 + 6 * 12
        let expectedSize = headerAndAttributes
            + vertexCount * 56
            + indices.count * MemoryLayout<UInt32>.stride
        XCTAssertEqual(data.count, expectedSize)

        let decodeStart = Date()
        let decoded = try BinaryMeshContainer.decode(data)
        let decodeSeconds = Date().timeIntervalSince(decodeStart)

        XCTAssertEqual(decoded.id, id)
        XCTAssertEqual(decoded.vertices.count, vertexCount)
        XCTAssertEqual(decoded.indices, indices)
        // Spot-check a few vertices rather than comparing a million (correctness of the bulk copy).
        XCTAssertEqual(decoded.vertices[0], vertices[0])
        XCTAssertEqual(decoded.vertices[vertexCount / 2], vertices[vertexCount / 2])
        XCTAssertEqual(decoded.vertices[vertexCount - 1], vertices[vertexCount - 1])

        // Informational only — no wall-clock assertion (per the task).
        print("[BinaryMeshContainer] 1M-vertex encode \(encodeSeconds)s, decode \(decodeSeconds)s")
    }

    // MARK: - Through the public loader (transparent JSON vs binary)

    @MainActor
    func testLoaderReadsBinaryFileTransparently() async throws {
        let id = UUID()
        let vertices = goldenVertices()
        let data = BinaryMeshContainer.encode(vertices: vertices, indices: [0, 1, 2], id: id)

        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString, isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let url = directory.appendingPathComponent("binary.amesh")
        try data.write(to: url)

        let registry = AssetRegistry()
        registry.register(AtomicMeshAssetLoader())
        let context = AssetLoadingContext(registry: registry)

        let asset = try await registry.load(AssetLoadRequest(url: url, requestedKind: .mesh), context: context)
        guard case .mesh(let mesh) = asset else {
            return XCTFail("Expected mesh asset")
        }
        XCTAssertEqual(mesh.id, id)
        XCTAssertEqual(mesh.vertices, vertices)
        XCTAssertEqual(mesh.indices, [0, 1, 2])
    }

    // MARK: - Byte helpers

    /// Rewrites a current container into the 52-byte layout: five attributes, and each vertex without
    /// its last four bytes (the tangent).
    private func legacyContainer(_ current: Data, vertexCount: Int) -> Data {
        let raw = [UInt8](current)
        let attributesStart = 76
        let attributeSize = 12
        let currentStride = 56
        let legacyStride = 52
        let blobStart = attributesStart + 6 * attributeSize

        var data = Data(raw[0..<attributesStart])
        overwriteLittleEndian(&data, at: 40, value: 5) // attribute count
        overwriteLittleEndian(&data, at: 44, value: UInt32(legacyStride))
        overwriteLittleEndian(&data, at: 72, value: UInt32(attributesStart + 5 * attributeSize)) // vertex blob offset
        data.append(contentsOf: raw[attributesStart..<(attributesStart + 5 * attributeSize)])
        for vertex in 0..<vertexCount {
            let start = blobStart + vertex * currentStride
            data.append(contentsOf: raw[start..<(start + legacyStride)])
        }
        data.append(contentsOf: raw[(blobStart + vertexCount * currentStride)...])
        return data
    }

    private func overwriteLittleEndian(_ data: inout Data, at offset: Int, value: UInt32) {
        let start = data.startIndex + offset
        data[start] = UInt8(value & 0xff)
        data[start + 1] = UInt8((value >> 8) & 0xff)
        data[start + 2] = UInt8((value >> 16) & 0xff)
        data[start + 3] = UInt8((value >> 24) & 0xff)
    }

    private func readStoredBounds(_ data: Data) throws -> (min: Vector3, max: Vector3) {
        // Bounds start after magic(8)+version(4)+flags(4)+id(16)+vertexCount(4)+indexCount(4)
        // +attributeCount(4)+vertexStride(4) = offset 48.
        let raw = [UInt8](data)
        func float(at offset: Int) -> Float {
            let bits = UInt32(raw[offset])
                | (UInt32(raw[offset + 1]) << 8)
                | (UInt32(raw[offset + 2]) << 16)
                | (UInt32(raw[offset + 3]) << 24)
            return Float(bitPattern: bits)
        }
        let base = 48
        return (
            Vector3(float(at: base), float(at: base + 4), float(at: base + 8)),
            Vector3(float(at: base + 12), float(at: base + 16), float(at: base + 20))
        )
    }
}

@MainActor
private final class BinaryMeshLoaderStubRenderer: Renderer {
    let device: MTLDevice
    var isWireframeModeEnabled = false

    init?() {
        guard let device = MTLCreateSystemDefaultDevice() else { return nil }
        self.device = device
    }

    func attachTo(view: MTKView) throws {}
    func updateDrawableSize(to size: CGSize) {}
    func render(scene: Scene) {}
}

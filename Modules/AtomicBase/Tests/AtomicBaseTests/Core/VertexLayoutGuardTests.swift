import XCTest
@testable import AtomicBase

/// Guards the ABI assumption between the Swift `Vertex` struct and the Metal vertex descriptor.
///
/// `MetalPipelineFactory.makeVertexDescriptor()` hardcodes attribute offsets 0/12/24/36/44/52 and
/// stride 56, and `MetalResourceCache` uploads `[Vertex]` arrays directly with
/// `MemoryLayout<Vertex>.stride`. Swift does not guarantee the layout of a non-`@frozen` struct,
/// so any field reorder, addition, or type change in `Vertex` would silently corrupt every draw.
/// This test turns that silent corruption into a compile-adjacent failure: if it trips, update
/// `Vertex`, the vertex descriptor, and the `.metal` shader inputs together.
final class VertexLayoutGuardTests: XCTestCase {
    func testVertexLayoutMatchesMetalVertexDescriptor() {
        XCTAssertEqual(MemoryLayout<Vertex>.stride, 56, "Vertex stride must match the Metal vertex descriptor layout stride")
        XCTAssertEqual(MemoryLayout<Vertex>.size, 56, "Vertex must stay packed: size and stride must both be 56")

        XCTAssertEqual(MemoryLayout<Vertex>.offset(of: \Vertex.position), 0)
        XCTAssertEqual(MemoryLayout<Vertex>.offset(of: \Vertex.color), 12)
        XCTAssertEqual(MemoryLayout<Vertex>.offset(of: \Vertex.normal), 24)
        XCTAssertEqual(MemoryLayout<Vertex>.offset(of: \Vertex.uv), 36)
        XCTAssertEqual(MemoryLayout<Vertex>.offset(of: \Vertex.uv1), 44)
        XCTAssertEqual(MemoryLayout<Vertex>.offset(of: \Vertex.tangent), 52)
    }

    func testVertexComponentTypesMatchDescriptorFormats() {
        // The descriptor uses .float3/.float3/.float3/.float2/.float2/.int1010102Normalized; the
        // backing Swift types must stay aggregates of matching width.
        XCTAssertEqual(MemoryLayout<Vector3>.stride, 12, "Vector3 must remain three packed Floats (matches MTLVertexFormat.float3)")
        XCTAssertEqual(MemoryLayout<Vector2>.stride, 8, "Vector2 must remain two packed Floats (matches MTLVertexFormat.float2)")
        XCTAssertEqual(MemoryLayout<VertexTangent>.stride, 4, "VertexTangent must remain one packed 32-bit word")
    }
}

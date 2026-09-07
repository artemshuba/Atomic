import AtomicBase
import XCTest
@testable import AtomicWorkload

final class PlanetaryAssetsTests: XCTestCase {
    func testGeneratedContentAndEncodingAreDeterministic() {
        let first = PlanetaryAssets.generate(testWidth: 64)
        let second = PlanetaryAssets.generate(testWidth: 64)
        XCTAssertEqual(first.hashes, second.hashes)
        XCTAssertEqual(Set(first.hashes.values).count, 4)
        XCTAssertEqual(first.albedo.width, 64)
        XCTAssertEqual(first.albedo.height, 32)
        XCTAssertEqual(first.albedo.pixelFormat, .rgba8Unorm)
        XCTAssertEqual(first.surface.pixelFormat, .rgba16Float)
        XCTAssertEqual(first.backdrop.pixelFormat, .rgba16Float)
        XCTAssertEqual(first.surface.bytes.count, 64 * 32 * 8)
        XCTAssertTrue(first.surface.hasValidStorage)
        XCTAssertTrue(first.emission.hasValidStorage)
    }
}

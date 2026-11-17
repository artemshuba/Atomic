//
//  ImpostorTests.swift
//  AtomicBaseTests
//
//  `MetalRenderer.renderImpostor`: a model's albedo from several sides in one atlas, with coverage
//  from rendering over black and over white, on crossed cards.
//
import XCTest
@testable import AtomicBase

@MainActor
final class ImpostorTests: XCTestCase {
    private func pixels(_ reference: TextureReference?) throws -> TextureAsset {
        guard case .generated(let asset)? = reference?.source else {
            XCTFail("expected generated pixels")
            throw XCTSkip("no pixels")
        }
        return asset
    }

    func testImpostorShowsTheModelFromEachSideWithItsCoverage() async throws {
        let renderer = try MetalRenderer()
        // A red block, half as wide as it is tall, standing on the origin.
        let block = Primitives.cube(size: 1)
        let tall = Mesh(vertices: block.vertices.map { vertex in
            var v = vertex
            v.position = Vector3(v.position.x * 0.5, v.position.y + 0.5, v.position.z * 0.5)
            return v
        }, indices: block.indices)
        let red = BasicMaterial(color: Vector3(1, 0, 0), lightingEnabled: false)
        let rendered = await renderer.renderImpostor(of: [ImpostorPart(mesh: tall, material: red)], sides: 2, resolution: 32)
        let impostor = try XCTUnwrap(rendered)

        XCTAssertEqual(impostor.mesh.vertices.count, 8, "four corners per card")
        XCTAssertEqual(impostor.mesh.indices.count, 24, "both faces of two cards")
        XCTAssertTrue(impostor.mesh.vertices.allSatisfy { $0.normal == Vector3(0, 1, 0) }, "cards light from above")
        let bounds = try XCTUnwrap(impostor.mesh.bounds)
        XCTAssertEqual(bounds.min.y, 0, accuracy: 0.05, "the cards cover the model's height")
        XCTAssertEqual(bounds.max.y, 1, accuracy: 0.05)

        let color = try pixels(impostor.material.diffuseTexture)
        let coverage = try pixels(impostor.material.opacityTexture)
        XCTAssertEqual(color.width, 64)
        XCTAssertEqual(color.height, 32)
        for side in 0..<2 {
            let centre = (16 * 64 + side * 32 + 16) * 4
            XCTAssertGreaterThan(coverage.bytes[centre], 200, "side \(side): the block covers the tile's centre")
            XCTAssertGreaterThan(color.bytes[centre], 200, "side \(side): red")
            XCTAssertLessThan(color.bytes[centre + 1], 40, "side \(side): red")
            let corner = (1 * 64 + side * 32 + 1) * 4
            XCTAssertEqual(coverage.bytes[corner], 0, "side \(side): nothing at the corner")
            XCTAssertGreaterThan(color.bytes[corner], 200, "side \(side): empty texels take the model's colour")
        }
        XCTAssertGreaterThan(impostor.material.surface.opacityThreshold, 0, "the cards are alpha-tested")
    }
}

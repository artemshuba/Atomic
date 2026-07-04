//
//  ScreenProjectedBoundsTests.swift
//  AtomicBaseTests
//
//  Deterministic math + fallback tests for the selection-outline scissor optimization.
//  The scissor is a pure fill-cost reduction whose only correctness risk is the rect
//  geometry (AABB → screen pixel rect → union → inflate → clamp) and the full-screen-fallback
//  decision (`nil` rect). Those are exercised here device-free.
//
//  Byte-identity argument (why the skipped region is empty): the outline mask rasterizes only the
//  target meshes, so every filled mask texel lies inside the union of the items' projected world
//  AABBs; the composite marks a pixel only when a mask texel within `ceil(thickness)` pixels is set.
//  Inflating the union by `ceil(thickness) + 1` therefore covers every pixel the composite can write,
//  so scissoring to that rect cannot drop any outline pixel — the region outside it samples an empty
//  mask and emits nothing. When the rect can't be trusted (near-plane straddle / missing bound /
//  empty intersection with the drawable) the helper returns `nil` and the pass runs full-screen.
//

import XCTest
import Metal
import simd
@testable import AtomicBase

final class ScreenProjectedBoundsTests: XCTestCase {
    /// Identity view-projection: clip == (x, y, z, 1) so w == 1 (always in front of the near plane).
    /// Pixel mapping is `x' = (x*0.5 + 0.5) * W`, `y' = (0.5 - y*0.5) * H` — a point at NDC (-1, 1)
    /// (top-left) maps to (0, 0) and NDC (1, -1) (bottom-right) maps to (W, H).
    private let identityVP = matrix_identity_float4x4

    private func aabb(_ minV: Vector3, _ maxV: Vector3) -> AxisAlignedBoundingBox {
        AxisAlignedBoundingBox(min: minV, max: maxV)
    }

    // MARK: - AABB → pixel rect (known matrix, known rect)

    func testUnitBoxUnderIdentityProjectsToFullViewportRect() throws {
        // AABB [-1,1]^3 under identity fills NDC [-1,1]^2 → the whole 100×100 viewport.
        let rect = try XCTUnwrap(ScreenProjectedBounds.pixelRect(
            ofAABB: aabb(Vector3(-1, -1, -1), Vector3(1, 1, 1)),
            viewProjection: identityVP,
            width: 100,
            height: 100
        ))
        XCTAssertEqual(rect.minX, 0, accuracy: 1e-4)
        XCTAssertEqual(rect.maxX, 100, accuracy: 1e-4)
        XCTAssertEqual(rect.minY, 0, accuracy: 1e-4)
        XCTAssertEqual(rect.maxY, 100, accuracy: 1e-4)
    }

    func testSmallCenteredBoxProjectsToKnownCentralRect() throws {
        // A box spanning NDC x ∈ [-0.2, 0.2], y ∈ [-0.1, 0.1] on a 200×100 viewport.
        // x' = (x*0.5+0.5)*200 → [80, 120]; y' = (0.5 - y*0.5)*100 → y=+0.1→45, y=−0.1→55.
        let rect = try XCTUnwrap(ScreenProjectedBounds.pixelRect(
            ofAABB: aabb(Vector3(-0.2, -0.1, -0.5), Vector3(0.2, 0.1, 0.5)),
            viewProjection: identityVP,
            width: 200,
            height: 100
        ))
        XCTAssertEqual(rect.minX, 80, accuracy: 1e-3)
        XCTAssertEqual(rect.maxX, 120, accuracy: 1e-3)
        // y is flipped: NDC +0.1 → 45 (min), NDC −0.1 → 55 (max).
        XCTAssertEqual(rect.minY, 45, accuracy: 1e-3)
        XCTAssertEqual(rect.maxY, 55, accuracy: 1e-3)
    }

    // MARK: - Union across items

    func testUnionCoversAllItems() throws {
        let left = aabb(Vector3(-0.8, -0.2, -0.5), Vector3(-0.4, 0.2, 0.5))
        let right = aabb(Vector3(0.4, -0.6, -0.5), Vector3(0.8, 0.1, 0.5))
        let union = try XCTUnwrap(ScreenProjectedBounds.unionPixelRect(
            ofAABBs: [left, right],
            viewProjection: identityVP,
            width: 100,
            height: 100
        ))
        // Left x ∈ [10,30], right x ∈ [70,90] → union x ∈ [10,90].
        XCTAssertEqual(union.minX, 10, accuracy: 1e-3)
        XCTAssertEqual(union.maxX, 90, accuracy: 1e-3)
        // Left y (flipped): NDC 0.2→40, −0.2→60. Right: NDC 0.1→45, −0.6→80. Union y ∈ [40,80].
        XCTAssertEqual(union.minY, 40, accuracy: 1e-3)
        XCTAssertEqual(union.maxY, 80, accuracy: 1e-3)
    }

    // MARK: - Inflate + clamp → MTLScissorRect

    func testInflateGrowsRectAndSnapsToIntegers() throws {
        let rect = ScreenProjectedBounds.PixelRect(minX: 40, maxX: 60, minY: 45, maxY: 55)
        let scissor = try XCTUnwrap(ScreenProjectedBounds.scissorRect(
            from: rect,
            inflatePixels: 3,
            width: 200,
            height: 200
        ))
        // floor(40-3)=37, ceil(60+3)=63 → x origin 37, width 26; floor(45-3)=42, ceil(55+3)=58 → y 42, h 16.
        XCTAssertEqual(scissor.x, 37)
        XCTAssertEqual(scissor.width, 26)
        XCTAssertEqual(scissor.y, 42)
        XCTAssertEqual(scissor.height, 16)
    }

    func testInflatedRectIsClampedToDrawableEdges() throws {
        // A box against the top-left corner: inflation would push the rect negative; it clamps to 0.
        let rect = ScreenProjectedBounds.PixelRect(minX: 0, maxX: 20, minY: 0, maxY: 10)
        let scissor = try XCTUnwrap(ScreenProjectedBounds.scissorRect(
            from: rect,
            inflatePixels: 5,
            width: 100,
            height: 100
        ))
        XCTAssertEqual(scissor.x, 0, "min clamps to the left edge, never negative")
        XCTAssertEqual(scissor.y, 0, "min clamps to the top edge, never negative")
        XCTAssertEqual(scissor.width, 25, "ceil(20+5) clamped to [0,100] → 25")
        XCTAssertEqual(scissor.height, 15, "ceil(10+5) → 15")
        // Rect stays within the attachment.
        XCTAssertLessThanOrEqual(scissor.x + scissor.width, 100)
        XCTAssertLessThanOrEqual(scissor.y + scissor.height, 100)
    }

    func testRectPastRightAndBottomEdgesClampsToAttachment() throws {
        // A box partly past the right/bottom edges; the clamped rect must stay inside the attachment.
        let rect = ScreenProjectedBounds.PixelRect(minX: 80, maxX: 130, minY: 90, maxY: 140)
        let scissor = try XCTUnwrap(ScreenProjectedBounds.scissorRect(
            from: rect,
            inflatePixels: 4,
            width: 100,
            height: 100
        ))
        XCTAssertEqual(scissor.x + scissor.width, 100, "max clamps to the right edge")
        XCTAssertEqual(scissor.y + scissor.height, 100, "max clamps to the bottom edge")
        XCTAssertGreaterThan(scissor.width, 0)
        XCTAssertGreaterThan(scissor.height, 0)
    }

    func testFullyOffscreenRectFallsBackToNil() {
        // A box entirely to the left of the drawable (even after inflation) has an empty intersection
        // with the attachment → nil (the pass then runs full-screen, which is byte-identical because
        // the mask is empty everywhere on-screen too).
        let rect = ScreenProjectedBounds.PixelRect(minX: -50, maxX: -20, minY: 10, maxY: 20)
        XCTAssertNil(ScreenProjectedBounds.scissorRect(
            from: rect,
            inflatePixels: 2,
            width: 100,
            height: 100
        ))
    }

    // MARK: - Fallback: near-plane straddle

    func testNearPlaneStraddleReturnsNil() {
        // A perspective camera at the origin looking down −Z; an AABB spanning from behind the camera
        // (z = +1, i.e. behind the eye) to in front (z = −3) straddles the near plane, so some corner
        // projects with w ≤ epsilon and the whole rect must fall back to nil.
        let projection = Matrix4x4.perspective(fovY: 1.0, aspect: 1, near: 0.1, far: 100)
        let view = Matrix4x4.lookAt(eye: Vector3(0, 0, 0), target: Vector3(0, 0, -1), up: Vector3(0, 1, 0))
        let vp = (projection * view).metalSIMD

        let straddling = aabb(Vector3(-1, -1, 1), Vector3(1, 1, -3))
        XCTAssertNil(ScreenProjectedBounds.pixelRect(
            ofAABB: straddling,
            viewProjection: vp,
            width: 256,
            height: 256
        ), "an AABB corner at/behind the near plane makes the projected rect meaningless")

        // The union helper propagates the near-plane fallback.
        XCTAssertNil(ScreenProjectedBounds.unionPixelRect(
            ofAABBs: [straddling],
            viewProjection: vp,
            width: 256,
            height: 256
        ))

        // A fully-in-front box under the same camera projects fine (control).
        let inFront = aabb(Vector3(-1, -1, -5), Vector3(1, 1, -3))
        XCTAssertNotNil(ScreenProjectedBounds.pixelRect(
            ofAABB: inFront,
            viewProjection: vp,
            width: 256,
            height: 256
        ))
    }

    func testPointBehindNearPlaneProjectsToNil() {
        let projection = Matrix4x4.perspective(fovY: 1.0, aspect: 1, near: 0.1, far: 100)
        let view = Matrix4x4.lookAt(eye: Vector3(0, 0, 0), target: Vector3(0, 0, -1), up: Vector3(0, 1, 0))
        let vp = (projection * view).metalSIMD
        // A point behind the eye (positive z in view space) has clip.w ≤ 0.
        XCTAssertNil(ScreenProjectedBounds.projectToPixel(
            Vector3(0, 0, 2),
            viewProjection: vp,
            width: 256,
            height: 256
        ))
    }

    // MARK: - Fallback: missing bound / empty set

    func testMissingBoundReturnsNil() {
        // Any item without a world bound forces the full-screen fallback (correctness first).
        let present = aabb(Vector3(-0.5, -0.5, -0.5), Vector3(0.5, 0.5, 0.5))
        XCTAssertNil(ScreenProjectedBounds.unionPixelRect(
            ofAABBs: [present, nil],
            viewProjection: identityVP,
            width: 100,
            height: 100
        ), "a missing per-item bound must fall back to full-screen")
    }

    func testEmptyItemSetReturnsNil() {
        XCTAssertNil(ScreenProjectedBounds.unionPixelRect(
            ofAABBs: [],
            viewProjection: identityVP,
            width: 100,
            height: 100
        ))
    }

    func testZeroDrawableSizeReturnsNil() {
        let present = aabb(Vector3(-0.5, -0.5, -0.5), Vector3(0.5, 0.5, 0.5))
        XCTAssertNil(ScreenProjectedBounds.selectionScissorRect(
            forAABBs: [present],
            viewProjection: identityVP,
            inflatePixels: 3,
            width: 0,
            height: 0
        ))
    }

    // MARK: - End-to-end convenience (matches the pass's inflate-by-ceil(thickness)+1)

    func testSelectionScissorRectInflatesByThicknessPlusOne() throws {
        // Small centered box under identity on a 100×100 drawable: NDC x,y ∈ [-0.1, 0.1] → pixels
        // x ∈ [45, 55], y ∈ [45, 55]. thickness 2 → inflate by ceil(2)+1 = 3.
        let box = aabb(Vector3(-0.1, -0.1, -0.5), Vector3(0.1, 0.1, 0.5))
        let thickness: Float = 2
        let inflate = ceil(thickness) + 1
        let scissor = try XCTUnwrap(ScreenProjectedBounds.selectionScissorRect(
            forAABBs: [box],
            viewProjection: identityVP,
            inflatePixels: inflate,
            width: 100,
            height: 100
        ))
        XCTAssertEqual(scissor.x, 42, "floor(45 - 3)")
        XCTAssertEqual(scissor.y, 42)
        XCTAssertEqual(scissor.width, 16, "ceil(55 + 3) - 42")
        XCTAssertEqual(scissor.height, 16)
    }

    func testSelectionScissorRectStaysWithinDrawableForEdgeObject() throws {
        // A large box that fills and slightly overflows the drawable after inflation must still yield a
        // rect fully inside the attachment (never a Metal-invalid over-range scissor).
        let box = aabb(Vector3(-1, -1, -0.5), Vector3(1, 1, 0.5))
        let scissor = try XCTUnwrap(ScreenProjectedBounds.selectionScissorRect(
            forAABBs: [box],
            viewProjection: identityVP,
            inflatePixels: 8,
            width: 128,
            height: 128
        ))
        XCTAssertEqual(scissor.x, 0)
        XCTAssertEqual(scissor.y, 0)
        XCTAssertEqual(scissor.width, 128)
        XCTAssertEqual(scissor.height, 128)
        XCTAssertLessThanOrEqual(scissor.x + scissor.width, 128)
        XCTAssertLessThanOrEqual(scissor.y + scissor.height, 128)
    }
}

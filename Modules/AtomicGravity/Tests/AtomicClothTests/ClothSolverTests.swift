import XCTest
import AtomicBase
@testable import AtomicCloth

final class ClothSolverTests: XCTestCase {
    private let dt: Float = 1.0 / 60.0

    // MARK: - Helpers

    private func horizontalGrid(rows: Int, columns: Int, y: Float, spacing: Float, stretchCompliance: Float = 0,
                                isPinned: (Int, Int) -> Bool = { _, _ in false }) -> ClothState {
        ClothState.grid(
            rows: rows, columns: columns,
            origin: Vector3(-spacing * Float(columns - 1) * 0.5, y, -spacing * Float(rows - 1) * 0.5),
            columnStep: Vector3(spacing, 0, 0),
            rowStep: Vector3(0, 0, spacing),
            particleMass: 1, stretchCompliance: stretchCompliance, bendCompliance: 0.002,
            isPinned: isPinned
        )
    }

    private func averageY(_ s: ClothState) -> Float { s.positions.reduce(0) { $0 + $1.y } / Float(s.positions.count) }
    private func minimumY(_ s: ClothState) -> Float { s.positions.map(\.y).min() ?? 0 }
    private func allFinite(_ s: ClothState) -> Bool {
        s.positions.allSatisfy { $0.x.isFinite && $0.y.isFinite && $0.z.isFinite }
    }
    private func maxStretchRatio(_ s: ClothState) -> Float {
        var maxRatio: Float = 0
        for c in s.constraints where c.restLength > 1e-5 {
            maxRatio = max(maxRatio, (s.positions[c.a] - s.positions[c.b]).length() / c.restLength)
        }
        return maxRatio
    }

    // MARK: - Tests

    func testClothFallsUnderGravity() {
        var state = horizontalGrid(rows: 5, columns: 5, y: 5, spacing: 0.25)
        let startY = averageY(state)
        for _ in 0..<30 { ClothSolver.step(&state, settings: ClothSettings(), colliders: [], deltaTime: dt) }
        XCTAssertLessThan(averageY(state), startY - 0.1, "free cloth should fall")
        XCTAssertTrue(allFinite(state))
    }

    func testPinnedParticlesStayFixed() {
        let columns = 6
        var state = horizontalGrid(rows: 6, columns: columns, y: 3, spacing: 0.2) { row, column in
            row == 0 && (column == 0 || column == columns - 1)
        }
        let pinnedA = state.positions[0]
        let pinnedB = state.positions[columns - 1]
        for _ in 0..<120 { ClothSolver.step(&state, settings: ClothSettings(), colliders: [], deltaTime: dt) }
        XCTAssertEqual(state.positions[0], pinnedA)
        XCTAssertEqual(state.positions[columns - 1], pinnedB)
    }

    func testStiffClothStaysNearlyInextensible() {
        // A sheet hanging from its whole top row; stiff stretch (compliance 0) should barely elongate.
        let columns = 6
        var state = ClothState.grid(
            rows: 6, columns: columns,
            origin: Vector3(-0.5, 3, 0),
            columnStep: Vector3(0.2, 0, 0),
            rowStep: Vector3(0, -0.2, 0),
            particleMass: 1, stretchCompliance: 0, bendCompliance: 0.002,
            isPinned: { row, _ in row == 0 }
        )
        for _ in 0..<180 { ClothSolver.step(&state, settings: ClothSettings(substeps: 16), colliders: [], deltaTime: dt) }
        XCTAssertTrue(allFinite(state))
        XCTAssertLessThan(maxStretchRatio(state), 1.1, "stiff cloth should not stretch >10%")
    }

    func testClothRestsOnFloorPlane() {
        var state = horizontalGrid(rows: 6, columns: 6, y: 2, spacing: 0.25)
        let floor = ClothCollider.plane(normal: Vector3(0, 1, 0), offset: 0)
        let settings = ClothSettings()
        for _ in 0..<240 { ClothSolver.step(&state, settings: settings, colliders: [floor], deltaTime: dt) }
        XCTAssertTrue(allFinite(state))
        XCTAssertGreaterThan(minimumY(state), -0.01, "no particle should sink through the floor")
        XCTAssertLessThan(averageY(state), 1.0, "the cloth should have fallen and settled near the floor")
    }

    func testSphereCollisionPushesParticlesOutside() {
        let center = Vector3(0, 2, 0)
        let radius: Float = 0.5
        // A small sheet placed right at the sphere centre — every particle starts inside it.
        var state = horizontalGrid(rows: 3, columns: 3, y: 2, spacing: 0.1)
        let settings = ClothSettings()
        let sphere = ClothCollider.sphere(center: center, radius: radius)
        for _ in 0..<10 { ClothSolver.step(&state, settings: settings, colliders: [sphere], deltaTime: dt) }
        for position in state.positions {
            XCTAssertGreaterThan((position - center).length(), radius - 0.01, "particles must be pushed to the sphere surface")
        }
        XCTAssertTrue(allFinite(state))
    }

    func testLongRunStaysStable() {
        let columns = 10
        var state = ClothState.grid(
            rows: 10, columns: columns,
            origin: Vector3(-1, 3, 0),
            columnStep: Vector3(0.2, 0, 0),
            rowStep: Vector3(0, -0.2, 0),
            particleMass: 1, stretchCompliance: 0, bendCompliance: 0.002,
            isPinned: { row, column in row == 0 && (column == 0 || column == columns - 1) }
        )
        let colliders: [ClothCollider] = [.plane(), .sphere(center: Vector3(0, 1.5, 0), radius: 0.5)]
        for _ in 0..<600 { ClothSolver.step(&state, settings: ClothSettings(), colliders: colliders, deltaTime: dt) }
        XCTAssertTrue(allFinite(state))
        XCTAssertTrue(state.positions.allSatisfy { $0.length() < 100 }, "no explosion")
    }
}

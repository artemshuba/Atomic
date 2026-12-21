import AtomicEnvironment
import Testing

struct SurfaceFireTests {
    private func field(rows: Int = 1, moisture: Float = 0) -> SurfaceFire {
        SurfaceFire(width: 21, height: rows, origin: SIMD2(-5.25, -0.25),
                    cells: .init(repeating: .init(moisture: moisture), count: 21 * rows))!
    }

    @Test func edgeAndFuelExhaustion() {
        var fire = field()
        #expect(fire.index(at: fire.origin) == 0)
        #expect(fire.index(at: SIMD2(5.25, 0)) == nil)
        #expect(fire.index(at: SIMD2(-5.26, 0)) == nil)
        let invalid = fire.ignite(at: SIMD2(.nan, 0))
        #expect(!invalid)
        let started = fire.ignite(at: .zero)
        #expect(started)
        for _ in 0..<48 { fire.advance(wind: WindField()) }
        #expect(fire.cells[10].remaining == 0)
        let relit = fire.ignite(at: .zero)
        #expect(!relit)
        #expect(!fire.cells[10].burning)
    }

    @Test func symmetricCalmAndDownwindSpread() {
        var calm = field(), right = field(), left = field()
        calm.ignite(at: .zero)
        right.ignite(at: .zero)
        left.ignite(at: .zero)
        for _ in 0..<24 {
            calm.advance(wind: WindField())
            right.advance(wind: WindField(speed: 4))
            left.advance(wind: WindField(direction: SIMD2(-1, 0), speed: 4))
        }
        #expect(calm.cells[9].burning && calm.cells[11].burning)
        #expect(right.cells[12].burning && !right.cells[9].burning)
        #expect(left.cells[8].burning && !left.cells[11].burning)
    }

    @Test func convergingFlowAndInvalidSamples() {
        var grid = field()
        grid.ignite(at: SIMD2(-2, 0))
        grid.ignite(at: SIMD2(2, 0))
        for _ in 0..<24 {
            grid.advance { SIMD2($0.x < 0 ? 4 : -4, 0) }
        }
        #expect(grid.cells[8].burning && grid.cells[12].burning)
        #expect(!grid.cells[5].burning && !grid.cells[15].burning)
        var calm = field()
        calm.ignite(at: .zero)
        for _ in 0..<24 { calm.advance { _ in SIMD2(.nan, .infinity) } }
        #expect(calm.cells[9].burning && calm.cells[11].burning)
    }

    @Test func moistureDelaysIgnitionAndHeatCools() {
        var damp = field(moisture: 0.8)
        damp.ignite(at: .zero)
        for _ in 0..<30 { damp.advance(wind: WindField()) }
        #expect(!damp.cells[11].burning && damp.cells[11].heat > 0)
        for _ in 0..<400 { damp.advance(wind: WindField()) }
        #expect(damp.cells[11].heat == 0)
        #expect(damp.cells[11].remaining == damp.cells[11].fuel)
    }

    @Test func crossingRequiresAirborneFuel() {
        var cells = [SurfaceFire.Cell](repeating: .init(), count: 40*12)
        for i in cells.indices where (10...13).contains(i % 40) { cells[i] = .init(fuel: 0) }
        var initial = SurfaceFire(width: 40, height: 12, cells: cells)!
        let onRoad = initial.ignite(at: SIMD2(5, 0))
        #expect(!onRoad)
        for row in 0..<12 { initial.ignite(at: initial.center(of: row*40+6)) }
        var breeze = initial, gale = initial, replay = initial
        for _ in 0..<120 {
            breeze.advance(wind: WindField(speed: 4))
            gale.advance(wind: WindField(speed: 14))
            replay.advance(wind: WindField(speed: 14))
        }
        #expect(!cells.indices.contains { $0 % 40 > 13 && breeze.cells[$0].remaining < cells[$0].fuel })
        #expect(cells.indices.contains { $0 % 40 > 13 && gale.cells[$0].remaining < cells[$0].fuel })
        #expect(gale.cells == replay.cells && gale.embers == replay.embers)
    }
}

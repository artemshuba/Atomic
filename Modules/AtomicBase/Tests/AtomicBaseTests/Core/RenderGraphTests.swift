import XCTest
@testable import AtomicBase

final class RenderGraphTests: XCTestCase {
    func testLinearChainOrdersReadAfterWrite() throws {
        let graph = RenderGraph()
        let x = graph.declareTransient("X")
        let output = graph.importResource("Drawable")
        // Added out of dependency order on purpose; compile must still order A before B.
        graph.addPass("B", reads: [x], writes: [output])
        graph.addPass("A", writes: [x])

        let plan = try graph.compile()
        let names = plan.order.map { $0 } // indices: B=0, A=1

        XCTAssertEqual(plan.culled, [])
        // A (index 1) must come before B (index 0).
        XCTAssertEqual(names, [1, 0])
    }

    func testCullsPassesThatFeedNoOutput() throws {
        let graph = RenderGraph()
        let dead = graph.declareTransient("Dead")
        let output = graph.importResource("Drawable")
        graph.addPass("DeadPass", writes: [dead]) // index 0: writes transient nobody reads
        graph.addPass("OutputPass", writes: [output]) // index 1: writes imported -> kept

        let plan = try graph.compile()

        XCTAssertEqual(plan.order, [1])
        XCTAssertEqual(plan.culled, [0])
    }

    func testImportedWriteKeepsPassLiveEvenWithoutReaders() throws {
        let graph = RenderGraph()
        let output = graph.importResource("Drawable")
        graph.addPass("OutputPass", writes: [output])

        let plan = try graph.compile()

        XCTAssertEqual(plan.order, [0])
        XCTAssertTrue(plan.culled.isEmpty)
    }

    func testDiamondRespectsDependencies() throws {
        let graph = RenderGraph()
        let base = graph.declareTransient("Base")
        let left = graph.declareTransient("Left")
        let right = graph.declareTransient("Right")
        let output = graph.importResource("Drawable")

        graph.addPass("A", writes: [base])              // 0
        graph.addPass("B", reads: [base], writes: [left])   // 1
        graph.addPass("C", reads: [base], writes: [right])  // 2
        graph.addPass("D", reads: [left, right], writes: [output]) // 3

        let plan = try graph.compile()
        let position = Dictionary(uniqueKeysWithValues: plan.order.enumerated().map { ($1, $0) })

        XCTAssertEqual(plan.culled, [])
        XCTAssertLessThan(position[0]!, position[1]!) // A before B
        XCTAssertLessThan(position[0]!, position[2]!) // A before C
        XCTAssertLessThan(position[1]!, position[3]!) // B before D
        XCTAssertLessThan(position[2]!, position[3]!) // C before D
        XCTAssertEqual(plan.order.first, 0) // A first
        XCTAssertEqual(plan.order.last, 3)  // D last
    }

    func testCycleThrows() {
        let graph = RenderGraph()
        let x = graph.declareTransient("X")
        let y = graph.importResource("Y")
        graph.addPass("A", reads: [y], writes: [x])
        graph.addPass("B", reads: [x], writes: [y])

        XCTAssertThrowsError(try graph.compile()) { error in
            XCTAssertEqual(error as? RenderGraph.RenderGraphError, .cycleDetected)
        }
    }

    func testExecuteRunsSurvivingPassesInOrder() throws {
        let graph = RenderGraph()
        let x = graph.declareTransient("X")
        let dead = graph.declareTransient("Dead")
        let output = graph.importResource("Drawable")

        // Use a reference box so the escaping closures can record execution order.
        final class Recorder { var order: [String] = [] }
        let recorder = Recorder()

        graph.addPass("Dead", writes: [dead]) { recorder.order.append("Dead") }
        graph.addPass("Output", reads: [x], writes: [output]) { recorder.order.append("Output") }
        graph.addPass("Source", writes: [x]) { recorder.order.append("Source") }

        try graph.execute()

        XCTAssertEqual(recorder.order, ["Source", "Output"]) // Dead culled, Source before Output
    }

    // MARK: - Read-modify-write ordering

    /// Two read-modify-write passes on the same resource (the live frame's `transparent` and `ssr`
    /// passes both RMW scene color) must compile in add order, not report a false cycle: under plain
    /// writer→reader edges each pass is both a writer and a reader of the other, so edges point both
    /// ways and compilation used to throw `cycleDetected`, failing the whole frame.
    func testTwoReadModifyWritePassesOnSameResourceCompileInAddOrder() throws {
        let graph = RenderGraph()
        let sceneColor = graph.declareTransient("SceneColor")
        let output = graph.importResource("Drawable")
        graph.addPass("Forward", writes: [sceneColor])                           // 0
        graph.addPass("Transparent", reads: [sceneColor], writes: [sceneColor]) // 1: RMW
        graph.addPass("SSR", reads: [sceneColor], writes: [sceneColor])         // 2: RMW
        graph.addPass("Post", reads: [sceneColor], writes: [output])            // 3

        let plan = try graph.compile()

        XCTAssertEqual(plan.culled, [])
        XCTAssertEqual(plan.order, [0, 1, 2, 3])
    }

    /// A write-only pass that composites into an already-read-modify-written resource
    /// (`reducedResolutionComposite`-shaped) must stay at its add-order position in the write
    /// sequence — not get hoisted before the earlier RMW pass by that pass's read edge.
    func testWriteOnlyCompositeAfterReadModifyWriteKeepsAddOrder() throws {
        let graph = RenderGraph()
        let sceneColor = graph.declareTransient("SceneColor")
        let reduced = graph.declareTransient("Reduced")
        let output = graph.importResource("Drawable")
        graph.addPass("Forward", writes: [sceneColor])                                // 0
        graph.addPass("Transparent", reads: [sceneColor], writes: [sceneColor])      // 1: RMW
        graph.addPass("ReducedDraw", writes: [reduced])                               // 2
        graph.addPass("ReducedComposite", reads: [reduced], writes: [sceneColor])     // 3
        graph.addPass("Post", reads: [sceneColor], writes: [output])                  // 4

        let plan = try graph.compile()
        let position = Dictionary(uniqueKeysWithValues: plan.order.enumerated().map { ($1, $0) })

        XCTAssertEqual(plan.culled, [])
        XCTAssertLessThan(position[0]!, position[1]!) // Forward before Transparent
        XCTAssertLessThan(position[1]!, position[3]!) // Transparent before ReducedComposite
        XCTAssertLessThan(position[2]!, position[3]!) // ReducedDraw before ReducedComposite
        XCTAssertLessThan(position[3]!, position[4]!) // ReducedComposite before Post
    }

    /// Genuine cycles across two resources must still be detected once same-resource RMW is legal.
    func testCrossResourceCycleStillThrows() {
        let graph = RenderGraph()
        let x = graph.declareTransient("X")
        let y = graph.declareTransient("Y")
        let output = graph.importResource("Drawable")
        graph.addPass("A", reads: [y], writes: [x])
        graph.addPass("B", reads: [x], writes: [y])
        graph.addPass("C", reads: [x, y], writes: [output])

        XCTAssertThrowsError(try graph.compile()) { error in
            XCTAssertEqual(error as? RenderGraph.RenderGraphError, .cycleDetected)
        }
    }

    // MARK: - Transient aliasing

    private func descriptor(_ format: UInt) -> RenderGraph.RenderGraphTextureDescriptor {
        RenderGraph.RenderGraphTextureDescriptor(width: 8, height: 8, format: format)
    }

    func testNonOverlappingSameDescriptorShareSlot() throws {
        let graph = RenderGraph()
        let d = descriptor(1)
        let a = graph.declareTransient("A", descriptor: d)
        let mid = graph.declareTransient("Mid") // abstract, forces A before B
        let b = graph.declareTransient("B", descriptor: d)
        let output = graph.importResource("Out")
        graph.addPass("P0", writes: [a])               // A: [0,1]
        graph.addPass("P1", reads: [a], writes: [mid])
        graph.addPass("P2", reads: [mid], writes: [b]) // B: [2,3]
        graph.addPass("P3", reads: [b], writes: [output])

        let plan = try graph.compile()

        XCTAssertEqual(plan.slotDescriptors.count, 1) // A and B reuse one physical texture
        XCTAssertEqual(plan.transientSlots[a], plan.transientSlots[b])
    }

    func testOverlappingTransientsGetSeparateSlots() throws {
        let graph = RenderGraph()
        let d = descriptor(1)
        let a = graph.declareTransient("A", descriptor: d)
        let b = graph.declareTransient("B", descriptor: d)
        let output = graph.importResource("Out")
        graph.addPass("P0", writes: [a, b])              // both alive [0,1]
        graph.addPass("P1", reads: [a, b], writes: [output])

        let plan = try graph.compile()

        XCTAssertEqual(plan.slotDescriptors.count, 2)
        XCTAssertNotEqual(plan.transientSlots[a], plan.transientSlots[b])
    }

    func testDifferentDescriptorsDoNotShareSlot() throws {
        let graph = RenderGraph()
        let a = graph.declareTransient("A", descriptor: descriptor(1))
        let mid = graph.declareTransient("Mid")
        let b = graph.declareTransient("B", descriptor: descriptor(2)) // different format
        let output = graph.importResource("Out")
        graph.addPass("P0", writes: [a])
        graph.addPass("P1", reads: [a], writes: [mid])
        graph.addPass("P2", reads: [mid], writes: [b])
        graph.addPass("P3", reads: [b], writes: [output])

        let plan = try graph.compile()

        XCTAssertEqual(plan.slotDescriptors.count, 2) // non-overlapping but incompatible
        XCTAssertNotEqual(plan.transientSlots[a], plan.transientSlots[b])
    }

    func testLifetimesSpanFirstToLastUse() throws {
        let graph = RenderGraph()
        let x = graph.declareTransient("X")
        let output = graph.importResource("Drawable")
        graph.addPass("A", writes: [x])             // order pos 0
        graph.addPass("B", reads: [x])              // pos 1, but no output -> would be culled...
        graph.addPass("C", reads: [x], writes: [output]) // pos ? keeps X alive + is output

        let plan = try graph.compile()
        // B writes nothing imported and nothing reads its (no) outputs -> culled.
        XCTAssertTrue(plan.culled.contains(1))

        // X: written by A (pos 0), read by C. Lifetime covers both ends.
        let lifetime = try XCTUnwrap(plan.lifetimes[x])
        let positionOfA = try XCTUnwrap(plan.order.firstIndex(of: 0))
        let positionOfC = try XCTUnwrap(plan.order.firstIndex(of: 2))
        XCTAssertEqual(lifetime.lowerBound, min(positionOfA, positionOfC))
        XCTAssertEqual(lifetime.upperBound, max(positionOfA, positionOfC))
    }

    // MARK: - Per-pass timing boundary hook

    /// The `boundary` hook must fire once before the first pass, between each pair, and once after the
    /// last — interleaved with `execute` in execution order — so a backend can bracket per-pass GPU work
    /// (stamp a timestamp). For N surviving passes that means N+1 boundaries, and the `(finished, next)`
    /// pair identifies which pass each interval brackets.
    func testExecuteBoundaryHookBracketsEachPassInOrder() throws {
        let graph = RenderGraph()
        let x = graph.declareTransient("X")
        let output = graph.importResource("Drawable")
        var log: [String] = []
        // Added out of dependency order; execution order is "write" then "present".
        graph.addPass("present", reads: [x], writes: [output]) { log.append("exec:present") }
        graph.addPass("write", writes: [x]) { log.append("exec:write") }

        let plan = try graph.compile()
        var boundaries: [String] = []
        graph.execute(plan) { finished, next in
            boundaries.append("\(finished ?? "-")>\(next ?? "-")")
        }

        // Two passes -> three boundaries, interleaved with the two executes in execution order.
        XCTAssertEqual(log, ["exec:write", "exec:present"])
        XCTAssertEqual(boundaries, ["->write", "write>present", "present>-"])
    }

    /// The default (no hook) path must be behaviorally identical to the plain execution loop — same
    /// executes, same order — so leaving per-pass timing off changes nothing.
    func testExecuteWithoutBoundaryHookMatchesPlainLoop() throws {
        let graph = RenderGraph()
        let x = graph.declareTransient("X")
        let output = graph.importResource("Drawable")
        var log: [String] = []
        graph.addPass("present", reads: [x], writes: [output]) { log.append("present") }
        graph.addPass("write", writes: [x]) { log.append("write") }

        let plan = try graph.compile()
        graph.execute(plan)
        XCTAssertEqual(log, ["write", "present"])
    }
}

import XCTest
@testable import AtomicBase

final class RenderGraphInspectionTests: XCTestCase {
    /// drawable(imported) ← lighting ← gbuffer(transient) ← geometry; plus a dead pass writing an
    /// unread transient (culled).
    private func makeCompiledGraph() throws -> (graph: RenderGraph, plan: RenderGraph.CompiledPlan) {
        let graph = RenderGraph()
        let drawable = graph.importResource("drawable")
        let gbuffer = graph.declareTransient("gbuffer", descriptor: .init(width: 128, height: 128, format: 80))
        let orphan = graph.declareTransient("orphan", descriptor: .init(width: 64, height: 64, format: 80))
        graph.addPass("geometry", reads: [], writes: [gbuffer])
        graph.addPass("lighting", reads: [gbuffer], writes: [drawable])
        graph.addPass("dead", reads: [], writes: [orphan])
        return (graph, try graph.compile())
    }

    func testSnapshotReportsSchedulingCullingAndEdges() throws {
        let (graph, plan) = try makeCompiledGraph()
        let snapshot = graph.makeInspectionSnapshot(plan: plan)

        XCTAssertEqual(snapshot.passes.count, 3)
        let geometry = try XCTUnwrap(snapshot.passes.first { $0.name == "geometry" })
        let lighting = try XCTUnwrap(snapshot.passes.first { $0.name == "lighting" })
        let dead = try XCTUnwrap(snapshot.passes.first { $0.name == "dead" })

        XCTAssertEqual(geometry.disposition, .scheduled)
        XCTAssertEqual(lighting.disposition, .scheduled)
        XCTAssertEqual(dead.disposition, .culled)
        XCTAssertEqual(dead.cullReason, "noLiveConsumer")
        XCTAssertNil(dead.executionIndex)
        XCTAssertLessThan(try XCTUnwrap(geometry.executionIndex), try XCTUnwrap(lighting.executionIndex))

        // geometry writes gbuffer, lighting reads it → a writeRead edge.
        XCTAssertTrue(snapshot.edges.contains {
            $0.from == "geometry" && $0.to == "lighting" && $0.resource == "gbuffer" && $0.hazard == .writeRead
        })

        let gbuffer = try XCTUnwrap(snapshot.resources.first { $0.name == "gbuffer" })
        XCTAssertEqual(gbuffer.ownership, "transient")
        XCTAssertEqual(gbuffer.descriptor?.width, 128)
        XCTAssertNotNil(gbuffer.firstExecutionIndex)
        let drawable = try XCTUnwrap(snapshot.resources.first { $0.name == "drawable" })
        XCTAssertEqual(drawable.ownership, "imported")
    }

    func testInspectorEmitsRenderGraphSchemaAndSummary() throws {
        let (graph, plan) = try makeCompiledGraph()
        let snapshot = graph.makeInspectionSnapshot(plan: plan)

        let payload = RenderGraphInspector.inspect(snapshot, sourcePath: "frame:1")
        XCTAssertEqual(payload["schema"] as? String, "atomic.render-graph")
        let capture = try XCTUnwrap(payload["capture"] as? [String: Any])
        XCTAssertEqual(capture["state"] as? String, "compiled")

        let summary = try XCTUnwrap(payload["summary"] as? [String: Any])
        XCTAssertEqual(summary["declaredPassCount"] as? Int, 3)
        XCTAssertEqual(summary["scheduledPassCount"] as? Int, 2)
        XCTAssertEqual(summary["culledPassCount"] as? Int, 1)

        // Scheduled passes come first, in execution order; culled follow.
        let passes = try XCTUnwrap(payload["passes"] as? [[String: Any]])
        XCTAssertEqual(passes.first?["id"] as? String, "geometry")
        XCTAssertEqual(passes.last?["id"] as? String, "dead")
        XCTAssertEqual(passes.last?["disposition"] as? String, "culled")

        XCTAssertEqual((payload["memory"] as? [String: Any])?["availability"] as? String, "descriptorIncomplete")
    }

    func testFillMemoryComputesLogicalPhysicalAndAliasingSavings() {
        let descriptor = RenderGraphInspectionSnapshot.Descriptor(width: 100, height: 100, format: 42, usage: 0)
        var snapshot = RenderGraphInspectionSnapshot(
            passes: [],
            resources: [
                .init(name: "a", ownership: "transient", descriptor: descriptor, firstExecutionIndex: 0, lastExecutionIndex: 1, aliasSlot: 0),
                .init(name: "b", ownership: "transient", descriptor: descriptor, firstExecutionIndex: 2, lastExecutionIndex: 3, aliasSlot: 0),
            ],
            edges: [],
            transientSlotCount: 1
        )
        // Two used 100x100x4 transients that share one physical slot.
        snapshot.fillMemory(bytesPerPixel: { $0 == 42 ? 4 : nil }, physicalSlots: [descriptor])

        let memory = snapshot.memory
        XCTAssertEqual(memory?.availability, "available")
        XCTAssertEqual(memory?.logicalTransientBytes, 100 * 100 * 4 * 2)
        XCTAssertEqual(memory?.physicalTransientBytes, 100 * 100 * 4)
        XCTAssertEqual(memory?.aliasingSavedBytes, 100 * 100 * 4)
        XCTAssertEqual(snapshot.resources[0].logicalBytes, 100 * 100 * 4)
    }

    func testFillMemoryReportsPartialWhenAFormatIsUnknown() {
        let known = RenderGraphInspectionSnapshot.Descriptor(width: 10, height: 10, format: 1, usage: 0)
        let unknown = RenderGraphInspectionSnapshot.Descriptor(width: 10, height: 10, format: 999, usage: 0)
        var snapshot = RenderGraphInspectionSnapshot(
            passes: [],
            resources: [
                .init(name: "known", ownership: "transient", descriptor: known, firstExecutionIndex: 0, lastExecutionIndex: 0, aliasSlot: 0),
                .init(name: "unknown", ownership: "transient", descriptor: unknown, firstExecutionIndex: 1, lastExecutionIndex: 1, aliasSlot: 1),
            ],
            edges: [],
            transientSlotCount: 2
        )
        snapshot.fillMemory(bytesPerPixel: { $0 == 1 ? 4 : nil }, physicalSlots: [known])

        XCTAssertEqual(snapshot.memory?.availability, "partial")
        XCTAssertNil(snapshot.resources[1].logicalBytes, "unknown format has no logical size")
    }

    func testInspectorEmitsMemoryWhenPresent() throws {
        let descriptor = RenderGraphInspectionSnapshot.Descriptor(width: 8, height: 8, format: 7, usage: 0)
        var snapshot = RenderGraphInspectionSnapshot(
            passes: [],
            resources: [.init(name: "t", ownership: "transient", descriptor: descriptor, firstExecutionIndex: 0, lastExecutionIndex: 0, aliasSlot: 0)],
            edges: [],
            transientSlotCount: 1
        )
        snapshot.fillMemory(bytesPerPixel: { _ in 4 }, physicalSlots: [descriptor])

        let payload = RenderGraphInspector.inspect(snapshot)
        let memory = try XCTUnwrap(payload["memory"] as? [String: Any])
        XCTAssertEqual(memory["availability"] as? String, "available")
        XCTAssertEqual(memory["logicalTransientBytes"] as? Int, 8 * 8 * 4)
        let resource = try XCTUnwrap((payload["resources"] as? [[String: Any]])?.first)
        XCTAssertEqual((resource["memory"] as? [String: Any])?["logicalBytes"] as? Int, 8 * 8 * 4)
    }

    func testMemoryIsDescriptorIncompleteWithoutACapturer() throws {
        let (graph, plan) = try makeCompiledGraph()
        let payload = RenderGraphInspector.inspect(graph.makeInspectionSnapshot(plan: plan))
        XCTAssertEqual((payload["memory"] as? [String: Any])?["availability"] as? String, "descriptorIncomplete")
    }

    func testInspectorJSONIsDeterministic() throws {
        let (graph, plan) = try makeCompiledGraph()
        let snapshot = graph.makeInspectionSnapshot(plan: plan)
        let a = try RenderGraphInspector.inspectJSON(snapshot, sourcePath: "frame:1")
        let b = try RenderGraphInspector.inspectJSON(snapshot, sourcePath: "frame:1")
        XCTAssertEqual(a, b)
    }
}

import XCTest
@testable import AtomicBase

/// The host's graph of passes before any GPU work (Photon P1c): what runs, in which order and in how many
/// textures, and every fault named with its pass and resource.
final class DirectPassGraphTests: XCTestCase {
    private func pass(_ name: String, reads: [DirectPassResource] = [],
                      writes: [DirectPassResource]) -> DirectFramePass {
        DirectFramePass(name, reads: reads, writes: writes) { _ in }
    }

    private func assertRejected(_ graph: DirectPassGraph, as expected: DirectPassError,
                                file: StaticString = #filePath, line: UInt = #line) {
        XCTAssertThrowsError(try graph.check(), file: file, line: line) {
            XCTAssertEqual($0 as? DirectPassError, expected, file: file, line: line)
        }
    }

    // MARK: What runs

    func testWithoutPassesTheStockPictureIsTheOutput() throws {
        XCTAssertEqual(try DirectPassGraph().check(),
                       DirectPassOrder(passes: ["stock geometry"], unusedPasses: [], textureCount: 0))
    }

    func testPassesRunInTheOrderOfWhatTheyReadNotOfTheirAdding() throws {
        var graph = DirectPassGraph()
        let mask = graph.makeTexture("mask", format: .r8Unorm)
        graph.addPass(pass("mix", reads: [.sceneColor, mask.version(1)], writes: [.output]))
        graph.addPass(pass("mask", reads: [.sceneColor], writes: [mask.version(1)]))

        let order = try graph.check()

        XCTAssertEqual(order.passes, ["stock geometry", "mask", "mix"])
        XCTAssertEqual(order.textureCount, 2)
    }

    func testAnUnusedPassIsLeftOutAndAllocatesNothing() throws {
        var graph = DirectPassGraph()
        let used = graph.makeTexture("used")
        let unused = graph.makeTexture("unused", format: .rgba16Float)
        graph.addPass(pass("optional", reads: [.sceneColor], writes: [unused.version(1)]))
        graph.addPass(pass("after optional", reads: [unused.version(1)], writes: [unused.version(2)]))
        graph.addPass(pass("used", reads: [.sceneColor], writes: [used.version(1)]))
        graph.addPass(pass("show", reads: [used.version(1)], writes: [.output]))

        let order = try graph.check()

        XCTAssertEqual(order.passes, ["stock geometry", "used", "show"])
        XCTAssertEqual(order.unusedPasses, ["optional", "after optional"])
        XCTAssertEqual(order.textureCount, 2, "the scene colour and the used texture")
    }

    func testWhereNoPassMakesTheOutputTheStockPictureDoes() throws {
        var graph = DirectPassGraph()
        let texture = graph.makeTexture("effect")
        graph.addPass(pass("effect", reads: [.sceneColor], writes: [texture.version(1)]))

        XCTAssertEqual(try graph.check(),
                       DirectPassOrder(passes: ["stock geometry"], unusedPasses: ["effect"], textureCount: 0))
    }

    func testAnOutputThatNeedsNoStockPictureLeavesItOut() throws {
        var graph = DirectPassGraph()
        graph.addPass(pass("test card", writes: [.output]))

        XCTAssertEqual(try graph.check().passes, ["test card"])
    }

    // MARK: Versions

    func testAReadMeansTheVersionItNamesNotTheLast() throws {
        var graph = DirectPassGraph()
        let picture = graph.makeTexture("picture")
        graph.addPass(pass("first", writes: [picture.version(1)]))
        graph.addPass(pass("second", reads: [picture.version(1)], writes: [picture.version(2)]))
        graph.addPass(pass("compare", reads: [picture.version(1), picture.version(2)], writes: [.output]))
        let plan = try DirectPassPlan(graph: graph, width: 64, height: 48, outputFormat: .bgra8Unorm_srgb)

        XCTAssertEqual(plan.steps, [.host(0), .host(1), .host(2)])
        let first = try XCTUnwrap(plan.slots[picture.version(1)])
        let second = try XCTUnwrap(plan.slots[picture.version(2)])
        XCTAssertNotEqual(first, second, "the second write leaves the first in place while it is still read")
    }

    func testVersionsWithApartLivesShareATexture() throws {
        var graph = DirectPassGraph()
        let picture = graph.makeTexture("picture")
        graph.addPass(pass("first", writes: [picture.version(1)]))
        for number in 2...6 {
            graph.addPass(pass("step \(number)", reads: [picture.version(number - 1)],
                               writes: [picture.version(number)]))
        }
        graph.addPass(pass("show", reads: [picture.version(6)], writes: [.output]))

        XCTAssertEqual(try graph.check().textureCount, 2, "a chain goes back and forth between two")
    }

    func testTexturesOfAnotherScaleOrFormatAreNotShared() throws {
        var graph = DirectPassGraph()
        let full = graph.makeTexture("full")
        let half = graph.makeTexture("half", scale: 0.5)
        let float = graph.makeTexture("float", format: .rgba16Float)
        graph.addPass(pass("a", writes: [full.version(1)]))
        graph.addPass(pass("b", reads: [full.version(1)], writes: [half.version(1)]))
        graph.addPass(pass("c", reads: [half.version(1)], writes: [float.version(1)]))
        graph.addPass(pass("show", reads: [float.version(1)], writes: [.output]))
        let plan = try DirectPassPlan(graph: graph, width: 65, height: 1, outputFormat: .bgra8Unorm_srgb)

        XCTAssertEqual(plan.slotDescriptors.count, 3)
        let descriptor = plan.slotDescriptors[try XCTUnwrap(plan.slots[half.version(1)])]
        XCTAssertEqual([descriptor.width, descriptor.height], [33, 1], "rounded, and never empty")
    }

    // MARK: Faults

    func testAReadNobodyWroteIsRejectedEvenInAnUnusedPass() {
        var graph = DirectPassGraph()
        let texture = graph.makeTexture("bloom")
        graph.addPass(pass("mix", reads: [.sceneColor, texture.version(1)], writes: [.output]))
        assertRejected(graph, as: .missingProducer(pass: "mix", resource: "bloom version 1"))

        graph = DirectPassGraph()
        let other = graph.makeTexture("bloom")
        graph.addPass(pass("blur", writes: [other.version(1)]))
        graph.addPass(pass("optional", reads: [other.version(2)], writes: [other.version(3)]))
        assertRejected(graph, as: .missingProducer(pass: "optional", resource: "bloom version 2"))
    }

    func testCyclesAreRejectedAndNamedWithoutWhatOnlyWaitsForThem() {
        var graph = DirectPassGraph()
        let a = graph.makeTexture("a")
        let b = graph.makeTexture("b")
        graph.addPass(pass("before", reads: [.sceneColor], writes: [a.version(2)]))
        graph.addPass(pass("one", reads: [b.version(1), a.version(2)], writes: [a.version(1)]))
        graph.addPass(pass("two", reads: [a.version(1)], writes: [b.version(1)]))
        graph.addPass(pass("show", reads: [b.version(1)], writes: [.output]))
        assertRejected(graph, as: .cycle(passes: ["one", "two"]))

        graph = DirectPassGraph()
        let own = graph.makeTexture("own")
        graph.addPass(pass("itself", reads: [own.version(1)], writes: [own.version(1), .output]))
        assertRejected(graph, as: .cycle(passes: ["itself"]))
    }

    func testTexturesOfAnotherGraphAreRejected() {
        var other = DirectPassGraph()
        let foreign = other.makeTexture("bloom")
        var graph = DirectPassGraph()
        _ = graph.makeTexture("bloom")
        graph.addPass(pass("mix", reads: [foreign.version(1)], writes: [.output]))
        assertRejected(graph, as: .foreignTexture(pass: "mix", resource: "bloom version 1"))

        // Copies of one graph that went apart are two graphs as well.
        let original = DirectPassGraph()
        var (left, right) = (original, original)
        let leftTexture = left.makeTexture("same")
        _ = right.makeTexture("same")
        right.addPass(pass("draw", writes: [leftTexture.version(1)]))
        assertRejected(right, as: .foreignTexture(pass: "draw", resource: "same version 1"))
    }

    func testEachVersionHasOneProducer() {
        var graph = DirectPassGraph()
        let texture = graph.makeTexture("bloom")
        graph.addPass(pass("a", writes: [texture.version(1)]))
        graph.addPass(pass("b", writes: [texture.version(1)]))
        assertRejected(graph, as: .severalProducers(resource: "bloom version 1", passes: ["a", "b"]))

        graph = DirectPassGraph()
        graph.addPass(pass("a", writes: [.output]))
        graph.addPass(pass("b", writes: [.output]))
        assertRejected(graph, as: .severalProducers(resource: "output", passes: ["a", "b"]))

        graph = DirectPassGraph()
        graph.addPass(pass("a", writes: [.sceneColor]))
        assertRejected(graph, as: .severalProducers(resource: "scene color", passes: ["stock geometry", "a"]))
    }

    func testImpossibleTargetsAreRejected() {
        var graph = DirectPassGraph()
        graph.addPass(pass("a", reads: [.output], writes: [.output]))
        assertRejected(graph, as: .outputIsWriteOnly(pass: "a"))

        graph = DirectPassGraph()
        graph.addPass(pass("a", reads: [.sceneColor], writes: []))
        assertRejected(graph, as: .writesNothing(pass: "a"))

        graph = DirectPassGraph()
        let half = graph.makeTexture("half", scale: 0.5)
        graph.addPass(pass("a", writes: [.output, half.version(1)]))
        assertRejected(graph, as: .unequalTargetSizes(pass: "a"))

        graph = DirectPassGraph()
        let many = graph.makeTexture("many")
        graph.addPass(pass("a", writes: (1...9).map { many.version($0) }))
        assertRejected(graph, as: .tooManyTargets(pass: "a"))

        for scale in [0, -1, 1.5, Float.nan] {
            graph = DirectPassGraph()
            _ = graph.makeTexture("odd", scale: scale)
            assertRejected(graph, as: .invalidScale(texture: "odd"))
        }
    }
}

import Metal
import XCTest
@testable import AtomicBase

/// Per-mesh rasterizer depth bias (`renderer.mesh_depth_bias`): a flat mesh on or just behind another
/// wins the camera's depth test when biased, loses it when not, and neither breaks batching for
/// unbiased meshes nor reaches meshes drawn after it.
@MainActor
final class MeshDepthBiasTests: XCTestCase {
    /// Side of the square test render, in pixels.
    private static let renderSize = 64

    /// Distance between the floor and a decal placed behind it in the gap test: 0.1 mm.
    private static let decalGap: Float = 0.0001

    /// A bias that bridges ``decalGap`` head-on at two metres with the default 0.1 near plane (the
    /// gap is about 42 depth steps there).
    private static let gapBias = MeshDepthBias(constant: 256, slopeScale: 1)

    /// Side of the floor and decal quads: wide enough to fill the frame from the grazing view.
    private static let quadSize: Float = 40

    /// Colour of the floor quad.
    private static let floorColor = Vector3(1, 0, 0)

    /// Colour of the decal quad.
    private static let decalColor = Vector3(0, 1, 0)

    // MARK: - Raster

    /// Coplanar quads: without a bias the draw order decides, with ``MeshDepthBias/decal`` the decal
    /// wins whatever the order, head-on and at a grazing angle.
    func testBiasedCoplanarDecalWinsInEitherOrder() async throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Metal unavailable") }
        let renderer = try MetalRenderer()

        for view in [CameraView.headOn, .grazing] {
            for decalFirst in [false, true] {
                let coverage = try await Self.decalCoverage(
                    view: view, decalFirst: decalFirst, decalOffset: 0, bias: .decal, renderer: renderer)
                XCTAssertEqual(coverage.decal, 1, accuracy: 0.001,
                               "\(view), decal \(decalFirst ? "first" : "second"): the biased decal must cover "
                               + "the whole sample (\(coverage))")
            }
        }
    }

    /// A decal a tenth of a millimetre behind the floor: hidden without a bias, on top with one.
    func testBiasBringsADecalBehindTheFloorToTheFront() async throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Metal unavailable") }
        let renderer = try MetalRenderer()

        for decalFirst in [false, true] {
            let unbiased = try await Self.decalCoverage(
                view: .headOn, decalFirst: decalFirst, decalOffset: -Self.decalGap, bias: .none, renderer: renderer)
            XCTAssertEqual(unbiased.floor, 1, accuracy: 0.001,
                           "without a bias the floor in front must hide the decal (\(unbiased))")

            let biased = try await Self.decalCoverage(
                view: .headOn, decalFirst: decalFirst, decalOffset: -Self.decalGap, bias: Self.gapBias,
                renderer: renderer)
            XCTAssertEqual(biased.decal, 1, accuracy: 0.001,
                           "with a bias the decal must draw over the floor (\(biased))")
        }
    }

    /// The bias stays on its mesh: an unbiased mesh drawn after a biased one at the same depth still
    /// resolves by draw order, and an unbiased floor behind an unbiased quad stays hidden.
    func testBiasDoesNotLeakToMeshesDrawnAfterIt() async throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Metal unavailable") }
        let renderer = try MetalRenderer()
        let scene = Self.makeScene(view: .headOn)
        let cameraNode = try XCTUnwrap(scene.activeCamera)
        // A biased decal far off to the side, then an unbiased front quad and the floor behind it.
        scene.addMesh(name: "Side decal", mesh: Primitives.quad(size: 0.1),
                      material: BasicMaterial(color: Vector3(0, 0, 1), lightingEnabled: false),
                      position: Vector3(10, 0, 0), depthBias: Self.gapBias)
        scene.addMesh(name: "Front", mesh: Primitives.quad(size: 8),
                      material: BasicMaterial(color: Self.floorColor, lightingEnabled: false))
        scene.addMesh(name: "Behind", mesh: Primitives.quad(size: 8),
                      material: BasicMaterial(color: Self.decalColor, lightingEnabled: false),
                      position: Vector3(0, 0, -Self.decalGap))

        let rendered = await renderer.renderImage(
            scene: scene, camera: cameraNode,
            size: CGSize(width: Self.renderSize, height: Self.renderSize), supersampleFactor: 1)
        let coverage = Self.coverage(of: try XCTUnwrap(rendered))
        XCTAssertEqual(coverage.floor, 1, accuracy: 0.001,
                       "the unbiased front quad must hide the unbiased quad behind it (\(coverage))")
    }

    // MARK: - Collection and batching

    /// The component value reaches the frame snapshot, and changing it is seen on the next collect.
    func testComponentBiasReachesTheFrameSnapshot() throws {
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 2), lookAt: .zero)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        let node = scene.addMesh(name: "Decal", mesh: Primitives.quad(size: 1), material: BasicMaterial())
        let component = try XCTUnwrap(node.getComponent(MeshComponent.self))
        let collector = SceneRenderCollector()
        collector.useSpatialIndex = true

        let unbiased = collector.collect(scene: scene, camera: camera)
        XCTAssertEqual(unbiased.renderItems.map(\.depthBias), [.none])

        component.depthBias = .decal
        let biased = collector.collect(scene: scene, camera: camera)
        XCTAssertEqual(biased.renderItems.map(\.depthBias), [.decal])
        let store = RasterRenderItemStore(items: biased.renderItems)
        XCTAssertEqual(store.map(\.depthBias), [.decal])
        XCTAssertEqual(store.hot.map(\.depthBias), [.decal])
    }

    /// An instance set carries its bias onto every cluster it emits.
    func testInstanceSetBiasReachesItsItems() throws {
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 4), lookAt: .zero)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        let node = Node(name: "Rugs")
        let set = InstanceSetComponent(
            mesh: Primitives.quad(size: 0.5), material: BasicMaterial(),
            transforms: [.identity(), .translation(Vector3(1, 0, 0))])
        set.depthBias = .decal
        node.addComponent(set)
        scene.root.addChild(node)

        let submission = SceneRenderCollector().collect(scene: scene, camera: camera)
        XCTAssertFalse(submission.renderItems.isEmpty)
        XCTAssertTrue(submission.renderItems.allSatisfy { $0.depthBias == .decal })
    }

    /// Unbiased meshes keep batching together; a biased run splits off and batches on its own.
    func testBatchingSplitsOnlyAtABiasChange() {
        let mesh = Primitives.cube()
        let material = BasicMaterial()
        let items = [MeshDepthBias.none, .none, .decal, .decal].enumerated().map { index, bias in
            Self.makeHot(mesh: mesh, material: material, depthBias: bias, instanceBufferIndex: index)
        }

        let plan = RasterInstanceBatchPlanner.makePlan(items: items)
        XCTAssertEqual(plan.runs.map(\.itemRange), [0..<2, 2..<4])
        XCTAssertEqual(plan.runs.map(\.mode), [.instanced, .instanced])
        XCTAssertEqual(plan.runs.map(\.key.depthBias), [.none, .decal])
    }

    // MARK: - Value

    /// Non-finite terms are dropped, the clamp is a magnitude, and `isNone` ignores the clamp.
    func testValueSanitizesItsTerms() {
        let bias = MeshDepthBias(constant: .nan, slopeScale: .infinity, clamp: -0.01)
        XCTAssertEqual(bias.constant, 0)
        XCTAssertEqual(bias.slopeScale, 0)
        XCTAssertEqual(bias.clamp, 0.01)
        XCTAssertTrue(bias.isNone)

        var edited = MeshDepthBias.decal
        edited.slopeScale = -.infinity
        XCTAssertEqual(edited.slopeScale, 0)
        XCTAssertFalse(edited.isNone)
        XCTAssertTrue(MeshDepthBias.none.isNone)
    }

    // MARK: - Helpers

    /// Where the test camera looks from.
    private enum CameraView: CustomStringConvertible {
        /// Straight at the quads, where only the constant term counts.
        case headOn
        /// About 17° above the quads' plane, where the slope term dominates.
        case grazing

        var description: String { self == .headOn ? "head-on" : "grazing" }

        var position: Vector3 { self == .headOn ? Vector3(0, 0, 2) : Vector3(0, -1.9, 0.6) }
    }

    /// Fractions of the sampled pixels showing the floor and the decal.
    private struct Coverage: CustomStringConvertible {
        var floor: Double
        var decal: Double

        var description: String { String(format: "floor %.3f, decal %.3f", floor, decal) }
    }

    /// An empty unlit scene on black with the camera at `view`.
    private static func makeScene(view: CameraView) -> Scene {
        let scene = Scene(environment: SceneEnvironment(
            background: .color(Vector3(0, 0, 0), colorEncoding: .linear),
            ambientLight: .none))
        _ = scene.addCamera(position: view.position, lookAt: .zero, fov: 50)
        return scene
    }

    /// Renders a red floor and a green decal quad `decalOffset` along the floor's normal, the decal
    /// biased by `bias`, and reports which of them the centre of the frame shows. Both are unlit, so a
    /// pixel names the surface that won the depth test.
    private static func decalCoverage(
        view: CameraView,
        decalFirst: Bool,
        decalOffset: Float,
        bias: MeshDepthBias,
        renderer: MetalRenderer
    ) async throws -> Coverage {
        let scene = makeScene(view: view)
        let cameraNode = try XCTUnwrap(scene.activeCamera)
        let floor = BasicMaterial(color: floorColor, lightingEnabled: false)
        let decal = BasicMaterial(color: decalColor, lightingEnabled: false)
        func addFloor() {
            scene.addMesh(name: "Floor", mesh: Primitives.quad(size: quadSize), material: floor)
        }
        func addDecal() {
            scene.addMesh(name: "Decal", mesh: Primitives.quad(size: quadSize), material: decal,
                          position: Vector3(0, 0, decalOffset), depthBias: bias)
        }
        if decalFirst { addDecal(); addFloor() } else { addFloor(); addDecal() }

        let rendered = await renderer.renderImage(
            scene: scene, camera: cameraNode,
            size: CGSize(width: renderSize, height: renderSize), supersampleFactor: 1)
        return coverage(of: try XCTUnwrap(rendered))
    }

    /// Classifies every pixel of the centre half of `image` as floor (red-dominant) or decal
    /// (green-dominant).
    private static func coverage(of image: RenderedImage) -> Coverage {
        var floorPixels = 0
        var decalPixels = 0
        var total = 0
        for y in (image.height / 4)..<(image.height * 3 / 4) {
            for x in (image.width / 4)..<(image.width * 3 / 4) {
                let base = (y * image.width + x) * 4
                let red = Int(image.rgba8Pixels[base])
                let green = Int(image.rgba8Pixels[base + 1])
                if red > green * 2 && red > 20 { floorPixels += 1 }
                if green > red * 2 && green > 20 { decalPixels += 1 }
                total += 1
            }
        }
        return Coverage(floor: Double(floorPixels) / Double(total), decal: Double(decalPixels) / Double(total))
    }

    /// A batch-eligible hot item for the planner, as the collector would emit it.
    private static func makeHot(
        mesh: Mesh,
        material: any Material,
        depthBias: MeshDepthBias,
        instanceBufferIndex: Int
    ) -> RasterRenderItemHot {
        let node = Node(name: "Item")
        var item = RenderItem(
            node: node,
            mesh: mesh,
            material: material,
            worldMatrix: node.worldMatrix,
            normalMatrix: node.worldNormalMatrix,
            worldBounds: mesh.bounds,
            depthBias: depthBias
        )
        item.materialIdentitySlot = 1
        item.isInstanceBatchEligible = true
        return RasterRenderItemHot(
            item: item, material: RasterMaterialSnapshot(material: material), coldIndex: instanceBufferIndex)
    }
}

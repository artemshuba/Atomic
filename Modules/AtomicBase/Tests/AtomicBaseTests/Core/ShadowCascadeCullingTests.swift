import XCTest
@testable import AtomicBase

/// Directional cascades draw only the casters whose bounds reach their light volume, and the shadow
/// maps — so the image — stay exactly what drawing every caster into every cascade produced.
@MainActor
final class ShadowCascadeCullingTests: XCTestCase {
    /// A street-level view over a wide field of posts, as a town is: the near cascade covers a few
    /// metres, the far one the whole field.
    private func makeScene() -> (Scene, Node) {
        let scene = Scene(environment: SceneEnvironment(
            background: .color(Vector3(0.4, 0.5, 0.6), colorEncoding: .linear),
            ambientLight: .color(Vector3(0.12, 0.12, 0.14))
        ))
        let camera = scene.addCamera(position: Vector3(0, 1.7, 0), lookAt: Vector3(0, 1.2, -20), fov: 60,
                                     near: 0.1, far: 120)
        let sun = scene.addLight(name: "Sun", type: .directional, color: Vector3(1, 0.95, 0.9), intensity: 3,
                                 castsShadows: true, position: Vector3(30, 40, 10))
        sun.lookAt(target: .zero)
        scene.addMesh(name: "Ground", mesh: Primitives.plane(width: 240, depth: 240),
                      material: BasicMaterial(color: Vector3(0.5, 0.55, 0.5)), castsShadows: false)
        let post = Primitives.cube(size: 1)
        let material = BasicMaterial(color: Vector3(0.7, 0.4, 0.25), roughness: 0.7)
        for x in stride(from: -60, through: 60, by: 6) {
            for z in stride(from: -100, through: 20, by: 6) {
                let node = scene.addMesh(name: "Post", mesh: post, material: material)
                node.position = Vector3(Float(x), 1.5, Float(z))
                node.scale = Vector3(0.6, 3, 0.6)
            }
        }
        return (scene, camera)
    }

    private func render(_ renderer: MetalRenderer, _ scene: Scene, _ camera: Node,
                        _ size: CGSize) async throws -> RenderedImage {
        let image = await renderer.renderImage(scene: scene, camera: camera, size: size, supersampleFactor: 1)
        return try XCTUnwrap(image)
    }

    func testCascadesSkipCastersOutsideTheirVolumeWithoutChangingTheImage() async throws {
        let renderer = try MetalRenderer()
        let (scene, camera) = makeScene()
        let size = CGSize(width: 192, height: 128)

        renderer.cullsShadowCastersPerCascade = false
        let all = try await render(renderer, scene, camera, size)
        let allStats = renderer.lastOffscreenRasterStats
        renderer.cullsShadowCastersPerCascade = true
        let culled = try await render(renderer, scene, camera, size)
        let culledStats = renderer.lastOffscreenRasterStats

        XCTAssertEqual(culled.rgba8Pixels, all.rgba8Pixels, "culling casters per cascade must not change the image")
        XCTAssertEqual(allStats.shadowCascadeCulledCasterCount, 0)
        XCTAssertGreaterThan(culledStats.shadowCascadeCulledCasterCount, 0)

        // The same holds on the scalar path, one draw per caster.
        renderer.usesInstancedShadowSubmission = false
        let scalar = try await render(renderer, scene, camera, size)
        let scalarStats = renderer.lastOffscreenRasterStats
        XCTAssertEqual(scalar.rgba8Pixels, all.rgba8Pixels)
        XCTAssertLessThan(scalarStats.shadowDrawCallCount, 441 * renderer.activeDirectionalCascades.count,
                          "scalar cascades draw fewer than every caster in every cascade")
    }

    func testCascadeCasterMaskKeepsCastersWithoutBoundsAndDropsNonCasters() {
        let inside = AxisAlignedBoundingBox(min: Vector3(-1, -1, -1), max: Vector3(1, 1, 1))
        let outside = AxisAlignedBoundingBox(min: Vector3(50, 50, 50), max: Vector3(51, 51, 51))
        let viewProjection = DirectionalShadowFitting.orthographic(left: -5, right: 5, bottom: -5, top: 5,
                                                                   near: -5, far: 5)
        let glass = BasicMaterial(color: Vector3(1, 1, 1), transmission: 0.8)
        func item(_ bounds: AxisAlignedBoundingBox?, casts: Bool) -> RasterRenderItemHot {
            let node = Node(name: "Item")
            let material: (any Material)? = casts ? nil : glass
            let item = RenderItem(node: node, mesh: Primitives.cube(size: 1), material: material,
                                  worldMatrix: node.worldMatrix, normalMatrix: node.worldNormalMatrix,
                                  worldBounds: bounds, renderLayer: .main, ignoresClipPlane: false)
            return RasterRenderItemHot(item: item, material: RasterMaterialSnapshot(material: material), coldIndex: 0)
        }
        var mask: [Bool] = []
        var stats = RendererStats()
        MetalShadowPass.fillCascadeCasters(
            items: [item(inside, casts: true), item(outside, casts: true), item(nil, casts: true),
                    item(inside, casts: false)],
            viewProjection: viewProjection, into: &mask, stats: &stats)
        XCTAssertEqual(mask, [true, false, true, false])
        XCTAssertEqual(stats.shadowCascadeCulledCasterCount, 1)
        MetalShadowPass.fillCascadeCasters(items: [item(outside, casts: true)], viewProjection: nil,
                                           into: &mask, stats: &stats)
        XCTAssertEqual(mask, [true], "without a projection every caster is drawn")
    }
}

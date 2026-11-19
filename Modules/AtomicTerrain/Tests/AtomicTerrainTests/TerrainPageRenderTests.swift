import AtomicBase
import AtomicTerrain
import AtomicTerrainCore
import CoreGraphics
import Foundation
import Metal
import Testing

/// A tilted plane: one normal everywhere, so vertex normals and the normal page must agree exactly.
private struct SlopeSource: TerrainHeightSource {
    func height(atX x: Double, z: Double) -> Float { Float(0.35 * x - 0.2 * z) }
}

@MainActor
struct TerrainPageRenderTests {
    private func render(pages: Bool) async throws -> [UInt8] {
        let scene = Scene(environment: SceneEnvironment(background: .color(Vector3(0, 0, 0), colorEncoding: .linear),
                                                        ambientLight: .none))
        let extent = TerrainExtent(origin: SIMD2(-32, -32), size: 64)
        var settings = TerrainComponent.Settings()
        settings.resolution = 9
        settings.poolCapacity = 8
        settings.maxLevel = 0
        settings.pageResolution = pages ? 16 : 0
        let terrain = TerrainComponent(source: SlopeSource(), extent: extent,
                                       material: BasicMaterial(color: Vector3(1, 1, 1), roughness: 1),
                                       settings: settings, executor: InlineTerrainPageExecutor())
        let ground = Node(name: "Terrain")
        ground.addComponent(terrain)
        scene.root.addChild(ground)
        let camera = scene.addCamera(position: Vector3(0, 60, 0.01), lookAt: .zero, fov: 30)
        // Light from the front-left above, so tilting the normal along either axis changes the shading.
        let sun = scene.addLight(name: "Sun", type: .directional, color: Vector3(1, 1, 1), intensity: 1,
                                 position: Vector3(-30, 40, 20))
        sun.lookAt(target: .zero)
        for _ in 0..<4 {
            terrain.update(viewpoint: TerrainViewpoint(position: SIMD3(0, 60, 0), verticalFieldOfView: 0.5,
                                                       viewportHeight: 64))
        }
        #expect(terrain.committedTiles == [.root])
        let renderer = try MetalRenderer()
        let image = try #require(await renderer.renderImage(scene: scene, camera: camera,
                                                            size: CGSize(width: 64, height: 64), supersampleFactor: 1))
        return Array(image.rgba8Pixels[(32 * 64 + 32) * 4..<(32 * 64 + 32) * 4 + 3])
    }

    /// The normal page's frame (red +X, green +Z, blue up) must match the engine's tangent frame for
    /// a tile's UVs: lit through the page, a slope shades as it does with geometric vertex normals.
    @Test func theNormalPageShadesLikeGeometricNormals() async throws {
        guard MTLCreateSystemDefaultDevice() != nil else { return }
        let geometric = try await render(pages: false)
        let paged = try await render(pages: true)
        #expect(geometric[0] > 20, "the slope is lit (got \(geometric))")
        for channel in 0..<3 {
            #expect(abs(Int(geometric[channel]) - Int(paged[channel])) <= 3,
                    "page \(paged) against vertex normals \(geometric)")
        }
    }
}

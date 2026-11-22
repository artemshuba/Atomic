import simd
import XCTest
@testable import AtomicBase

/// Lighting channels (`LightingChannels`): a light lights a mesh only when they share a channel.
///
/// Two floor tiles side by side under one light. The scene has no ambient, so a tile the light does
/// not reach renders black. Before channels existed both tiles were lit whatever the masks said.
@MainActor
final class LightingChannelsTests: XCTestCase {
    private static let imageSize = 64

    func testChannelEncoding() {
        XCTAssertEqual(LightingChannels.all.shaderValue, 0, "every channel encodes as zero, the uniforms' default")
        XCTAssertEqual(LightingChannels.channel(0).shaderValue, 1)
        XCTAssertEqual(LightingChannels.channel(23).shaderValue, Float(1 << 23))
        XCTAssertEqual(LightingChannels([]).shaderValue, Float(1 << 24), "the empty set shares no channel")
        XCTAssertEqual(LightingChannels.channel(24), [], "only 24 channels exist")
        XCTAssertTrue(LightingChannels.channel(3).reaches(.all))
        XCTAssertFalse(LightingChannels.channel(3).reaches(.channel(4)))
    }

    func testALightLightsOnlyTheMeshesOfItsChannels() async throws {
        let (left, right) = try await renderTiles(
            light: .channel(1), leftTile: .channel(1), rightTile: .channel(2), lightType: .point)

        XCTAssertGreaterThan(left, 20, "the tile sharing the light's channel is lit")
        XCTAssertLessThan(right, 2, "the tile in another channel stays black")
    }

    func testAnAreaLightKeepsToItsChannel() async throws {
        let (left, right) = try await renderTiles(
            light: .channel(0), leftTile: .channel(5), rightTile: .channel(0), lightType: .area)

        XCTAssertLessThan(left, 2)
        XCTAssertGreaterThan(right, 20)
    }

    func testDefaultChannelsLightEverything() async throws {
        let (left, right) = try await renderTiles(light: .all, leftTile: .all, rightTile: .channel(7), lightType: .point)

        XCTAssertGreaterThan(left, 20)
        XCTAssertGreaterThan(right, 20, "a light in every channel reaches a mesh in any one")
    }

    /// Items differing only in channels never share an instanced draw: one draw carries one payload.
    func testChannelsSplitInstanceBatches() {
        let mesh = Primitives.cube(size: 1)
        let material = BasicMaterial(color: Vector3(0.5, 0.5, 0.5))
        func key(_ channels: LightingChannels) -> RasterInstanceBatchKey {
            var item = RenderItem(node: Node(name: "Tile"), mesh: mesh, material: material,
                                  worldMatrix: .identity(), normalMatrix: simd_float3x3(1),
                                  worldBounds: nil)
            item.lightingChannels = channels
            return RasterInstanceBatchKey(item: RasterRenderItemHot(
                item: item, material: RasterMaterialSnapshot(material: material), coldIndex: 0))
        }

        XCTAssertEqual(key(.channel(1)), key(.channel(1)))
        XCTAssertNotEqual(key(.channel(1)), key(.channel(2)))
    }

    // MARK: - Fixture

    /// Mean brightness (0–255) of the left and right halves of two lit tiles seen from above.
    private func renderTiles(light lightChannels: LightingChannels,
                             leftTile: LightingChannels,
                             rightTile: LightingChannels,
                             lightType: LightType) async throws -> (left: Float, right: Float) {
        let renderer = try MetalRenderer()
        let scene = Scene(environment: SceneEnvironment(background: .color(Vector3(0, 0, 0)), ambientLight: .none))
        let camera = scene.addCamera(position: Vector3(0, 4, 0.01), lookAt: .zero, fov: 60)
        let material = BasicMaterial(color: Vector3(0.7, 0.7, 0.7), colorEncoding: .linear)
        for (x, channels) in [(Float(-1), leftTile), (Float(1), rightTile)] {
            let tile = scene.addMesh(name: "Tile", mesh: Primitives.plane(width: 1.9, depth: 3), material: material,
                                     position: Vector3(x, 0, 0))
            tile.getComponent(MeshComponent.self)?.lightingChannels = channels
        }
        let lightNode = scene.addLight(type: lightType, intensity: lightType == .area ? 3 : 6, range: 10,
                                       areaWidth: 3, areaHeight: 3, position: Vector3(0, 1.5, 0))
        if lightType == .area {
            lightNode.lookAt(target: Vector3(0, -1, 0), up: Vector3(0, 0, 1))
        }
        lightNode.getComponent(LightComponent.self)?.lightingChannels = lightChannels

        let rendered = await renderer.renderImage(
            scene: scene, camera: camera,
            size: CGSize(width: Self.imageSize, height: Self.imageSize), supersampleFactor: 1)
        let image = try XCTUnwrap(rendered)
        var left: Float = 0
        var right: Float = 0
        for y in 0..<image.height {
            for x in 0..<image.width {
                let index = (y * image.width + x) * 4
                let value = Float(image.rgba8Pixels[index + 1])
                if x < image.width / 2 - 2 {
                    left += value
                } else if x > image.width / 2 + 2 {
                    right += value
                }
            }
        }
        let half = Float(image.height * (image.width / 2 - 2))
        return (left / half, right / half)
    }
}

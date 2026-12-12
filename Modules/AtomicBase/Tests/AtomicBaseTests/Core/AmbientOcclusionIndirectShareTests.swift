import CoreGraphics
import Metal
import XCTest
@testable import AtomicBase

/// Screen-space AO stands for occluded ambient light, so the post composite darkens only the share of a pixel
/// that is ambient / environment light: emission and direct light keep their value in its creases.
@MainActor
final class AmbientOcclusionIndirectShareTests: XCTestCase {
    /// Side of the rendered square, pixels.
    private static let side = 96
    /// Rows and columns of the floor strip hugging the block's near face, where AO is strongest.
    private static let crease = (rows: 56..<62, columns: 36..<60)

    func testAmbientOcclusionLeavesEmissionAlone() async throws {
        for technique in [RendererAmbientOcclusionTechnique.ssao, .gtao] {
            let off = try await creaseRed(floor: .emissive, technique: technique, aoEnabled: false)
            let on = try await creaseRed(floor: .emissive, technique: technique, aoEnabled: true)
            XCTAssertEqual(on, off, accuracy: 1, "\(technique): an emissive floor glows the same in a crease")
        }
    }

    func testAmbientOcclusionLeavesDirectLightAlone() async throws {
        let off = try await creaseRed(floor: .sunlit, technique: .gtao, aoEnabled: false)
        let on = try await creaseRed(floor: .sunlit, technique: .gtao, aoEnabled: true)
        XCTAssertEqual(on, off, accuracy: 1, "a floor lit only by the sun keeps its light in a crease")
    }

    func testAmbientOcclusionStillDarkensAmbientLight() async throws {
        let off = try await creaseRed(floor: .ambient, technique: .gtao, aoEnabled: false)
        let on = try await creaseRed(floor: .ambient, technique: .gtao, aoEnabled: true)
        XCTAssertLessThan(on, off - 5, "a floor lit by the environment darkens in a crease")
    }

    // MARK: - Scene

    private enum FloorLighting {
        case emissive
        case sunlit
        case ambient
    }

    /// Mean red of the floor strip beside a block, rendered with post processing (where AO applies).
    private func creaseRed(floor lighting: FloorLighting, technique: RendererAmbientOcclusionTechnique,
                           aoEnabled: Bool) async throws -> Double {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Metal device unavailable") }
        let ambient: SceneAmbientLight = lighting == .ambient ? .color(Vector3(0.5, 0.5, 0.5)) : .none
        let scene = Scene(environment: SceneEnvironment(
            background: .color(.zero, colorEncoding: .linear), ambientLight: ambient))
        let floor = BasicMaterial(color: Vector3(1, 1, 1), colorEncoding: .linear)
        floor.surface.specularStrength = 0
        floor.surface.roughness = 1
        switch lighting {
        case .emissive:
            floor.lightingEnabled = false
            floor.color = Vector3(0.5, 0.5, 0.5)
        case .sunlit:
            scene.addLight(name: "Sun", type: .directional, intensity: 0.5, rotation: Vector3(-.pi / 2, 0, 0))
        case .ambient:
            break
        }
        scene.addMesh(name: "Floor", mesh: Primitives.plane(width: 10, depth: 10), material: floor)
        let block = BasicMaterial(color: Vector3(0.5, 0.5, 0.5), colorEncoding: .linear)
        scene.addMesh(name: "Block", mesh: Primitives.cube(size: 1), material: block,
                      position: Vector3(0, 0.5, -0.3))
        let camera = scene.addCamera(position: Vector3(0, 2.2, 2.4), lookAt: Vector3(0, 0, 0), fov: 40,
                                     near: 0.05, far: 30)

        let renderer = try MetalRenderer()
        renderer.renderMode = .realtime
        renderer.toneMappingMode = .none
        renderer.exposure = 0
        renderer.bloom = RendererBloomSettings(isEnabled: false)
        renderer.colorGrading = RendererColorGradeSettings(isEnabled: false)
        renderer.ambientOcclusion = RendererAmbientOcclusionSettings(
            isEnabled: aoEnabled, intensity: 1.5, radius: 12, technique: technique)
        let options = RenderImageOptions(supersampleFactor: 1, includesPostProcessing: true)
        let rendered = await renderer.renderImage(
            scene: scene, camera: camera, size: CGSize(width: Self.side, height: Self.side), options: options)
        let image = try XCTUnwrap(rendered)

        var sum = 0.0
        for row in Self.crease.rows {
            for column in Self.crease.columns {
                sum += Double(image.rgba8Pixels[(row * image.width + column) * 4])
            }
        }
        return sum / Double(Self.crease.rows.count * Self.crease.columns.count)
    }
}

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

    func testColoredIndirectLightDoesNotOccludeAnotherEmissionChannel() async throws {
        for live in [false, true] {
            let off = try await creaseRed(floor: .mixed, technique: .gtao, aoEnabled: false, live: live)
            let on = try await creaseRed(floor: .mixed, technique: .gtao, aoEnabled: true, live: live)
            let green = try await creaseRed(floor: .mixed, technique: .gtao, aoEnabled: true, live: live, channel: 1)
            XCTAssertEqual(off, 188, accuracy: 2)
            XCTAssertEqual(on, off, accuracy: 1, "red comes only from emission")
            XCTAssertLessThan(green, off - 3, "green comes only from the environment")
        }
    }

    // A black pane or absorbing medium dims the emissive floor, but it cannot turn that
    // emission into indirect light. Blending coverage into the AO code gives it a false tint.
    private enum Overlay: CaseIterable { case glass, volume }

    func testGlassAndVolumePreserveOpaqueAOCode() async throws {
        for overlay in Overlay.allCases {
            let off = try await creaseRed(floor: .emissive, technique: .gtao, aoEnabled: false,
                                          live: true, overlay: overlay)
            XCTAssertLessThan(off, 180, "The overlay must actually attenuate the floor")
            XCTAssertGreaterThan(off, 50)
            for channel in 0..<3 {
                let on = try await creaseRed(floor: .emissive, technique: .gtao, aoEnabled: true,
                                             live: true, channel: channel, overlay: overlay)
                XCTAssertEqual(on, off, accuracy: 1, "\(overlay), channel \(channel)")
            }
        }
    }

    // MARK: - Scene

    private enum FloorLighting {
        case emissive
        case mixed
        case sunlit
        case ambient
    }

    /// Mean red of the floor strip beside a block, rendered with post processing (where AO applies).
    private func creaseRed(floor lighting: FloorLighting, technique: RendererAmbientOcclusionTechnique,
                           aoEnabled: Bool, live: Bool = false, channel: Int = 0,
                           overlay: Overlay? = nil) async throws -> Double {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Metal device unavailable") }
        let ambient: SceneAmbientLight = lighting == .ambient || lighting == .mixed ? .color(Vector3(0.5, 0.5, 0.5)) : .none
        let scene = Scene(environment: SceneEnvironment(
            background: .color(.zero, colorEncoding: .linear), ambientLight: ambient))
        let floor = BasicMaterial(color: Vector3(1, 1, 1), colorEncoding: .linear)
        floor.surface.specularStrength = 0
        floor.surface.roughness = 1
        switch lighting {
        case .emissive:
            floor.lightingEnabled = false
            floor.color = Vector3(0.5, 0.5, 0.5)
        case .mixed:
            floor.color = Vector3(0, 1, 0)
            floor.emissionColor = Vector3(1, 0, 0)
            floor.emissionStrength = 0.5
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
        switch overlay {
        case .glass:
            let source = try ShaderMaterialABISource.header() + """
            fragment float4 f_pane(ShaderMaterialVertex in [[stage_in]]) {
                return float4(0, 0, 0, 0.45);
            }
            """
            let library = try await renderer.device.makeLibrary(source: source, options: nil)
            try renderer.registerShaderMaterial(MetalShaderMaterialDefinition(
                shaderID: "test.pane", fragmentFunctionName: "f_pane", library: library))
            let pane = ShaderMaterial(shaderID: "test.pane", rasterBlendMode: .alphaBlend)
            scene.addMesh(name: "Pane", mesh: Primitives.plane(width: 8, depth: 8),
                          material: pane, position: Vector3(0, 1.5, 0))
        case .volume:
            renderer.volumetric = RendererVolumetricSettings(isEnabled: true, scattering: 0, absorption: 0.18)
        case nil: break
        }
        renderer.renderMode = .realtime
        renderer.toneMappingMode = .none
        renderer.exposure = 0
        renderer.bloom = RendererBloomSettings(isEnabled: false)
        renderer.colorGrading = RendererColorGradeSettings(isEnabled: false)
        renderer.ambientOcclusion = RendererAmbientOcclusionSettings(
            isEnabled: aoEnabled, intensity: 1.5, radius: 12, technique: technique)
        let options = RenderImageOptions(supersampleFactor: 1, includesPostProcessing: true)
        let size = CGSize(width: Self.side, height: Self.side)
        let rendered: RenderedImage?
        if live {
            renderer.antiAliasing = RendererAntiAliasingSettings(mode: .temporal)
            rendered = await renderer.renderAccumulatedImage(scene: scene, camera: camera, size: size, frames: 8)
        } else {
            rendered = await renderer.renderImage(scene: scene, camera: camera, size: size, options: options)
        }
        let image = try XCTUnwrap(rendered)

        var sum = 0.0
        for row in Self.crease.rows {
            for column in Self.crease.columns {
                sum += Double(image.rgba8Pixels[(row * image.width + column) * 4 + channel])
            }
        }
        return sum / Double(Self.crease.rows.count * Self.crease.columns.count)
    }
}

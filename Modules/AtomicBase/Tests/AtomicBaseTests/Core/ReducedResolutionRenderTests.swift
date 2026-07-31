import Metal
import XCTest
@testable import AtomicBase

/// Offscreen coverage of reduced-resolution shells. The default still path preserves historical full-resolution
/// behavior; beauty exports can opt into the flagged-shell split and reduced-target composite used live.
@MainActor
final class ReducedResolutionRenderTests: XCTestCase {
    private func makeShellLibrary(_ device: MTLDevice) throws -> MTLLibrary {
        let header = try ShaderMaterialABISource.header()
        let source = header + """

        fragment float4 f_reduced_shell(ShaderMaterialVertex in [[stage_in]],
                                        constant ShaderMaterialParameters& params [[buffer(5)]]) {
            return params.vector0;
        }
        """
        return try device.makeLibrary(source: source, options: nil)
    }

    private func greenAtCenter(
        reducedScale: Float?,
        honorsReducedResolutionMaterials: Bool = false,
        background: Vector3 = .zero,
        alpha: Float = 0.9
    ) async throws -> (r: Int, g: Int, b: Int) {
        let renderer = try MetalRenderer()
        renderer.bloom.isEnabled = true
        let library = try makeShellLibrary(renderer.device)
        try renderer.registerShaderMaterial(MetalShaderMaterialDefinition(
            shaderID: "atomic.test.reduced.shell",
            fragmentFunctionName: "f_reduced_shell",
            library: library
        ))

        let scene = Scene(environment: SceneEnvironment(background: .color(background), ambientLight: .none))
        let camera = scene.addCamera(position: Vector3(0, 0, 4), lookAt: .zero, fov: 60)
        let material = ShaderMaterial(
            shaderID: "atomic.test.reduced.shell",
            parameters: ShaderMaterialParameters([SIMD4<Float>(0, 1, 0, alpha)]),
            fallbackSurface: SurfaceProperties(baseColor: Vector3(0, 1, 0), transmission: 0.5),
            rasterBlendMode: .alphaBlend,
            reducedResolution: reducedScale.map {
                RendererReducedResolutionSettings(scale: $0, upsample: .bilinear)
            }
        )
        scene.addMesh(name: "Shell", mesh: Primitives.sphere(radius: 1.4), material: material)

        let imageCandidate = await renderer.renderImage(
            scene: scene,
            camera: camera,
            size: CGSize(width: 96, height: 96),
            options: RenderImageOptions(
                supersampleFactor: 1,
                honorsReducedResolutionMaterials: honorsReducedResolutionMaterials
            )
        )
        let image = try XCTUnwrap(imageCandidate)
        let index = (48 * image.width + 48) * 4
        return (
            Int(image.rgba8Pixels[index]),
            Int(image.rgba8Pixels[index + 1]),
            Int(image.rgba8Pixels[index + 2])
        )
    }

    func testReducedResolutionShellStillCompositesIntoScene() async throws {
        let reduced = try await greenAtCenter(
            reducedScale: 0.5,
            honorsReducedResolutionMaterials: true
        )
        XCTAssertGreaterThan(reduced.g, 40)
        XCTAssertGreaterThan(reduced.g, reduced.r)
        XCTAssertGreaterThan(reduced.g, reduced.b)

        let full = try await greenAtCenter(reducedScale: nil)
        XCTAssertGreaterThan(full.g, 40)

        let legacy = try await greenAtCenter(reducedScale: 0.5)
        XCTAssertGreaterThan(legacy.g, 40,
                             "default stills must retain historical full-resolution rendering")
    }

    func testReducedResolutionTransparentCoverageMatchesFullResolutionSourceOver() async throws {
        let background = Vector3(1, 0, 0)
        let reduced = try await greenAtCenter(
            reducedScale: 0.5,
            honorsReducedResolutionMaterials: true,
            background: background,
            alpha: 0.5
        )
        let full = try await greenAtCenter(
            reducedScale: nil,
            background: background,
            alpha: 0.5
        )

        XCTAssertEqual(reduced.r, full.r, accuracy: 4,
                       "reduced side-target alpha must contribute once, not a²")
        XCTAssertEqual(reduced.g, full.g, accuracy: 4)
        XCTAssertEqual(reduced.b, full.b, accuracy: 4)
    }

    func testReducedResolutionTransparentObjectIsOccludedByOpaqueForeground() async throws {
        let renderer = try MetalRenderer()
        renderer.bloom.isEnabled = true
        let library = try makeShellLibrary(renderer.device)
        try renderer.registerShaderMaterial(MetalShaderMaterialDefinition(
            shaderID: "atomic.test.reduced.occluded-shell",
            fragmentFunctionName: "f_reduced_shell",
            library: library
        ))

        let scene = Scene(environment: SceneEnvironment(
            background: .color(.zero, colorEncoding: .linear),
            ambientLight: .none
        ))
        let camera = scene.addCamera(position: Vector3(0, 0, 4), lookAt: .zero, fov: 60)
        scene.addMesh(
            name: "Reduced Behind",
            mesh: Primitives.cube(size: 2.6),
            material: ShaderMaterial(
                shaderID: "atomic.test.reduced.occluded-shell",
                parameters: ShaderMaterialParameters([SIMD4<Float>(0, 1, 0, 0.9)]),
                fallbackSurface: SurfaceProperties(baseColor: Vector3(0, 1, 0), transmission: 0.5),
                rasterBlendMode: .alphaBlend,
                reducedResolution: RendererReducedResolutionSettings(scale: 0.5)
            ),
            position: Vector3(0, 0, -1.6)
        )
        scene.addMesh(
            name: "Opaque Foreground",
            mesh: Primitives.cube(size: 1.2),
            material: BasicMaterial(
                color: Vector3(1, 0, 0),
                isEmissive: true,
                lightingEnabled: false
            ),
            position: Vector3(0, 0, 0.5)
        )

        let imageCandidate = await renderer.renderImage(
            scene: scene,
            camera: camera,
            size: CGSize(width: 96, height: 96),
            options: RenderImageOptions(
                supersampleFactor: 1,
                honorsReducedResolutionMaterials: true
            )
        )
        let image = try XCTUnwrap(imageCandidate)

        func pixel(_ x: Int, _ y: Int) -> (r: Int, g: Int, b: Int) {
            let index = (y * image.width + x) * 4
            return (
                Int(image.rgba8Pixels[index]),
                Int(image.rgba8Pixels[index + 1]),
                Int(image.rgba8Pixels[index + 2])
            )
        }

        let occludedCenter = pixel(48, 48)
        XCTAssertGreaterThan(occludedCenter.r, 150)
        XCTAssertLessThan(occludedCenter.g, 30)

        let foregroundSilhouette = pixel(31, 48)
        XCTAssertGreaterThan(foregroundSilhouette.r, 150)
        XCTAssertLessThan(foregroundSilhouette.g, 30)

        let visibleShell = pixel(23, 48)
        XCTAssertGreaterThan(visibleShell.g, 60)
        XCTAssertGreaterThan(visibleShell.g, visibleShell.r + 30)
    }

    func testLiveReducedResolutionPassDependsOnForwardAndLoadsOpaqueDepthSourceGuard() throws {
        let frameGraphSourceURL = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent("Sources/Metal/MetalFrameGraphBuilder.swift")
        let source = try String(contentsOf: frameGraphSourceURL, encoding: .utf8)

        let depthStart = try XCTUnwrap(source.range(of: "\"reducedResolutionOpaqueDepth\""))
        let transparentStart = try XCTUnwrap(source.range(
            of: "graph.addPass(\"reducedResolutionTransparent\"",
            range: depthStart.upperBound..<source.endIndex
        ))
        let compositeStart = try XCTUnwrap(source.range(
            of: "graph.addPass(\"reducedResolutionComposite\"",
            range: transparentStart.upperBound..<source.endIndex
        ))
        let depthNode = source[depthStart.lowerBound..<transparentStart.lowerBound]
        let transparentNode = source[transparentStart.lowerBound..<compositeStart.lowerBound]

        XCTAssertTrue(depthNode.contains("reads: [forwardDepthResource]"))
        XCTAssertTrue(depthNode.contains("writes: [reducedDepthResource]"))
        XCTAssertTrue(depthNode.contains("encodeDepthPrepass("))
        XCTAssertTrue(transparentNode.contains("reads: [reducedDepthResource]"))
        XCTAssertTrue(transparentNode.contains("rpd.depthAttachment.loadAction = .load"))
    }
}

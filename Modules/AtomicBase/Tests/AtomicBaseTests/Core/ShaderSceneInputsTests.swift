//
//  ShaderSceneInputsTests.swift
//  AtomicBaseTests
//
// Scene and sky inputs for shader materials: the sky packed
//  for each background, a transparent shader material that reads the opaque depth behind it in the
//  live frame, the placeholder flag elsewhere, the sky helper, and the copy only when a material
//  reads the depth.
//

import Foundation
import Metal
import simd
import XCTest
@testable import AtomicBase

@MainActor
final class ShaderSceneInputsTests: XCTestCase {
    private let size = CGSize(width: 64, height: 64)

    // MARK: - Sky packing

    func testSkyFollowsTheBackground() {
        func sky(_ background: SceneBackground, cube: Bool = false, lights: [RenderLight] = []) -> ShaderSkyUniforms {
            ShaderSkyUniforms(background: background, hasEnvironmentCube: cube, environmentIntensity: 1.5,
                              maxSpecularMip: 6, lights: lights, atmosphere: RendererAtmosphereSettings())
        }
        let procedural = sky(.proceduralSky(ProceduralSky(
            zenithColor: Vector3(0.1, 0.2, 0.3), horizonColor: Vector3(0.4, 0.5, 0.6),
            groundColor: Vector3(0.7, 0.8, 0.9), colorEncoding: .linear)))
        XCTAssertEqual(procedural.zenith, SIMD4<Float>(0.1, 0.2, 0.3, 1), "gradient kind with linear colours")
        XCTAssertEqual(procedural.horizon[SIMD3(0, 1, 2)], SIMD3<Float>(0.4, 0.5, 0.6))
        XCTAssertEqual(procedural.ground[SIMD3(0, 1, 2)], SIMD3<Float>(0.7, 0.8, 0.9))
        XCTAssertEqual(simd_length(procedural.sunDirection[SIMD3(0, 1, 2)]), 1, accuracy: 1e-5)
        XCTAssertGreaterThan(procedural.sunDirection.w, 1, "the glow exponent travels with the sun")

        let solid = sky(.color(Vector3(0.25, 0.5, 1), colorEncoding: .linear))
        XCTAssertEqual(solid.zenith, SIMD4<Float>(0.25, 0.5, 1, 1))
        XCTAssertEqual(solid.horizon[SIMD3(0, 1, 2)], solid.ground[SIMD3(0, 1, 2)], "a solid background is a flat gradient")
        XCTAssertEqual(solid.sunColor.w, 0)

        let cube = sky(.cubemap(url: URL(fileURLWithPath: "/tmp/sky.hdr")), cube: true)
        XCTAssertEqual(cube.zenith.w, 2)
        XCTAssertEqual(cube.horizon.w, 1.5, "the environment intensity")
        XCTAssertEqual(cube.ground.w, 6, "the highest mip")
        XCTAssertEqual(sky(.cubemap(url: URL(fileURLWithPath: "/tmp/sky.hdr")), cube: false), .none,
                       "no prefiltered cube yet: no sky rather than a placeholder cube")
        XCTAssertEqual(sky(.rendererDefault), .none)
    }

    // MARK: - Rendering

    /// A transparent shader material in front of a backdrop 5 m from the camera reads that distance from
    /// the opaque depth in the live frame (green), and sees the placeholder flag in the offscreen still,
    /// whose transparent surfaces draw in the opaque pass (blue).
    func testTransparentShaderMaterialReadsTheDepthBehindIt() async throws {
        let renderer = try MetalRenderer()
        try await renderer.prepare()
        try register(renderer, shaderID: "atomic.test.scene-depth", fragment: "f_scene_depth_probe")
        let (scene, camera) = Self.scene(shaderID: "atomic.test.scene-depth")
        XCTAssertTrue(renderer.forwardPass.transparentShaderMaterialsReadSceneDepth(
            in: RenderFrameSnapshot.make(scene: scene, camera: try XCTUnwrap(camera.getComponent(CameraComponent.self))),
            usesWeightedOIT: false, colorFormat: nil))

        let live = try Self.centre(await renderer.renderAccumulatedImage(scene: scene, camera: camera, size: size, frames: 1))
        XCTAssertGreaterThan(live.green, 150, "the depth behind must be the backdrop's 5 m (got \(live))")
        XCTAssertLessThan(live.red, 60, "got \(live)")
        XCTAssertLessThan(live.blue, 60, "the live transparent pass has the scene depth (got \(live))")

        let still = try Self.centre(await renderer.renderImage(scene: scene, camera: camera, size: size, supersampleFactor: 1))
        XCTAssertGreaterThan(still.blue, 150, "without the transparent pass the slot is a placeholder (got \(still))")
    }

    /// `atomic_sky_radiance` gives the procedural sky's ground colour straight down.
    func testSkyHelperEvaluatesTheProceduralSky() async throws {
        let renderer = try MetalRenderer()
        try register(renderer, shaderID: "atomic.test.sky", fragment: "f_sky_probe")
        let (scene, camera) = Self.scene(shaderID: "atomic.test.sky")
        scene.environment.background = .proceduralSky(ProceduralSky(
            zenithColor: Vector3(0.1, 0.2, 0.6), horizonColor: Vector3(0.5, 0.6, 0.7),
            groundColor: Vector3(0.3, 0.25, 0.2), colorEncoding: .linear))
        XCTAssertFalse(renderer.forwardPass.transparentShaderMaterialsReadSceneDepth(
            in: RenderFrameSnapshot.make(scene: scene, camera: try XCTUnwrap(camera.getComponent(CameraComponent.self))),
            usesWeightedOIT: false, colorFormat: nil),
            "a material that does not read texture(32) must not make the frame copy the depth")
        let probe = try Self.centre(await renderer.renderAccumulatedImage(scene: scene, camera: camera, size: size, frames: 1))
        XCTAssertGreaterThan(probe.green, 150, "got \(probe)")
        XCTAssertLessThan(probe.red, 60, "got \(probe)")
    }

    // MARK: - Helpers

    private struct Color: CustomStringConvertible {
        var red: Double, green: Double, blue: Double
        var description: String { String(format: "r%.0f g%.0f b%.0f", red, green, blue) }
    }

    private func register(_ renderer: MetalRenderer, shaderID: String, fragment: String) throws {
        let source = try ShaderMaterialABISource.header() + """

        fragment float4 f_scene_depth_probe(ShaderMaterialVertex in [[stage_in]],
                                            constant ShaderMaterialFrame& frame [[buffer(1)]],
                                            depth2d<float> sceneDepth [[texture(32)]]) {
            if (frame.sceneInputs.y < 0.5) { return float4(0.0, 0.0, 1.0, 1.0); }
            float behind = atomic_scene_distance_behind(in.position, sceneDepth, frame, -1.0);
            return abs(behind - 5.0) < 0.15 ? float4(0.0, 1.0, 0.0, 1.0) : float4(1.0, 0.0, 0.0, 1.0);
        }

        fragment float4 f_sky_probe(ShaderMaterialVertex in [[stage_in]],
                                    constant ShaderMaterialFrame& frame [[buffer(1)]],
                                    texturecube<float> environment [[texture(9)]],
                                    sampler environmentSampler [[sampler(0)]]) {
            float3 down = atomic_sky_radiance(float3(0.0, -1.0, 0.0), 0.0, frame, environment, environmentSampler);
            bool matches = frame.skyZenith.w == 1.0 && length(down - float3(0.3, 0.25, 0.2)) < 0.01;
            return matches ? float4(0.0, 1.0, 0.0, 1.0) : float4(1.0, 0.0, 0.0, 1.0);
        }
        """
        let library = try renderer.device.makeLibrary(source: source, options: nil)
        try renderer.registerShaderMaterial(MetalShaderMaterialDefinition(
            shaderID: shaderID, fragmentFunctionName: fragment, library: library))
    }

    /// An unlit grey backdrop 5 m in front of the camera behind a transparent shader-material quad.
    private static func scene(shaderID: String) -> (Scene, Node) {
        let scene = Scene(environment: SceneEnvironment(
            background: .color(Vector3(0, 0, 0), colorEncoding: .linear), ambientLight: .none))
        let camera = scene.addCamera(position: Vector3(0, 0, 2), lookAt: .zero, fov: 50)
        scene.addMesh(name: "Backdrop", mesh: Primitives.quad(size: 12),
                      material: BasicMaterial(color: Vector3(0.5, 0.5, 0.5), lightingEnabled: false),
                      position: Vector3(0, 0, -3))
        scene.addMesh(name: "Probe", mesh: Primitives.quad(size: 2), material: ShaderMaterial(
            shaderID: shaderID,
            fallbackSurface: SurfaceProperties(baseColor: Vector3(1, 0, 1), transmission: 0.5),
            rasterBlendMode: .alphaBlend))
        return (scene, camera)
    }

    /// Mean colour of the frame's middle.
    private static func centre(_ rendered: RenderedImage?) throws -> Color {
        let image = try XCTUnwrap(rendered)
        var r = 0.0, g = 0.0, b = 0.0, n = 0.0
        for y in (image.height * 3 / 8)..<(image.height * 5 / 8) {
            for x in (image.width * 3 / 8)..<(image.width * 5 / 8) {
                let base = (y * image.width + x) * 4
                r += Double(image.rgba8Pixels[base])
                g += Double(image.rgba8Pixels[base + 1])
                b += Double(image.rgba8Pixels[base + 2])
                n += 1
            }
        }
        return Color(red: r / n, green: g / n, blue: b / n)
    }
}

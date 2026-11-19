//
//  RadiusSubsurfaceTests.swift
//  AtomicBaseTests
//
// Radius-aware raster subsurface scattering: the radius in its
//  uniform lane, energy-conserving wrap on a sphere, light through a thin slab but not a thick block,
//  nothing through a body from a light without a shadow map, and radius zero unchanged.
//

import Foundation
import Metal
import XCTest
@testable import AtomicBase

@MainActor
final class RadiusSubsurfaceTests: XCTestCase {
    private let size = CGSize(width: 96, height: 96)
    private let skinColor = Vector3(0.9, 0.5, 0.4)

    // MARK: - Uniforms

    func testTheRadiusTravelsInTheReservedTransmissionLane() {
        XCTAssertEqual(MaterialUniforms.surface(subsurface: 0.5).transmissionOptions.w, 0,
                       "a material without a radius encodes exactly as before")
        XCTAssertEqual(MaterialUniforms.surface(subsurface: 0.5, subsurfaceRadius: 0.01).transmissionOptions.w,
                       0.01, accuracy: 1e-7)
        XCTAssertEqual(MaterialUniforms.surface(subsurfaceRadius: -1).transmissionOptions.w, 0)
    }

    // MARK: - Rendering

    /// A sphere lit from the side (+x): the radius-aware wrap takes light from the lit side and moves
    /// it past the terminator, so the lit side is no brighter than Lambert's while the band beyond the
    /// terminator lights up. The legacy term brightens the lit side too: it adds light.
    func testWrapMovesLightPastTheTerminatorWithoutAddingIt() async throws {
        let renderer = try MetalRenderer()
        // Measured in linear light: tone mapping and sRGB are concave and would reward any spreading.
        renderer.toneMappingMode = .none
        func sphere(subsurface: Float, radius: Float) async throws -> (lit: Double, beyond: Double) {
            let scene = Self.darkScene()
            let camera = scene.addCamera(position: Vector3(0, 0, 3), lookAt: .zero, fov: 40)
            scene.addMesh(name: "Sphere", mesh: Primitives.sphere(radius: 0.5), material: TextureMaterial(
                color: Vector3(0.8, 0.8, 0.8), specularStrength: 0, roughness: 1,
                subsurface: subsurface, subsurfaceColor: skinColor, subsurfaceRadius: radius))
            let sun = scene.addLight(name: "Sun", type: .directional, intensity: 2, castsShadows: false,
                                     position: Vector3(3, 0, 0))
            sun.lookAt(target: .zero)
            let rendered = await renderer.renderImage(scene: scene, camera: camera, size: size, supersampleFactor: 1)
            let image = try XCTUnwrap(rendered)
            // The sphere spans about the middle 60% of the frame: x = 0.65 is on the lit side, x = 0.45
            // just past the terminator (which runs down the middle).
            return (Self.linear(image, x: 0.65), Self.linear(image, x: 0.45))
        }
        let lambert = try await sphere(subsurface: 0, radius: 0)
        // A radius half the sphere's: the red wrap reaches about half way past the terminator.
        let scattered = try await sphere(subsurface: 1, radius: 0.25)
        let legacy = try await sphere(subsurface: 1, radius: 0)
        XCTAssertLessThanOrEqual(scattered.lit, lambert.lit * 1.01, "the lit side gains nothing (\(scattered) vs \(lambert))")
        XCTAssertGreaterThan(scattered.beyond, lambert.beyond + 0.002, "light reaches past the terminator (\(scattered))")
        XCTAssertGreaterThan(legacy.lit, lambert.lit * 1.1, "the legacy term adds light (\(legacy) vs \(lambert))")
    }

    /// The shadowed sun behind a slab: a thin slab lets red light through to the camera's side, a
    /// thick block does not.
    func testTheShadowedSunShinesThroughThinPartsOnly() async throws {
        let renderer = try MetalRenderer()
        let thin = try await backlit(renderer, depth: 0.01, shadowed: true, radius: 0.01)
        let thick = try await backlit(renderer, depth: 1.0, shadowed: true, radius: 0.01)
        XCTAssertGreaterThan(thin.red, thick.red + 15, "a 1 cm slab transmits (thin \(thin), thick \(thick))")
        XCTAssertLessThan(thick.red, 4, "a 1 m block lets nothing through (\(thick))")
    }

    /// A light without a shadow map behind a body: with a radius nothing comes through; the legacy term
    /// still glows.
    func testAnUnshadowedLightBehindABodyTransmitsNothing() async throws {
        let renderer = try MetalRenderer()
        let scattered = try await backlit(renderer, depth: 1.0, shadowed: false, radius: 0.01)
        let legacy = try await backlit(renderer, depth: 1.0, shadowed: false, radius: 0)
        XCTAssertLessThan(scattered.red, 4, "no shadow map, no thickness, no light through (\(scattered))")
        XCTAssertGreaterThan(legacy.red, 20, "the legacy back-scatter shows through everything (\(legacy))")
    }

    // MARK: - Helpers

    private struct Color: CustomStringConvertible {
        var red: Double, green: Double, blue: Double
        var description: String { String(format: "r%.1f g%.1f b%.1f", red, green, blue) }
    }

    /// A box `depth` metres deep facing the camera, the sun right behind it (shadowed or not).
    private func backlit(_ renderer: MetalRenderer, depth: Float, shadowed: Bool, radius: Float) async throws -> Color {
        let scene = Self.darkScene()
        let camera = scene.addCamera(position: Vector3(0, 0, 3), lookAt: .zero, fov: 30)
        scene.addMesh(name: "Slab", mesh: Primitives.cube(size: 1), material: TextureMaterial(
            color: Vector3(0.8, 0.8, 0.8), specularStrength: 0, roughness: 1,
            subsurface: 1, subsurfaceColor: skinColor, subsurfaceRadius: radius),
            scale: Vector3(1.5, 1.5, depth))
        let sun = scene.addLight(name: "Sun", type: .directional, intensity: 3, castsShadows: shadowed,
                                 position: Vector3(0, 0, -5))
        sun.lookAt(target: .zero)
        let rendered = await renderer.renderImage(scene: scene, camera: camera, size: size, supersampleFactor: 1)
        return Self.centre(try XCTUnwrap(rendered))
    }

    private static func darkScene() -> Scene {
        Scene(environment: SceneEnvironment(background: .color(Vector3(0, 0, 0), colorEncoding: .linear),
                                            ambientLight: .none))
    }

    /// Mean linear radiance (sRGB bytes decoded) of a small patch at fractional `x`, mid-height.
    private static func linear(_ image: RenderedImage, x: Double) -> Double {
        let column = Int(Double(image.width) * x)
        var sum = 0.0
        var count = 0.0
        for y in (image.height * 7 / 16)..<(image.height * 9 / 16) {
            for dx in -1...1 {
                let base = (y * image.width + column + dx) * 4
                for channel in 0..<3 {
                    sum += Double(ColorEncoding.sRGB.decodeToLinear(Float(image.rgba8Pixels[base + channel]) / 255))
                }
                count += 3
            }
        }
        return sum / count
    }

    private static func centre(_ image: RenderedImage) -> Color {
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

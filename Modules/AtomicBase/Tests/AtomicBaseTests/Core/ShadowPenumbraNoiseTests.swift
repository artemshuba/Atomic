//
//  ShadowPenumbraNoiseTests.swift
//  AtomicBaseTests
//
//  Streak regression for the soft-shadow PCF kernel. The Poisson disk is rotated per pixel so a soft
//  penumbra dithers into fine grain. Seeded from continuous shadow-map coordinates (or, for a point
//  light, the light direction) instead of the screen pixel, the "noise" is a smooth sawtooth across the
//  map that a magnified penumbra — a camera close to the ground in a wide scene — draws as streaks
//  several pixels wide. Grain at the pixel scale is the intended look; structure a few pixels wide and
//  larger, other than the penumbra's own gradient, is the defect.
//

import XCTest
import CoreGraphics
@testable import AtomicBase

/// Looks down at a magnified penumbra — the shadow of a wall's top edge on the ground — from 10 cm
/// above it, in a scene whose casters span ~700 m, and measures the band-pass energy of the shadow
/// visibility there. Seen at a shallow enough pitch, the wide scene stretches the first cascade to tens
/// of metres, so one shadow-map texel covers tens of pixels of the ground under the camera.
@MainActor
struct ShadowPenumbraNoiseProbe {
    struct Measurement {
        /// RMS of the visibility band-passed between Gaussian sigmas of 2 and 8 pixels over the
        /// penumbra: streaks, not the per-pixel grain of the dithered kernel.
        var streakEnergy: Double
        /// RMS of the visibility above the 2-pixel scale: the dither grain itself.
        var grain: Double
        var penumbraPixels: Int
    }

    /// When set, a shadow-casting local light at this position replaces the sun. Visibility is then
    /// the ratio of the lit render to one without shadows (`.shadows` shows only the sun's shadow).
    var localLightPosition: Vector3?
    var localLightType = LightType.spot
    var sunRotation = Vector3(-0.85, 0.6, 0)
    var wallHeight: Float = 3
    var cameraHeight: Float = 0.1
    /// Angle of the view below the horizon.
    var cameraPitch: Float = 1.0
    /// Distant casters sit at ±this on both axes and stretch the cascades like a terrain does.
    var casterSpread: Float = 256
    /// Only ground within this radius of the penumbra's middle is scored.
    var scoredRadius: Float = 0.6
    var size = CGSize(width: 480, height: 320)

    private var wall: ShadowContactProbe.Box {
        .init(center: Vector3(0, wallHeight * 0.5, 0), size: Vector3(8, wallHeight, 0.2))
    }

    private var travel: Vector3 {
        if let localLightPosition {
            return Vector3(0, wallHeight, 0) - localLightPosition
        }
        let node = Node()
        node.rotation = sunRotation
        return node.forward
    }

    /// Where the light's ray over the wall's top edge meets the ground: the middle of the penumbra.
    var penumbraCenter: Vector3 {
        let top = Vector3(0, wallHeight, 0)
        return top + travel * (wallHeight / max(-travel.y, 1e-4))
    }

    func makeScene(castsShadows: Bool = true) -> (Scene, Node) {
        let scene = Scene(environment: SceneEnvironment(background: .color(Vector3(0, 0, 0)), ambientLight: .none))
        scene.addMesh(name: "Ground", mesh: Primitives.plane(width: casterSpread * 6, depth: casterSpread * 6),
                      material: BasicMaterial(color: Vector3(0.5, 0.5, 0.5)), castsShadows: false)
        scene.addMesh(name: "Wall", mesh: Primitives.cube(), material: BasicMaterial(color: Vector3(0.6, 0.6, 0.6)),
                      position: wall.center, scale: wall.size)
        for (index, center) in [Vector3(-casterSpread, 1, -casterSpread),
                                Vector3(casterSpread, 1, casterSpread)].enumerated() {
            scene.addMesh(name: "Pillar \(index)", mesh: Primitives.cube(),
                          material: BasicMaterial(color: Vector3(0.6, 0.6, 0.6)),
                          position: center, scale: Vector3(1.2, 2, 1.2))
        }
        let center = penumbraCenter
        if let localLightPosition {
            let light = scene.addLight(name: "Local light", type: localLightType, intensity: 8, range: 40,
                                       castsShadows: castsShadows, outerConeAngle: 0.9, position: localLightPosition)
            light.lookAt(target: center)
        } else {
            scene.addLight(name: "Sun", type: .directional, intensity: 3, castsShadows: castsShadows,
                           rotation: sunRotation)
        }
        // Look down at `cameraPitch` toward the far caster at +spread. The cascades split the depth the
        // view reaches over the ground (out to that caster at a shallow enough pitch), while the
        // penumbra right under the camera fills the frame.
        let heading = Vector3(1, 0, 1).normalized()
        let back = heading * (cameraHeight / tan(cameraPitch))
        let camera = scene.addCamera(position: center - back + Vector3(0, cameraHeight, 0), lookAt: center,
                                     fov: 70, near: 0.01, far: 2500)
        return (scene, camera)
    }

    func measure(renderer: MetalRenderer) async throws -> Measurement {
        let (scene, camera) = makeScene()
        let previousMode = renderer.debugViewMode
        renderer.debugViewMode = localLightPosition == nil ? .shadows : .shaded
        defer { renderer.debugViewMode = previousMode }
        let rendered = await renderer.renderImage(scene: scene, camera: camera, size: size, supersampleFactor: 1)
        let image = try XCTUnwrap(rendered)
        var reference: RenderedImage?
        if localLightPosition != nil {
            let (plainScene, plainCamera) = makeScene(castsShadows: false)
            let plain = await renderer.renderImage(scene: plainScene, camera: plainCamera, size: size, supersampleFactor: 1)
            reference = try XCTUnwrap(plain)
        }
        let cameraComponent = try XCTUnwrap(camera.getComponent(CameraComponent.self))
        // Both outputs are mix(1 - strength, 1, visibility): rescale so 0 = shadowed, 1 = lit.
        let strength = Double(max(renderer.shadowSettings.strength, 0.01))
        let width = image.width
        let height = image.height
        let eye = camera.worldPosition
        let tanHalf = tan(cameraComponent.fieldOfViewYRadians * 0.5)
        let aspect = Float(width) / Float(height)
        let center = penumbraCenter
        var visibility = [Double](repeating: 0, count: width * height)
        var scored = [Bool](repeating: false, count: width * height)
        for y in 0..<height {
            for x in 0..<width {
                let index = y * width + x
                var shaded = ShadowContactProbe.linearFromSRGB(Double(image.rgba8Pixels[index * 4]) / 255)
                if let reference {
                    shaded /= max(ShadowContactProbe.linearFromSRGB(Double(reference.rgba8Pixels[index * 4]) / 255), 1e-3)
                }
                visibility[index] = min(max((shaded - (1 - strength)) / strength, 0), 1)

                // Score open ground near the penumbra only: no wall pixels or silhouettes.
                let ndcX = (Float(x) + 0.5) / Float(width) * 2 - 1
                let ndcY = 1 - (Float(y) + 0.5) / Float(height) * 2
                let direction = (camera.forward + camera.right * (ndcX * tanHalf * aspect)
                                 + camera.up * (ndcY * tanHalf)).normalized()
                guard direction.y < -1e-4 else { continue }
                let t = -eye.y / direction.y
                let point = eye + direction * t
                scored[index] = (point - center).length() <= scoredRadius
                    && ShadowContactProbe.entry(origin: eye, direction: direction, box: wall, maxT: t) == nil
            }
        }
        return Self.score(visibility, scored: scored, width: width, height: height)
    }

    static func score(_ visibility: [Double], scored: [Bool], width: Int, height: Int) -> Measurement {
        let fine = gaussianBlur(visibility, width: width, height: height, sigma: 2)
        let coarse = gaussianBlur(visibility, width: width, height: height, sigma: 8)
        // Stay clear of the scored region's edge by the coarse blur's reach.
        let margin = 24
        var bandSum = 0.0, grainSum = 0.0, count = 0
        for y in margin..<(height - margin) {
            for x in margin..<(width - margin) {
                let index = y * width + x
                guard scored[index], scored[index - margin], scored[index + margin],
                      scored[index - margin * width], scored[index + margin * width] else { continue }
                // The penumbra: neither fully lit nor fully shadowed at the coarse scale.
                guard coarse[index] > 0.15, coarse[index] < 0.85 else { continue }
                let band = fine[index] - coarse[index]
                let grain = visibility[index] - fine[index]
                bandSum += band * band
                grainSum += grain * grain
                count += 1
            }
        }
        let n = Double(max(count, 1))
        return Measurement(streakEnergy: (bandSum / n).squareRoot(), grain: (grainSum / n).squareRoot(),
                           penumbraPixels: count)
    }

    /// Separable Gaussian blur with clamped edges.
    static func gaussianBlur(_ values: [Double], width: Int, height: Int, sigma: Double) -> [Double] {
        let radius = Int((sigma * 3).rounded(.up))
        var kernel = (-radius...radius).map { exp(-Double($0 * $0) / (2 * sigma * sigma)) }
        let total = kernel.reduce(0, +)
        kernel = kernel.map { $0 / total }
        var horizontal = [Double](repeating: 0, count: values.count)
        for y in 0..<height {
            for x in 0..<width {
                var sum = 0.0
                for k in -radius...radius {
                    sum += values[y * width + min(max(x + k, 0), width - 1)] * kernel[k + radius]
                }
                horizontal[y * width + x] = sum
            }
        }
        var result = [Double](repeating: 0, count: values.count)
        for y in 0..<height {
            for x in 0..<width {
                var sum = 0.0
                for k in -radius...radius {
                    sum += horizontal[min(max(y + k, 0), height - 1) * width + x] * kernel[k + radius]
                }
                result[y * width + x] = sum
            }
        }
        return result
    }
}

@MainActor
final class ShadowPenumbraNoiseTests: XCTestCase {

    private func makeRenderer() throws -> MetalRenderer {
        let renderer = try MetalRenderer()
        var settings = RendererShadowSettings()
        settings.strength = 1
        renderer.shadowSettings = settings
        return renderer
    }

    /// The reported close-up: the sun's penumbra under a camera near the ground of a wide scene.
    /// Rotating the disk by `uv / texelSize` drew it as a fan of streaks (energy ~0.009); the
    /// screen-pixel rotation leaves grain only (~0.0006).
    ///
    /// The cascades reach only as far as the view does (`DirectionalShadowFitting.visibleDepthRange`),
    /// so the camera looks out over the ground toward the far caster, not steeply down: the view's
    /// depth stretches the first cascade over hundreds of metres while the penumbra under the camera
    /// still fills the frame.
    func testMagnifiedSunPenumbraDithersWithoutStreaks() async throws {
        var probe = ShadowPenumbraNoiseProbe()
        probe.cameraPitch = 0.45
        let result = try await probe.measure(renderer: try makeRenderer())

        XCTAssertGreaterThan(result.penumbraPixels, 20_000, "the penumbra must fill the view")
        XCTAssertLessThan(result.streakEnergy, 0.003,
                          "the sun's penumbra must dither, not streak (band energy \(result.streakEnergy), grain \(result.grain))")
    }

    /// Spot and point lights share the kernel. The spot rotated by its map coordinates like the sun
    /// (~0.0066 → ~0.002); the point rotated by a smooth function of the light direction, which drew
    /// overlapping disk-shaped scallops along the edge (~0.022 → ~0.008).
    func testMagnifiedLocalLightPenumbrasDitherWithoutStreaks() async throws {
        let renderer = try makeRenderer()
        for (type, limit) in [(LightType.spot, 0.0035), (.point, 0.013)] {
            var probe = ShadowPenumbraNoiseProbe()
            probe.localLightPosition = Vector3(1, 6, -4)
            probe.localLightType = type
            let result = try await probe.measure(renderer: renderer)

            XCTAssertGreaterThan(result.penumbraPixels, 10_000, "the \(type) penumbra must fill the view")
            XCTAssertLessThan(result.streakEnergy, limit,
                              "the \(type) penumbra must dither, not streak (band energy \(result.streakEnergy), grain \(result.grain))")
        }
    }
}

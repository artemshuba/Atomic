import CoreGraphics
import Metal
import XCTest
@testable import AtomicBase

/// What a host that authors its light in physical units relies on: the inverse-square falloff in both renderers, the
/// gains on a room's light, and the highlight roll-off.
@MainActor
final class PhysicalLightTests: XCTestCase {
    private static let imageSize = 32
    /// Keeps the lit floor within the display's range, which nothing maps here.
    private static let lampIntensity: Float = 1.2

    /// Twice as far, a quarter of the light, whichever renderer draws it.
    func testAnInverseSquareLampGivesAQuarterAtTwiceTheDistance() async throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Metal unavailable") }

        for mode in [RendererMode.realtime, .pathTracer] {
            let near = try await floorRadiance(lampHeight: 1, mode: mode)
            let far = try await floorRadiance(lampHeight: 2, mode: mode)

            // A white floor of albedo 0.8 under a lamp of intensity I at 1 m sends back 0.8 I / π.
            XCTAssertEqual(near, 0.8 * Self.lampIntensity / .pi, accuracy: 0.03, "\(mode)")
            XCTAssertEqual(near / far, 4, accuracy: 0.4, "\(mode)")
        }
    }

    /// A room's light takes the gains, each kind its own; the floor outside keeps what the scene gives it.
    func testTheGainsScaleEachLightInTheRoomAlone() async throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Metal unavailable") }

        let plain = try await roomFloor(gains: RendererInteriorLightGains())
        let bright = try await roomFloor(gains: RendererInteriorLightGains(sky: 2, bounce: 3, directional: 1.5))

        // Sky 0.1 × its half share, bounce 0.05, the sun 0.3 / π from above.
        let sun: Float = 0.3 / .pi
        XCTAssertEqual(plain.room, 0.8 * (0.05 + 0.05 + sun), accuracy: 0.02)
        XCTAssertEqual(bright.room, 0.8 * (0.05 * 2 + 0.05 * 3 + sun * 1.5), accuracy: 0.03)
        XCTAssertEqual(bright.outside, plain.outside, accuracy: 0.005)
    }

    /// Below its knee the curve leaves colours as they are; far past white it still tells two of them apart.
    func testTheHighlightRolloffKeepsWhatTheDisplayShowsAndEasesTheRest() async throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Metal unavailable") }

        let mid = try await floorValue(0.5, mode: .highlightRolloff)
        let plain = try await floorValue(0.5, mode: .none)
        let bright = try await floorValue(1.5, mode: .highlightRolloff)
        let brighter = try await floorValue(3, mode: .highlightRolloff)

        XCTAssertEqual(mid, plain, accuracy: 0.005)
        XCTAssertEqual(bright, 0.8 + 0.2 * 3.5 / 4.5, accuracy: 0.02)
        XCTAssertGreaterThan(brighter, bright)
        XCTAssertLessThan(brighter, 1)
    }

    // MARK: - Fixtures

    /// Linear radiance of a white floor straight under a lamp `lampHeight` metres above it.
    private func floorRadiance(lampHeight: Float, mode: RendererMode) async throws -> Float {
        let scene = darkScene()
        addFloor(to: scene)
        let lamp = scene.addLight(name: "Lamp", type: .point, intensity: Self.lampIntensity, range: 40,
                                  castsShadows: false, position: Vector3(0, lampHeight, 0))
        lamp.getComponent(LightComponent.self)?.distanceFalloff = .inverseSquare
        let renderer = try makeRenderer(mode: mode)

        return try await centre(of: scene, renderer: renderer, camera: Vector3(0, 6, 0.01), fov: 2)
    }

    /// The floor in a room over negative X, and outside it, under a sky, a sun and the room's bounce.
    private func roomFloor(gains: RendererInteriorLightGains) async throws -> (room: Float, outside: Float) {
        let scene = darkScene(ambient: 0.1)
        addFloor(to: scene)
        let sun = scene.addLight(name: "Sun", type: .directional, intensity: 0.3, castsShadows: false,
                                 position: Vector3(0, 5, 0))
        sun.lookAt(target: Vector3(0.001, 0, 0))
        let renderer = try makeRenderer(mode: .realtime)
        let room = RendererRoomLightGrid.Cell(bounce: SIMD3(repeating: 0.05), skyShare: 0.5)
        renderer.shadowSettings.interiorDaylight = RendererInteriorDaylightSettings(
            rooms: RendererRoomLightGrid(origin: SIMD2(-3, -3), cellSize: 3, columns: 2, rows: 2, floorHeight: -0.5,
                                         ceilingHeight: 3, cells: [room, .outside, room, .outside]),
            gains: gains)

        return (try await centre(of: scene, renderer: renderer, camera: Vector3(-1.5, 2.5, 0.01), fov: 4),
                try await centre(of: scene, renderer: renderer, camera: Vector3(1.5, 2.5, 0.01), fov: 4))
    }

    /// The floor under a sun that lights it to the linear colour `value`, through the tone curve `mode`.
    private func floorValue(_ value: Float, mode: RendererToneMappingMode) async throws -> Float {
        let scene = darkScene()
        addFloor(to: scene)
        let sun = scene.addLight(name: "Sun", type: .directional, intensity: value * .pi / 0.8, castsShadows: false,
                                 position: Vector3(0, 5, 0))
        sun.lookAt(target: Vector3(0.001, 0, 0))
        let renderer = try makeRenderer(mode: .realtime)
        renderer.toneMappingMode = mode

        return try await centre(of: scene, renderer: renderer, camera: Vector3(0, 3, 0.01), fov: 20)
    }

    private func darkScene(ambient: Float = 0) -> Scene {
        Scene(environment: SceneEnvironment(background: .color(Vector3(0, 0, 0), colorEncoding: .linear),
                                            ambientLight: .color(Vector3(ambient, ambient, ambient))))
    }

    private func addFloor(to scene: Scene) {
        scene.addMesh(name: "Floor", mesh: Primitives.plane(width: 6, depth: 6),
                      material: BasicMaterial(color: Vector3(0.8, 0.8, 0.8), colorEncoding: .linear,
                                              specularStrength: 0, roughness: 1))
    }

    private func makeRenderer(mode: RendererMode) throws -> MetalRenderer {
        let renderer = try MetalRenderer()
        renderer.renderMode = mode
        renderer.toneMappingMode = .none
        renderer.bloom.isEnabled = false
        renderer.pathTracerBackend = .compute
        renderer.pathTracerSettings = RendererPathTracerSettings(
            maxBounces: 1, denoiseStrength: 0, upscalerMode: .native, samplingBudget: .fixedSamples(32),
            lightSampling: .nee, pathTracerDisplayTransform: RendererToneMappingMode.none)
        return renderer
    }

    /// Mean linear green of the middle of the view straight down from `camera`.
    private func centre(of scene: Scene, renderer: MetalRenderer, camera position: Vector3,
                        fov: Float) async throws -> Float {
        let camera = scene.addCamera(position: position, lookAt: Vector3(position.x, 0, 0), fov: fov)
        let rendered = await renderer.renderImage(scene: scene, camera: camera,
                                                  size: CGSize(width: Self.imageSize, height: Self.imageSize),
                                                  supersampleFactor: 1)
        let image = try XCTUnwrap(rendered)

        let middle = (Self.imageSize / 4)..<(Self.imageSize * 3 / 4)
        var total: Float = 0
        for y in middle {
            for x in middle {
                let stored = Float(image.rgba8Pixels[(y * image.width + x) * 4 + 1]) / 255
                total += stored <= 0.04045 ? stored / 12.92 : pow((stored + 0.055) / 1.055, 2.4)
            }
        }
        return total / Float(middle.count * middle.count)
    }
}

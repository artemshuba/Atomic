import Metal
import XCTest
@testable import AtomicBase

/// The probe volume (`RendererProbeVolumeSettings`): world-space irradiance probes that carry the sun's
/// bounce and the sky through openings, without leaking through walls.
///
/// A 4 × 4 × 2.5 m room of 20 cm thick walls with a red floor and white walls and ceiling. The sun
/// shines through a window in the east wall onto the floor. Sky occlusion takes the ambient out of the
/// room, so without probes the ceiling — which no direct light reaches — stays black. The probes cover
/// the room and the space around it, so probes outside in the sun sit right next to the walls.
@MainActor
final class ProbeVolumeTests: XCTestCase {
    private static let imageSize = CGSize(width: 48, height: 48)
    /// The probes' region: the room and a metre around it, so some probes sit outside the walls.
    private static let bounds = AxisAlignedBoundingBox(min: Vector3(-3, 0.1, -3), max: Vector3(3, 2.4, 3))

    override func setUp() async throws {
        guard MTLCreateSystemDefaultDevice()?.supportsRaytracing == true else {
            throw XCTSkip("The probe volume traces through hardware ray tracing.")
        }
    }

    func testTheSunsBounceLightsTheCeilingInTheFloorsColour() async throws {
        let without = try await renderCeiling(probes: false, window: true)
        let with = try await renderCeiling(probes: true, window: true)

        XCTAssertLessThan(without.red, 4, "without probes nothing reaches the ceiling")
        XCTAssertGreaterThan(with.red, 20, "the sunlit floor lights the ceiling")
        XCTAssertGreaterThan(with.red, with.green * 1.3, "the bounce takes the red floor's colour")
    }

    /// Each cycle adds one bounce, so a fresh solve must not spend its cycles averaging bounces it does
    /// not have yet: after the default 32 cycles the ceiling, lit only by bounced light, is within a few
    /// percent of where 256 cycles settle.
    func testTheDefaultCyclesCarryTheBouncesMostOfTheWay() async throws {
        let settled = try await renderCeiling(probes: true, window: true, updateCycles: 256)
        let byDefault = try await renderCeiling(probes: true, window: true)

        XCTAssertGreaterThan(byDefault.red, settled.red * 0.95, "32 cycles reach the settled bounce")
        XCTAssertLessThan(byDefault.red, settled.red * 1.05, "and do not overshoot it")
    }

    func testLightDoesNotLeakIntoAClosedRoom() async throws {
        let open = try await renderCeiling(probes: true, window: true)
        let closed = try await renderCeiling(probes: true, window: false)

        XCTAssertLessThan(closed.red, open.red * 0.1, "probes outside the walls must not light the room")
    }

    func testProbesStopUpdatingOnceSettledAndResumeWhenTheSunMoves() async throws {
        let renderer = try makeRenderer(probes: true)
        let (scene, camera, sun) = makeRoom(window: true)

        _ = await renderer.renderImage(scene: scene, camera: camera, size: Self.imageSize, supersampleFactor: 1)
        let settled = renderer.probeVolumeCycleCountForTesting
        _ = await renderer.renderImage(scene: scene, camera: camera, size: Self.imageSize, supersampleFactor: 1)
        let unchanged = renderer.probeVolumeCycleCountForTesting
        sun.lookAt(target: sun.position + Vector3(-1, -1.2, 0.3))
        _ = await renderer.renderImage(scene: scene, camera: camera, size: Self.imageSize, supersampleFactor: 1)

        XCTAssertEqual(settled, renderer.probeVolume.updateCycles, "a still runs every cycle before it shades")
        XCTAssertEqual(unchanged, settled, "settled probes cost no cycles")
        XCTAssertGreaterThan(renderer.probeVolumeCycleCountForTesting, settled, "a new sun restarts the updates")
    }

    /// An editor hover gives one object its own brightened material. That moves the object in the
    /// render-state order of the shadow casters, which must not read as new geometry.
    func testGivingOneWallItsOwnMaterialDoesNotRestartTheUpdates() async throws {
        let renderer = try makeRenderer(probes: true)
        let (scene, camera, _) = makeRoom(window: true)
        _ = await renderer.renderImage(scene: scene, camera: camera, size: Self.imageSize, supersampleFactor: 1)
        let settled = renderer.probeVolumeCycleCountForTesting

        let wall = try XCTUnwrap(scene.root.children.first { $0.name == "North" }?.getComponent(MeshComponent.self))
        wall.material = BasicMaterial(color: Vector3(0.95, 0.95, 0.95), colorEncoding: .linear,
                                      specularStrength: 0.12, roughness: 0.9)
        _ = await renderer.renderImage(scene: scene, camera: camera, size: Self.imageSize, supersampleFactor: 1)

        XCTAssertEqual(renderer.probeVolumeCycleCountForTesting, settled, "a material swap alone costs no cycles")
    }

    func testTheCoveredIntensityBrightensTheRoomButNotTheWallsOutside() async throws {
        let roomPlain = try await renderCeiling(probes: true, window: true)
        let roomBright = try await renderCeiling(probes: true, window: true, shelteredIntensity: 4)
        let outsidePlain = try await renderOutsideWall(shelteredIntensity: 1)
        let outsideBright = try await renderOutsideWall(shelteredIntensity: 4)

        XCTAssertGreaterThan(roomBright.red, roomPlain.red * 1.8, "under the roof the probes' light is scaled")
        XCTAssertEqual(outsideBright, outsidePlain, accuracy: max(outsidePlain * 0.05, 1),
                       "a wall outside counts as open")
    }

    /// A host may take a wall out of the camera's sight and leave it in the light: the back of a cupboard that stood
    /// against it comes into view, next to the probes outside. It stands where that wall did, so it is lit as the wall
    /// was, not scaled up as the room is.
    func testTheBackOfACupboardAgainstAnUnseenWallIsLitLikeTheWall() async throws {
        let renderer = try makeRenderer(probes: true, shelteredIntensity: 4)
        let (scene, _, sun) = makeRoom(window: true)
        sun.getComponent(LightComponent.self)?.intensity = 0
        let wall = scene.root.children.first { $0.name == "West" }
        wall?.getComponent(MeshComponent.self)?.isShadowOnly = true
        let white = BasicMaterial(color: Vector3(0.8, 0.8, 0.8), colorEncoding: .linear,
                                  specularStrength: 0, roughness: 1)
        // Its back is 2 cm off the wall's inner face.
        scene.addMesh(name: "Cupboard", mesh: Primitives.cube(size: 1), material: white,
                      position: Vector3(-1.7, 0.6, 0), scale: Vector3(0.56, 1.2, 1.2))
        let camera = scene.addCamera(position: Vector3(-4, 0.6, 0), lookAt: Vector3(-1.98, 0.6, 0), fov: 20)

        let rendered = await renderer.renderImage(scene: scene, camera: camera, size: Self.imageSize,
                                                  supersampleFactor: 1)
        let image = try XCTUnwrap(rendered)
        let middle = (image.height / 2 * image.width + image.width / 2) * 4
        let outside = try await renderOutsideWall(shelteredIntensity: 4)

        XCTAssertLessThan(Float(image.rgba8Pixels[middle + 1]), outside * 1.15)
    }

    /// An eave stands over the wall under it: in the height map that looks like a roof.
    func testTheCoveredIntensityDoesNotReachAWallUnderAnEave() async throws {
        func brightness(shelteredIntensity: Float) async throws -> Float {
            let renderer = try makeRenderer(probes: true, shelteredIntensity: shelteredIntensity)
            let (scene, _, sun) = makeRoom(window: true)
            sun.getComponent(LightComponent.self)?.intensity = 0
            let white = BasicMaterial(color: Vector3(0.8, 0.8, 0.8), colorEncoding: .linear,
                                      specularStrength: 0, roughness: 1)
            scene.addMesh(name: "Eave", mesh: Primitives.cube(size: 1), material: white,
                          position: Vector3(-2.35, 1.6, 0), scale: Vector3(0.3, 0.04, 2))
            let camera = scene.addCamera(position: Vector3(-2.8, 1, 0), lookAt: Vector3(-2.2, 1, 0), fov: 30)
            let rendered = await renderer.renderImage(scene: scene, camera: camera, size: Self.imageSize,
                                                      supersampleFactor: 1)
            let image = try XCTUnwrap(rendered)
            return Float(image.rgba8Pixels[(image.height / 2 * image.width + image.width / 2) * 4 + 1])
        }
        let plain = try await brightness(shelteredIntensity: 1)
        let bright = try await brightness(shelteredIntensity: 4)

        XCTAssertGreaterThan(plain, 60, "the sky lights it")
        XCTAssertEqual(bright, plain, accuracy: max(plain * 0.05, 1))
    }

    func testTheLayoutWidensItsSpacingToStayWithinTheBudget() {
        let settings = RendererProbeVolumeSettings(
            isEnabled: true,
            bounds: AxisAlignedBoundingBox(min: Vector3(0, 0, 0), max: Vector3(40, 6, 40)),
            spacing: 0.25, maxProbeCount: 4096)

        let layout = try? XCTUnwrap(MetalProbeVolumePass.layout(for: settings))

        XCTAssertLessThanOrEqual(layout?.probeCount ?? .max, 4096)
        XCTAssertGreaterThan(layout?.spacing ?? 0, 0.25)
    }

    // MARK: - Fixture

    private func makeRenderer(probes: Bool, shelteredIntensity: Float = 1,
                              updateCycles: Int = RendererProbeVolumeSettings().updateCycles) throws -> MetalRenderer {
        let renderer = try MetalRenderer()
        var shadows = renderer.shadowSettings
        shadows.skyOcclusion = RendererSkyOcclusionSettings(isEnabled: true, reach: 2.5)
        renderer.shadowSettings = shadows
        renderer.probeVolume = RendererProbeVolumeSettings(isEnabled: probes, bounds: Self.bounds,
                                                           updateCycles: updateCycles,
                                                           shelteredIntensity: shelteredIntensity)
        return renderer
    }

    /// Mean red and green (0–255) of the ceiling, seen from the middle of the room.
    private func renderCeiling(probes: Bool, window: Bool, shelteredIntensity: Float = 1,
                               updateCycles: Int = RendererProbeVolumeSettings().updateCycles)
        async throws -> (red: Float, green: Float) {
        let renderer = try makeRenderer(probes: probes, shelteredIntensity: shelteredIntensity,
                                        updateCycles: updateCycles)
        let (scene, camera, _) = makeRoom(window: window)

        let rendered = await renderer.renderImage(scene: scene, camera: camera, size: Self.imageSize,
                                                  supersampleFactor: 1)
        let image = try XCTUnwrap(rendered)
        var red: Float = 0
        var green: Float = 0
        var count: Float = 0
        for y in (image.height / 4)..<(image.height * 3 / 4) {
            for x in (image.width / 4)..<(image.width * 3 / 4) {
                red += Float(image.rgba8Pixels[(y * image.width + x) * 4])
                green += Float(image.rgba8Pixels[(y * image.width + x) * 4 + 1])
                count += 1
            }
        }
        return (red / count, green / count)
    }

    /// Mean green (0–255) of the west wall's outer face, seen from outside in the sky's light alone.
    private func renderOutsideWall(shelteredIntensity: Float) async throws -> Float {
        let renderer = try makeRenderer(probes: true, shelteredIntensity: shelteredIntensity)
        let (scene, _, sun) = makeRoom(window: true)
        sun.getComponent(LightComponent.self)?.intensity = 0
        let camera = scene.addCamera(position: Vector3(-2.8, 1.2, 0), lookAt: Vector3(-2.2, 1.2, 0), fov: 40)

        let rendered = await renderer.renderImage(scene: scene, camera: camera, size: Self.imageSize,
                                                  supersampleFactor: 1)
        let image = try XCTUnwrap(rendered)
        let middle = (image.height / 2 * image.width + image.width / 2) * 4
        return Float(image.rgba8Pixels[middle + 1])
    }

    /// The room, a camera under its ceiling looking up, and the sun.
    private func makeRoom(window: Bool) -> (Scene, Node, Node) {
        let scene = Scene(environment: SceneEnvironment(background: .color(Vector3(0, 0, 0)),
                                                        ambientLight: .color(Vector3(0.3, 0.3, 0.3))))
        let white = BasicMaterial(color: Vector3(0.8, 0.8, 0.8), colorEncoding: .linear,
                                  specularStrength: 0, roughness: 1)
        let red = BasicMaterial(color: Vector3(0.8, 0.15, 0.15), colorEncoding: .linear,
                                specularStrength: 0, roughness: 1)
        func box(_ name: String, center: Vector3, size: Vector3, material: BasicMaterial = white) {
            scene.addMesh(name: name, mesh: Primitives.cube(size: 1), material: material,
                          position: center, scale: size)
        }

        box("Floor", center: Vector3(0, -0.1, 0), size: Vector3(4.4, 0.2, 4.4), material: red)
        box("Ceiling", center: Vector3(0, 2.6, 0), size: Vector3(4.4, 0.2, 4.4))
        box("West", center: Vector3(-2.1, 1.25, 0), size: Vector3(0.2, 2.5, 4.4))
        box("North", center: Vector3(0, 1.25, -2.1), size: Vector3(4.4, 2.5, 0.2))
        box("South", center: Vector3(0, 1.25, 2.1), size: Vector3(4.4, 2.5, 0.2))
        if window {
            // A 1.2 × 1.2 m opening from 0.8 m to 2 m up.
            box("East Below", center: Vector3(2.1, 0.4, 0), size: Vector3(0.2, 0.8, 4.4))
            box("East Above", center: Vector3(2.1, 2.25, 0), size: Vector3(0.2, 0.5, 4.4))
            box("East Left", center: Vector3(2.1, 1.4, -1.4), size: Vector3(0.2, 1.2, 1.6))
            box("East Right", center: Vector3(2.1, 1.4, 1.4), size: Vector3(0.2, 1.2, 1.6))
        } else {
            box("East", center: Vector3(2.1, 1.25, 0), size: Vector3(0.2, 2.5, 4.4))
        }

        // Low in the east, so it falls through the window onto the floor.
        let sun = scene.addLight(name: "Sun", type: .directional, intensity: 3, castsShadows: true,
                                 position: Vector3(10, 8, 0))
        sun.lookAt(target: sun.position + Vector3(-1, -0.8, 0))
        let camera = scene.addCamera(position: Vector3(0, 1, 0), lookAt: Vector3(0.3, 2.5, 0), fov: 60)
        return (scene, camera, sun)
    }
}

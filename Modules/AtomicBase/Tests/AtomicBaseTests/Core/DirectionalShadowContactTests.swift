//
//  DirectionalShadowContactTests.swift
//  AtomicBaseTests
//
//  Peter-panning and acne regressions for shadow-map depth bias (directional, spot and point). A thin
//  wall's shadow must reach its base in a wide-fov eye-height view of a scene whose casters span
//  ~130 m, while open ground and sunlit faces stay lit. The expectation is analytic — a ray from a visible point toward the light
//  either hits a box or it does not — so the tests need no ray-tracing hardware.
//
//  A thin caster is the sensitive case: behind a solid box the map stores its far, sunlit face, and
//  the box's own thickness hides a too-large bias; a 10 cm wall leaves only the bias between them.
//

import XCTest
import CoreGraphics
@testable import AtomicBase

/// Renders a ground plane and an axis-aligned caster box under one shadow-casting light and scores
/// the shadow visibility against the analytic shadow of the boxes.
///
/// - `contactCoverage`: mean shadow (1 − visibility) over ground points in the caster's analytic
///   shadow within `contactBand` of its footprint and away from the shadow's soft sides. A depth bias
///   that is too large in world units lights this strip — the shadow floats.
/// - `openGroundVisibility`: mean visibility over ground points well clear of any analytic shadow.
///   Too little bias darkens it — acne.
/// - `litFaceVisibility`: mean visibility over the caster's lit faces (seen from the light's side) —
///   acne on surfaces at an angle to the light.
@MainActor
struct ShadowContactProbe {
    enum Viewpoint {
        /// Looks at the caster's base on the side its shadow falls.
        case shadowSide
        /// Looks at the lit faces from the side the light comes from.
        case lightSide
    }

    struct Box {
        var center: Vector3
        var size: Vector3
        var minimum: Vector3 { center - size * 0.5 }
        var maximum: Vector3 { center + size * 0.5 }
    }

    struct Measurement {
        var contactCoverage: Double
        var contactPixels: Int
        var openGroundVisibility: Double
        var openGroundPixels: Int
        var litFaceVisibility: Double
        var litFacePixels: Int
    }

    /// The sun of the reported scene: about 49° elevation.
    var sunRotation = Vector3(-0.85, 0.6, 0)
    /// When set, a shadow-casting local light at this position (a spot aims at the caster's base)
    /// replaces the sun. Visibility is then the ratio of the lit render to one without shadows (the
    /// `.shadows` debug view shows only the directional shadow).
    var spotPosition: Vector3?
    /// `.spot` or `.point` for the light at ``spotPosition``.
    var localLightType = LightType.spot
    /// The inspected caster: a 10 cm wall.
    var caster = Box(center: Vector3(0, 1, 0), size: Vector3(2.4, 2, 0.1))
    /// Casters that only widen the caster bounds to ~130 m, like a field of pillars 16 m apart.
    var distantCasters = [
        Box(center: Vector3(-64, 1, -64), size: Vector3(1.2, 2, 1.2)),
        Box(center: Vector3(64, 1, 64), size: Vector3(1.2, 2, 1.2))
    ]
    /// A ground that casts makes open ground a self-shadowing receiver (the usual acne case).
    var groundCastsShadows = false
    var groundExtent: Float = 400
    var viewpoint = Viewpoint.shadowSide
    /// Camera distance from the caster's base, at `cameraHeight`.
    var cameraDistance: Float = 4
    var cameraHeight: Float = 1.6
    var fov: Float = 70
    var size = CGSize(width: 480, height: 320)
    /// Width of the strip along the caster's base that must be in shadow.
    var contactBand: Float = 0.1

    /// Unit direction the sunlight travels.
    var sunTravelDirection: Vector3 {
        let node = Node()
        node.rotation = sunRotation
        return node.forward
    }

    private var casterBase: Vector3 { Vector3(caster.center.x, 0, caster.center.z) }

    func makeScene(castsShadows: Bool = true) -> (Scene, Node) {
        let scene = Scene(environment: SceneEnvironment(background: .color(Vector3(0, 0, 0)), ambientLight: .none))
        scene.addMesh(name: "Ground", mesh: Primitives.plane(width: groundExtent, depth: groundExtent),
                      material: BasicMaterial(color: Vector3(0.5, 0.5, 0.5)), castsShadows: groundCastsShadows)
        for (index, box) in ([caster] + distantCasters).enumerated() {
            scene.addMesh(name: "Box \(index)", mesh: Primitives.cube(),
                          material: BasicMaterial(color: Vector3(0.6, 0.6, 0.6)),
                          position: box.center, scale: box.size)
        }
        let travel: Vector3
        if let spotPosition {
            let light = scene.addLight(name: "Local light", type: localLightType, intensity: 8, range: 40,
                                       castsShadows: castsShadows, outerConeAngle: 0.9, position: spotPosition)
            light.lookAt(target: casterBase)
            travel = casterBase - spotPosition
        } else {
            scene.addLight(name: "Sun", type: .directional, intensity: 3, castsShadows: castsShadows,
                           rotation: sunRotation)
            travel = sunTravelDirection
        }

        // Stand a little off the light's axis through the caster, looking at its base.
        let shadowAxis = Vector3(travel.x, 0, travel.z).normalized()
        let side = Vector3(-shadowAxis.z, 0, shadowAxis.x)
        let towardCamera = viewpoint == .shadowSide ? shadowAxis : shadowAxis * -1
        let exit = min(caster.size.x * 0.5 / max(abs(towardCamera.x), 1e-4),
                       caster.size.z * 0.5 / max(abs(towardCamera.z), 1e-4))
        let base = casterBase + towardCamera * exit
        let eye = base + towardCamera * (cameraDistance * 0.8) + side * (cameraDistance * 0.6)
        let target = viewpoint == .shadowSide ? base : base + Vector3(0, min(cameraHeight, caster.size.y * 0.5), 0)
        let camera = scene.addCamera(position: Vector3(eye.x, cameraHeight, eye.z), lookAt: target,
                                     fov: fov, near: 0.05, far: 2500)
        return (scene, camera)
    }

    func measure(renderer: MetalRenderer) async throws -> Measurement {
        let (scene, cameraNode) = makeScene()
        let previousMode = renderer.debugViewMode
        renderer.debugViewMode = spotPosition == nil ? .shadows : .shaded
        defer { renderer.debugViewMode = previousMode }
        let rendered = await renderer.renderImage(scene: scene, camera: cameraNode, size: size, supersampleFactor: 1)
        let image = try XCTUnwrap(rendered)
        var unshadowed: RenderedImage?
        if spotPosition != nil {
            let (plainScene, plainCamera) = makeScene(castsShadows: false)
            let plain = await renderer.renderImage(scene: plainScene, camera: plainCamera, size: size, supersampleFactor: 1)
            unshadowed = try XCTUnwrap(plain)
        }
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        // Both outputs are mix(1 - strength, 1, visibility): rescale so 0 = shadowed, 1 = lit.
        let strength = Double(max(renderer.shadowSettings.strength, 0.01))
        return score(image: image, unshadowed: unshadowed, camera: cameraNode,
                     fovY: camera.fieldOfViewYRadians, strength: strength)
    }

    private enum Hit: Equatable {
        case nothing
        case ground(Vector3)
        /// The caster face seen first, by its outward normal.
        case face(Vector3)
    }

    private func score(image: RenderedImage, unshadowed: RenderedImage?, camera: Node, fovY: Float,
                       strength: Double) -> Measurement {
        let width = image.width
        let height = image.height
        let eye = camera.worldPosition
        let tanHalf = tan(fovY * 0.5)
        let aspect = Float(width) / Float(height)
        let boxes = [caster] + distantCasters

        func toLight(_ point: Vector3) -> (direction: Vector3, distance: Float) {
            guard let spotPosition else { return (sunTravelDirection * -1, .greatestFiniteMagnitude) }
            let offset = spotPosition - point
            return (offset.normalized(), offset.length())
        }
        func shadowed(_ point: Vector3) -> Bool {
            let light = toLight(point)
            return boxes.contains { Self.entry(origin: point, direction: light.direction, box: $0, maxT: light.distance) != nil }
        }
        func hit(_ x: Int, _ y: Int) -> Hit {
            let ndcX = (Float(x) + 0.5) / Float(width) * 2 - 1
            let ndcY = 1 - (Float(y) + 0.5) / Float(height) * 2
            let direction = (camera.forward + camera.right * (ndcX * tanHalf * aspect)
                             + camera.up * (ndcY * tanHalf)).normalized()
            let groundT = direction.y < -1e-4 ? -eye.y / direction.y : Float.greatestFiniteMagnitude
            if let t = Self.entry(origin: eye, direction: direction, box: caster, maxT: groundT) {
                let local = eye + direction * t - caster.center
                let half = caster.size * 0.5
                let ratios = [abs(local.x) / half.x, abs(local.y) / half.y, abs(local.z) / half.z]
                switch ratios.firstIndex(of: ratios.max() ?? 0) ?? 0 {
                case 0: return .face(Vector3(local.x > 0 ? 1 : -1, 0, 0))
                case 1: return .face(Vector3(0, local.y > 0 ? 1 : -1, 0))
                default: return .face(Vector3(0, 0, local.z > 0 ? 1 : -1))
                }
            }
            guard groundT < .greatestFiniteMagnitude,
                  !distantCasters.contains(where: { Self.entry(origin: eye, direction: direction, box: $0, maxT: groundT) != nil })
            else { return .nothing }
            let point = eye + direction * groundT
            guard abs(point.x) < groundExtent * 0.5, abs(point.z) < groundExtent * 0.5 else { return .nothing }
            return .ground(point)
        }
        func footprintDistance(_ point: Vector3) -> Float {
            let dx = max(caster.minimum.x - point.x, 0, point.x - caster.maximum.x)
            let dz = max(caster.minimum.z - point.z, 0, point.z - caster.maximum.z)
            return (dx * dx + dz * dz).squareRoot()
        }
        /// Away from the shadow's soft sides: the ground 0.3 m either way along the nearest face is
        /// shadowed too. Points off a footprint corner (no single nearest face) do not count.
        func clearOfShadowSides(_ point: Vector3) -> Bool {
            let outsideX = point.x < caster.minimum.x || point.x > caster.maximum.x
            let outsideZ = point.z < caster.minimum.z || point.z > caster.maximum.z
            guard outsideX != outsideZ else { return false }
            let along = outsideX ? Vector3(0, 0, 0.3) : Vector3(0.3, 0, 0)
            return shadowed(point + along) && shadowed(point - along)
        }
        let ring: [Vector3] = (0..<12).map { i in
            let angle = Float(i) / 12 * 2 * .pi
            return Vector3(cos(angle), 0, sin(angle)) * 0.5
        }

        var hits = [Hit](repeating: .nothing, count: width * height)
        for y in 0..<height {
            for x in 0..<width { hits[y * width + x] = hit(x, y) }
        }
        func hitAt(_ x: Int, _ y: Int) -> Hit {
            x >= 0 && x < width && y >= 0 && y < height ? hits[y * width + x] : .nothing
        }
        let neighbours = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (1, 1), (-1, 1), (1, -1)]

        var contactSum = 0.0, contactCount = 0
        var openSum = 0.0, openCount = 0
        var faceSum = 0.0, faceCount = 0
        for y in 0..<height {
            for x in 0..<width {
                let pixel = hits[y * width + x]
                guard pixel != .nothing else { continue }
                // Next to a silhouette or face edge the pixel may belong to either side: skip it.
                if neighbours.contains(where: { neighbour in
                    switch (pixel, hitAt(x + neighbour.0, y + neighbour.1)) {
                    case (.ground, .ground): return false
                    case let (.face(a), .face(b)): return a != b
                    default: return true
                    }
                }) { continue }

                var shaded = Self.linearFromSRGB(Double(image.rgba8Pixels[(y * width + x) * 4]) / 255)
                if let unshadowed {
                    // Spot: the shadow is the ratio to the unshadowed render; skip what the cone misses.
                    let reference = Self.linearFromSRGB(Double(unshadowed.rgba8Pixels[(y * width + x) * 4]) / 255)
                    guard reference > 0.05 else { continue }
                    shaded /= reference
                }
                let visibility = min(max((shaded - (1 - strength)) / strength, 0), 1)

                switch pixel {
                case .face(let normal):
                    if Vector3.dot(normal, toLight(caster.center).direction) > 0.1 {
                        faceSum += visibility
                        faceCount += 1
                    }
                case .ground(let point):
                    let distance = footprintDistance(point)
                    if distance <= contactBand, shadowed(point), clearOfShadowSides(point) {
                        contactSum += 1 - visibility
                        contactCount += 1
                    } else if distance > 2, !shadowed(point), ring.allSatisfy({ !shadowed(point + $0) }) {
                        openSum += visibility
                        openCount += 1
                    }
                case .nothing:
                    break
                }
            }
        }
        return Measurement(
            contactCoverage: contactCount > 0 ? contactSum / Double(contactCount) : 0,
            contactPixels: contactCount,
            openGroundVisibility: openCount > 0 ? openSum / Double(openCount) : 0,
            openGroundPixels: openCount,
            litFaceVisibility: faceCount > 0 ? faceSum / Double(faceCount) : 0,
            litFacePixels: faceCount
        )
    }

    /// Ray/box slab test: the entry distance in `(1e-4, maxT]`, or nil when the ray misses.
    static func entry(origin: Vector3, direction: Vector3, box: Box, maxT: Float) -> Float? {
        var tNear: Float = 1e-4
        var tFar = maxT
        for (o, d, l, h) in [(origin.x, direction.x, box.minimum.x, box.maximum.x),
                             (origin.y, direction.y, box.minimum.y, box.maximum.y),
                             (origin.z, direction.z, box.minimum.z, box.maximum.z)] {
            if abs(d) < 1e-8 {
                if o < l || o > h { return nil }
                continue
            }
            var t0 = (l - o) / d
            var t1 = (h - o) / d
            if t0 > t1 { swap(&t0, &t1) }
            tNear = max(tNear, t0)
            tFar = min(tFar, t1)
            if tNear > tFar { return nil }
        }
        return tNear
    }

    static func linearFromSRGB(_ value: Double) -> Double {
        value <= 0.04045 ? value / 12.92 : pow((value + 0.055) / 1.055, 2.4)
    }
}

@MainActor
final class DirectionalShadowContactTests: XCTestCase {

    private func makeRenderer() throws -> MetalRenderer {
        let renderer = try MetalRenderer()
        var settings = RendererShadowSettings()
        settings.strength = 1
        renderer.shadowSettings = settings
        return renderer
    }

    /// The reported view: eye height, 70° fov, casters spanning ~130 m. A depth bias applied in the
    /// cascade's normalized depth grew with that range (to ~25 cm here) and lit the strip behind the wall.
    func testSunShadowReachesTheBaseOfAThinWallInAWideCasterScene() async throws {
        let result = try await ShadowContactProbe().measure(renderer: try makeRenderer())

        XCTAssertGreaterThan(result.contactPixels, 60, "the contact strip must be in view")
        XCTAssertGreaterThan(result.openGroundPixels, 20_000, "open ground must be in view")
        XCTAssertGreaterThanOrEqual(result.contactCoverage, 0.9,
                                    "the shadow must reach the wall's base (coverage \(result.contactCoverage))")
        XCTAssertGreaterThanOrEqual(result.openGroundVisibility, 0.99,
                                    "open ground must stay lit (visibility \(result.openGroundVisibility))")
    }

    /// The other side of the trade: the default biases keep self-shadowing receivers clean — a casting
    /// ground and the sunlit faces of a pillar — from a low, a middle and a high sun (the steepest
    /// faces see the light at a grazing angle).
    func testDefaultBiasesKeepGroundAndSunlitFacesFreeOfAcne() async throws {
        let renderer = try makeRenderer()
        for pitch: Float in [-0.35, -0.85, -1.3] {
            var probe = ShadowContactProbe()
            probe.sunRotation = Vector3(pitch, 0.6, 0)
            probe.caster = .init(center: Vector3(0, 3, 0), size: Vector3(1.2, 6, 1.2))
            probe.groundCastsShadows = true
            probe.viewpoint = .lightSide
            let result = try await probe.measure(renderer: renderer)

            XCTAssertGreaterThan(result.litFacePixels, 5_000, "sunlit faces must be in view (pitch \(pitch))")
            XCTAssertGreaterThan(result.openGroundPixels, 20_000, "open ground must be in view (pitch \(pitch))")
            XCTAssertGreaterThanOrEqual(result.litFaceVisibility, 0.995,
                                        "sunlit faces must stay lit at pitch \(pitch) (visibility \(result.litFaceVisibility))")
            XCTAssertGreaterThanOrEqual(result.openGroundVisibility, 0.995,
                                        "open ground must stay lit at pitch \(pitch) (visibility \(result.openGroundVisibility))")
        }

        // A low point light grazes the ground: the cube map's normal offset is what keeps it clean.
        var point = ShadowContactProbe()
        point.spotPosition = Vector3(1, 1.5, 6)
        point.localLightType = .point
        point.caster = .init(center: Vector3(0, 3, 0), size: Vector3(1.2, 6, 1.2))
        point.groundCastsShadows = true
        point.viewpoint = .lightSide
        let result = try await point.measure(renderer: renderer)
        XCTAssertGreaterThan(result.litFacePixels, 5_000, "lit faces must be in view")
        XCTAssertGreaterThanOrEqual(result.litFaceVisibility, 0.995,
                                    "faces lit by a point light must stay lit (visibility \(result.litFaceVisibility))")
        XCTAssertGreaterThanOrEqual(result.openGroundVisibility, 0.995,
                                    "ground lit by a point light must stay lit (visibility \(result.openGroundVisibility))")
    }

    /// The local-light paths share the biases. A spot applied them in perspective normalized depth,
    /// where they grew with the square of the distance — about 1.6 m at 5 m, so the wall cast no
    /// shadow at all — and a point light used a fixed 2% of its range (80 cm at range 40).
    func testLocalLightShadowsReachTheBaseOfAThinWall() async throws {
        let renderer = try makeRenderer()
        for type in [LightType.spot, .point] {
            var probe = ShadowContactProbe()
            probe.spotPosition = Vector3(1, 4, 4)
            probe.localLightType = type
            probe.groundCastsShadows = true
            let result = try await probe.measure(renderer: renderer)

            XCTAssertGreaterThan(result.contactPixels, 60, "the contact strip must be in view (\(type))")
            XCTAssertGreaterThan(result.openGroundPixels, 5_000, "lit open ground must be in view (\(type))")
            XCTAssertGreaterThanOrEqual(result.contactCoverage, 0.9,
                                        "the \(type) shadow must reach the wall's base (coverage \(result.contactCoverage))")
            XCTAssertGreaterThanOrEqual(result.openGroundVisibility, 0.99,
                                        "open ground must stay lit by the \(type) light (visibility \(result.openGroundVisibility))")
        }
    }
}

import XCTest
import CoreGraphics
@testable import AtomicBase

/// Emissive / unlit solids must cast raster shadows when `MeshComponent.castsShadows` is on — matching the
/// ray-traced path. The raster shadow passes previously excluded emissive/unlit materials by heuristic, so
/// an emissive occluder cast no shadow (while RT did) and the explicit `castsShadows` toggle was silently
/// overridden. This renders an emissive cube over a lit ground under a shadow-casting point light and
/// asserts the scene is darker when the occluder casts — the emissive cube and lit ground are identical in
/// both renders, so the difference is exactly the shadow.
///
/// Every shadow-map light type is covered: the spot pass (which also serves the area light's
/// shadow-map fallback) kept the old heuristic after the point and directional passes were fixed.
@MainActor
final class EmissiveShadowCastingTests: XCTestCase {
    private func renderTotalBrightness(
        light type: LightType = .point, occluderCastsShadows: Bool, renderer: MetalRenderer
    ) async throws -> Int {
        let scene = Scene(environment: SceneEnvironment(
            background: .color(Vector3(0, 0, 0)),
            ambientLight: .none))
        let camera = scene.addCamera(position: Vector3(0, 3.5, 6), lookAt: Vector3(0, 0.3, 0), fov: 55)
        scene.addMesh(
            name: "Ground",
            mesh: Primitives.plane(width: 12, depth: 12),
            material: BasicMaterial(color: Vector3(0.7, 0.7, 0.7)))
        switch type {
        case .spot, .area:
            // Straight down over the occluder, cone/rect wide enough to light the ground around it.
            scene.addLight(type: type, intensity: 40, range: 25, castsShadows: true,
                           innerConeAngle: 0.5, outerConeAngle: 0.7, areaWidth: 1, areaHeight: 1,
                           position: Vector3(0, 5, 0), rotation: Vector3(-.pi / 2, 0, 0))
        default:
            scene.addLight(type: type, intensity: 40, range: 25, castsShadows: true, position: Vector3(2.5, 4, 0))
        }
        let occluder = scene.addMesh(
            name: "Emissive Occluder",
            mesh: Primitives.cube(size: 1.5),
            material: BasicMaterial(color: Vector3(0, 1, 0), isEmissive: true, lightingEnabled: false),
            position: Vector3(0, 0.9, 0))
        occluder.getComponent(MeshComponent.self)?.castsShadows = occluderCastsShadows

        let __pt3 = await renderer.renderImage(
            scene: scene,
            camera: camera,
            size: CGSize(width: 96, height: 96),
            supersampleFactor: 1)
        let image = try XCTUnwrap(__pt3)

        var total = 0
        for i in stride(from: 0, to: image.rgba8Pixels.count, by: 4) {
            total += Int(image.rgba8Pixels[i]) + Int(image.rgba8Pixels[i + 1]) + Int(image.rgba8Pixels[i + 2])
        }
        return total
    }

    func testEmissiveOccluderCastsShadowWhenCastShadowsEnabled() async throws {
        let renderer = try MetalRenderer()
        let casting = try await renderTotalBrightness(occluderCastsShadows: true, renderer: renderer)
        let notCasting = try await renderTotalBrightness(occluderCastsShadows: false, renderer: renderer)
        XCTAssertLessThan(
            casting, notCasting,
            "an emissive occluder with castsShadows must darken the ground with its shadow (raster/RT parity)")
    }

    func testEmissiveOccluderCastsSpotAndAreaShadowMapShadows() async throws {
        let renderer = try MetalRenderer()
        for type in [LightType.spot, .area] {
            let casting = try await renderTotalBrightness(light: type, occluderCastsShadows: true, renderer: renderer)
            let notCasting = try await renderTotalBrightness(light: type, occluderCastsShadows: false, renderer: renderer)
            XCTAssertLessThan(
                casting, notCasting,
                "an emissive occluder with castsShadows must shadow a \(type) light's map like a lit one "
                    + "(casting \(casting), not casting \(notCasting))")
        }
    }
}

//
//  AreaLightPathTracerTests.swift
//  AtomicBaseTests
//
// Path-tracer parity for analytic rect area lights: packing carries the rect
//  basis/extents (PT type 4), and the PT direct-lighting rect NEE brightens a floor with the same
//  one-sided semantics as the raster LTC path (direction/value + identity assertions).
//

import XCTest
import Metal
@testable import AtomicBase

@MainActor
final class AreaLightPathTracerTests: XCTestCase {

    func testPackLightsEncodesAreaRectBasisAndExtents() {
        let lights = [RenderLight(
            type: .area, position: Vector3(0, 2, 0), direction: Vector3(0, -1, 0),
            color: Vector3(1, 1, 1), intensity: 2, range: 12,
            areaWidth: 3, areaHeight: 1.5, areaTangent: Vector3(1, 0, 0), isTwoSided: true
        )]
        let packed = MetalPathTracerPass.packLights(lights)
        // PT type encoding: 4 = analytic rect area light (3 is the PT's ambient slot).
        XCTAssertEqual(packed[0].positionAndType.w, 4)
        XCTAssertEqual(packed[0].areaTangentAndHalfWidth.x, 1, accuracy: 1e-5)
        XCTAssertEqual(packed[0].areaTangentAndHalfWidth.w, 1.5, accuracy: 1e-5)  // half-width
        XCTAssertEqual(packed[0].areaData.x, 0.75, accuracy: 1e-5)                // half-height
        XCTAssertEqual(packed[0].areaData.y, 1)                                   // two-sided
        // Non-area lights keep zeroed area slots (byte-identical packing).
        let point = MetalPathTracerPass.packLights([RenderLight(
            type: .point, position: .zero, direction: Vector3(0, -1, 0),
            color: Vector3(1, 1, 1), intensity: 1, range: 5
        )])
        XCTAssertEqual(point[0].areaTangentAndHalfWidth, .zero)
        XCTAssertEqual(point[0].areaData, .zero)
    }

    private func renderPTFloorBrightness(rotation: Vector3, renderer: MetalPathTracerStillImageRenderer,
                                         library: MTLLibrary, device: MTLDevice) async throws -> Int {
        let scene = Scene(environment: SceneEnvironment(
            background: .color(Vector3(0, 0, 0), colorEncoding: .linear),
            ambientLight: .none))
        let cameraNode = scene.addCamera(position: Vector3(0, 3, 5), lookAt: .zero, fov: 50)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        scene.addLight(
            type: .area,
            intensity: 6,
            range: 20,
            areaWidth: 2,
            areaHeight: 1,
            position: Vector3(0, 2, 0),
            rotation: rotation
        )
        scene.addMesh(
            name: "Floor",
            mesh: Primitives.plane(width: 8, depth: 8),
            material: BasicMaterial(color: Vector3(0.6, 0.6, 0.6), roughness: 0.5)
        )
        let snapshot = SceneRenderSnapshot.make(scene: scene, camera: camera)
        let rendered = await renderer.renderImage(
            snapshot: snapshot,
            backend: .compute,
            targetWidth: 32,
            targetHeight: 32,
            supersampleFactor: 1,
            exposure: 0,
            toneMappingMode: .none,
            qualitySettings: RendererPathTracerSettings(),
            library: library,
            resourceCache: MetalResourceCache(device: device)
        )
        let image = try XCTUnwrap(rendered)
        var total = 0
        for i in stride(from: 0, to: image.rgba8Pixels.count, by: 4) {
            total += Int(image.rgba8Pixels[i]) + Int(image.rgba8Pixels[i + 1]) + Int(image.rgba8Pixels[i + 2])
        }
        return total
    }

    func testPathTracerRectNEEBrightensFloorWithOneSidedSemantics() async throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal device unavailable") }
        let queue = try XCTUnwrap(device.makeCommandQueue())
        let library = try makeAtomicBaseLibrary(device: device)
        let renderer = await RenderActor.shared.run {
            MetalPathTracerStillImageRenderer(device: device, queue: queue)
        }

        // Rect facing the floor lights it; the same rect flipped away (one-sided) leaves it black.
        let lit = try await renderPTFloorBrightness(
            rotation: Vector3(-.pi / 2, 0, 0), renderer: renderer, library: library, device: device)
        let facingAway = try await renderPTFloorBrightness(
            rotation: Vector3(.pi / 2, 0, 0), renderer: renderer, library: library, device: device)
        XCTAssertGreaterThan(lit, facingAway, "PT rect NEE must light the floor the rect faces")
        XCTAssertEqual(facingAway, 0, "one-sided rect facing away contributes nothing in PT")
    }

    private func makeAtomicBaseLibrary(device: MTLDevice) throws -> MTLLibrary {
        let testBundle = Bundle(for: AreaLightPathTracerTests.self)
        for bundle in [testBundle, Bundle.main] {
            if let url = bundle.url(forResource: "Atomic_AtomicBase", withExtension: "bundle"),
               let resourceBundle = Bundle(url: url),
               let library = try? device.makeDefaultLibrary(bundle: resourceBundle) {
                return library
            }
            if let library = try? device.makeDefaultLibrary(bundle: bundle) {
                return library
            }
        }
        throw XCTSkip("AtomicBase Metal library unavailable")
    }
}

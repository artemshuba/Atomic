import XCTest
import CoreGraphics
@testable import AtomicBase

/// Differential regression tests. The software `.compute` BVH backend is the trusted oracle — it touches no
/// acceleration structure and has always been correct — so the hardware `.automatic` MetalRT backend must
/// converge to the same image. This is the A/B that localized the BLAS-residency collapse; kept as a
/// standing guard over a few scenes it catches ANY hardware-path divergence (residency, intersector, or
/// resource binding), region by region rather than just on a global average that can hide a local hole.
@MainActor
final class PathTracerBackendParityTests: XCTestCase {
    private let size = CGSize(width: 480, height: 270)
    private let gridN = 6

    private func makeRenderer(backend: RayTracingBackend, samples: Int) throws -> MetalRenderer {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Metal unavailable") }
        let renderer = try MetalRenderer()
        renderer.renderMode = .pathTracer
        renderer.pathTracerBackend = backend
        renderer.pathTracerSettings = RendererPathTracerSettings(
            maxBounces: 4,
            denoiseStrength: 0,          // compare the raw integrator, not the resolve filter
            upscalerMode: .native,
            samplingBudget: .fixedSamples(samples),
            lightSampling: .nee
        )
        return renderer
    }

    /// Downsamples the image to a `gridN × gridN` grid of mean luma so a localized divergence (one region
    /// going dark) is caught, not averaged away.
    private func gridLuma(_ image: RenderedImage) -> [Double] {
        var sums = [Double](repeating: 0, count: gridN * gridN)
        var counts = [Int](repeating: 0, count: gridN * gridN)
        for y in 0..<image.height {
            let gy = min(gridN - 1, y * gridN / image.height)
            for x in 0..<image.width {
                let gx = min(gridN - 1, x * gridN / image.width)
                let base = (y * image.width + x) * 4
                let luma = 0.299 * Double(image.rgba8Pixels[base])
                    + 0.587 * Double(image.rgba8Pixels[base + 1])
                    + 0.114 * Double(image.rgba8Pixels[base + 2])
                let cell = gy * gridN + gx
                sums[cell] += luma
                counts[cell] += 1
            }
        }
        return zip(sums, counts).map { $1 > 0 ? $0 / Double($1) : 0 }
    }

    private func renderGrid(
        _ scene: () -> (Scene, Node), backend: RayTracingBackend, samples: Int
    ) async throws -> [Double] {
        let renderer = try makeRenderer(backend: backend, samples: samples)
        let (builtScene, camera) = scene()
        let image = await renderer.renderImage(scene: builtScene, camera: camera, size: size, supersampleFactor: 1)
        return gridLuma(try XCTUnwrap(image))
    }

    private func assertBackendsAgree(_ scene: @escaping () -> (Scene, Node), _ name: String) async throws {
        let compute = try await renderGrid(scene, backend: .compute, samples: 64)
        let hardware = try await renderGrid(scene, backend: .automatic, samples: 64)
        let mean = compute.reduce(0, +) / Double(compute.count)
        XCTAssertGreaterThan(mean, 20, "\(name): the reference scene should be clearly lit")
        for i in 0..<compute.count {
            XCTAssertEqual(
                hardware[i], compute[i], accuracy: max(10, compute[i] * 0.2),
                "\(name): hardware/compute divergence in grid cell \(i) "
                + "(compute \(compute[i]), hardware \(hardware[i]))")
        }
    }

    func testPillarsSceneBackendsAgree() async throws {
        try await assertBackendsAgree(Self.pillarsScene, "pillars")
    }

    func testClusterSceneBackendsAgree() async throws {
        try await assertBackendsAgree(Self.clusterScene, "cluster")
    }

    // MARK: - Scenes (fully synthetic, rebuilt per render so the two backends never share state)

    /// A few tall pillars casting shadows under an area + spot key — exercises soft shadows and analytic
    /// area/spot lighting on both backends.
    private static func pillarsScene() -> (Scene, Node) {
        let scene = Scene(environment: SceneEnvironment(
            background: .color(Vector3(0.01, 0.012, 0.015)),
            ambientLight: .color(Vector3(0.004, 0.004, 0.005))))
        let camera = scene.addCamera(position: Vector3(0, 3, 11), lookAt: Vector3(0, 1.5, 0), fov: 60)
        let concrete = BasicMaterial(color: Vector3(0.8, 0.8, 0.8))
        let cube = Primitives.cube(size: 1)
        scene.addMesh(name: "Floor", mesh: cube, material: concrete,
                      position: Vector3(0, -0.1, 0), scale: Vector3(30, 0.2, 30), castsShadows: true)
        for (i, x) in [-4.0, -1.5, 1.5, 4.0].enumerated() {
            scene.addMesh(name: "Pillar\(i)", mesh: cube, material: concrete,
                          position: Vector3(Float(x), 2.5, Float(i) - 1.5),
                          scale: Vector3(0.7, 5, 0.7), castsShadows: true)
        }
        scene.addLight(name: "Key", type: .area, color: Vector3(1, 0.95, 0.85), intensity: 16, range: 40,
                       sourceRadius: 1.0, castsShadows: true, areaWidth: 8, areaHeight: 2,
                       position: Vector3(0, 10, 0), rotation: Vector3(-1.5708, 0, 0))
        scene.addLight(name: "Spot", type: .spot, color: Vector3(1, 0.97, 0.9), intensity: 60, range: 40,
                       sourceRadius: 0.3, castsShadows: true, innerConeAngle: 0.2, outerConeAngle: 0.4,
                       position: Vector3(0, 11, -2), rotation: Vector3(-1.5708, 0, 0))
        return (scene, camera)
    }

    /// A denser cluster of boxes lit by several point lights from different sides — a different geometry and
    /// light mix so the parity check is not tied to one scene topology.
    private static func clusterScene() -> (Scene, Node) {
        let scene = Scene(environment: SceneEnvironment(
            background: .color(Vector3(0.01, 0.01, 0.012)),
            ambientLight: .color(Vector3(0.003, 0.003, 0.004))))
        let camera = scene.addCamera(position: Vector3(0, 5, 13), lookAt: Vector3(0, 1, 0), fov: 60)
        let concrete = BasicMaterial(color: Vector3(0.78, 0.78, 0.8))
        let cube = Primitives.cube(size: 1)
        scene.addMesh(name: "Floor", mesh: cube, material: concrete,
                      position: Vector3(0, -0.1, 0), scale: Vector3(30, 0.2, 30), castsShadows: true)
        for row in 0..<5 {
            for col in 0..<5 {
                scene.addMesh(name: "Box\(row)_\(col)", mesh: cube, material: concrete,
                              position: Vector3(Float(col - 2) * 2.2, 1, Float(row - 2) * 2.2),
                              scale: Vector3(1, 2, 1), castsShadows: true)
            }
        }
        scene.addLight(name: "P1", type: .point, color: Vector3(1, 0.9, 0.8), intensity: 40, range: 25,
                       sourceRadius: 0.5, castsShadows: true, position: Vector3(-6, 6, 6))
        scene.addLight(name: "P2", type: .point, color: Vector3(0.8, 0.9, 1), intensity: 40, range: 25,
                       sourceRadius: 0.5, castsShadows: true, position: Vector3(6, 6, -4))
        scene.addLight(name: "P3", type: .point, color: Vector3(0.95, 0.95, 0.9), intensity: 25, range: 20,
                       sourceRadius: 0.5, castsShadows: false, position: Vector3(0, 8, 8))
        return (scene, camera)
    }
}

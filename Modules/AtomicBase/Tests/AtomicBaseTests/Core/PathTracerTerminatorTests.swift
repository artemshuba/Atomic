import CoreGraphics
import Foundation
import Metal
import XCTest
@testable import AtomicBase

/// The shadow terminator on coarse smooth-shaded meshes: secondary rays leave from the smooth surface
/// the vertex normals describe, so a light the shading normal sees is not blocked by the neighbouring
/// facet of the mesh's own polyhedron.
@MainActor
final class PathTracerTerminatorTests: XCTestCase {
    /// A 4×8 smooth-shaded sphere under one directional light from a low angle. Raster shades it with
    /// interpolated normals and never self-shadows at this scale, so its facets grade into each other;
    /// the path tracer used to trace shadow and bounce rays from the facet itself, and a facet whose
    /// plane faces away from the light — while its shading normals face toward it — came out as a hard
    /// dark wedge next to lit neighbours, and the terminator ran along facet edges instead of the
    /// smooth curve a sphere has.
    func testCoarseSmoothSphereHasNoFacetStepUnderALowLight() async throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Metal device unavailable") }
        let scene = Scene(environment: .init(background: .color(Vector3(0, 0, 0)), ambientLight: .none))
        let camera = scene.addCamera(position: Vector3(-0.6, 2.6, 2.2), lookAt: Vector3(0, 0.1, 0), fov: 30)
        scene.addMesh(name: "Polyhedron", mesh: Primitives.sphere(radius: 0.6, latitudeSegments: 4, longitudeSegments: 8),
                      material: BasicMaterial(color: Vector3(0.8, 0.8, 0.8), roughness: 1), position: Vector3(0, 0, 0))
        // A point light beside the sphere, a little above its top: the cap facets on the far side have
        // their plane facing away from it while their shading normals (toward the pole, straight up)
        // still see it.
        scene.addLight(type: .point, intensity: 6, range: 12, castsShadows: true, position: Vector3(1.6, 1.0, 0))
        let size = CGSize(width: 240, height: 240)
        camera.getComponent(CameraComponent.self)?.aspect = 1

        let configuration = RenderConfiguration(
            renderMode: .pathTracer, pathTracerBackend: .hardware, pathTracerMaximumDimension: 240,
            pathTracerSettings: RendererPathTracerSettings(
                maxBounces: 1, denoiseStrength: 0, upscalerMode: .native,
                samplingBudget: .convergeTo(samples: 64), pathTracerDisplayTransform: RendererToneMappingMode.none))
        let renderer = try MetalRenderer(configuration: configuration)
        defer { renderer.teardown() }
        var image: RenderedImage?
        for _ in 0..<80 {
            await Task.yield()
            image = renderer.renderPathTracerPreviewImageForTesting(scene: scene, camera: camera, size: size)
        }
        let rendered = try XCTUnwrap(image)
        let px = rendered.rgba8Pixels
        func lum(_ x: Int, _ y: Int) -> Float {
            let i = (y * rendered.width + x) * 4
            return (Float(px[i]) * 0.2126 + Float(px[i + 1]) * 0.7152 + Float(px[i + 2]) * 0.0722) / 255
        }
        // The lit/unlit boundary on a sphere is a smooth curve: trace it row by row (the leftmost
        // pixel above a luminance threshold) and require it to move by at most a few pixels per row.
        // The facet terminator instead follows facet edges, so the boundary jumps by a whole facet
        // width where the plane of one facet stops seeing the light.
        var maxJump = 0
        var previousBoundary: Int? = nil
        for y in 55..<170 {
            var boundary: Int? = nil
            for x in 0..<rendered.width where lum(x, y) > 0.15 {
                boundary = x
                break
            }
            if let boundary, let previousBoundary {
                maxJump = max(maxJump, abs(boundary - previousBoundary))
            }
            previousBoundary = boundary ?? previousBoundary
        }
        // Measured: 1 px per row with rays leaving from the smooth surface; a 19 px facet step from the
        // facet itself.
        XCTAssertLessThanOrEqual(maxJump, 4, "the terminator must follow the smooth surface, not the facets (max jump \(maxJump) px)")
    }
}

/// The same terminator on the raster path's ray-traced shadows: the mask pass re-traces the camera ray
/// to recover the hit triangle and its vertex normals (primitive data on the acceleration structure)
/// and starts its shadow rays from the smooth surface, as the path tracer does.
@MainActor
final class RayTracedShadowTerminatorTests: XCTestCase {
    func testCoarseSmoothSphereTerminatorFollowsTheSmoothSurface() async throws {
        guard let device = MTLCreateSystemDefaultDevice(), device.supportsRaytracing else {
            throw XCTSkip("Hardware ray tracing unavailable")
        }
        let scene = Scene(environment: .init(background: .color(Vector3(0, 0, 0)), ambientLight: .none))
        let camera = scene.addCamera(position: Vector3(-0.6, 2.6, 2.2), lookAt: Vector3(0, 0.1, 0), fov: 30)
        scene.addMesh(name: "Polyhedron", mesh: Primitives.sphere(radius: 0.6, latitudeSegments: 4, longitudeSegments: 8),
                      material: BasicMaterial(color: Vector3(0.8, 0.8, 0.8), roughness: 1), position: Vector3(0, 0, 0))
        scene.addLight(type: .point, intensity: 6, range: 12, castsShadows: true, shadowTechnique: .rayTraced,
                       position: Vector3(1.6, 1.0, 0))
        let size = CGSize(width: 240, height: 240)
        camera.getComponent(CameraComponent.self)?.aspect = 1

        let renderer = try MetalRenderer()
        defer { renderer.teardown() }
        renderer.antiAliasing = RendererAntiAliasingSettings(mode: .msaa(4))
        let rendered = await renderer.renderAccumulatedImage(scene: scene, camera: camera, size: size, frames: 8)
        let image = try XCTUnwrap(rendered)
        XCTAssertTrue(renderer.stats.rayTracedShadowRayCount > 0, "the light must actually be ray-traced")
        let px = image.rgba8Pixels
        func lum(_ x: Int, _ y: Int) -> Float {
            let i = (y * image.width + x) * 4
            return (Float(px[i]) * 0.2126 + Float(px[i + 1]) * 0.7152 + Float(px[i + 2]) * 0.0722) / 255
        }
        var maxJump = 0
        var previousBoundary: Int? = nil
        for y in 55..<170 {
            var boundary: Int? = nil
            for x in 0..<image.width where lum(x, y) > 0.15 {
                boundary = x
                break
            }
            if let boundary, let previousBoundary {
                maxJump = max(maxJump, abs(boundary - previousBoundary))
            }
            previousBoundary = boundary ?? previousBoundary
        }
        // Measured: 1 px per row with shadow rays leaving from the smooth surface; a 9 px facet step
        // from the depth-reconstructed facet.
        XCTAssertLessThanOrEqual(maxJump, 4, "the ray-traced shadow terminator must follow the smooth surface (max jump \(maxJump) px)")
    }
}

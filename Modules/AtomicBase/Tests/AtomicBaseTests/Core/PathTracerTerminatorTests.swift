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

    /// The hollow of a closed, coarse, smooth-shaded bowl under an even sky, from straight above. There the smooth
    /// surface lies below the facets, and a ray that started from it met the bowl's own facet from inside: the hollow
    /// came out with black dots and lines. Every point of it sees the sky, so none may be dark.
    func testCoarseSmoothHollowHasNoBlackPixelsUnderAnEvenSky() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal device unavailable") }
        let scene = Scene(environment: .init(background: .color(Vector3(1, 1, 1)), ambientLight: .none))
        let camera = scene.addCamera(position: Vector3(0, 0.6, 0.001), lookAt: Vector3(0, -0.06, 0), fov: 24)
        camera.getComponent(CameraComponent.self)?.aspect = 1
        scene.addMesh(name: "Bowl", mesh: Self.closedBowl(radius: 0.12, thickness: 0.06, spacing: 0.026),
                      material: BasicMaterial(color: Vector3(0.8, 0.8, 0.8), roughness: 1), position: Vector3(0, 0, 0))

        let backends: [RayTracingBackend] = device.supportsRaytracing ? [.compute, .hardware] : [.compute]
        for backend in backends {
            let image = try pathTracedStill(of: scene, from: camera, backend: backend)
            let luminances = Self.hollowLuminances(of: image, radius: 0.4)
            let median = luminances[luminances.count / 2]
            let darkest = luminances[0]
            // Measured: a median of 0.66 and a darkest of 0.59; both were 0 with rays leaving from under the facets.
            XCTAssertGreaterThan(darkest, 0.75 * median, "\(backend): the hollow has a dark pixel (median \(median))")
        }
    }

    /// A coarse smooth sphere lit only by an emissive panel behind the camera. Light sampling aims a shadow ray
    /// at a point on the panel from the smooth surface, which stands up to a quarter of a triangle off the facet;
    /// the ray's length was measured from the facet, so it ran on past the point, met the panel itself and took it
    /// for a blocker: a dark dot in the middle of every triangle. The coarse sphere must take as much light from
    /// the panel as a finely tessellated one, whose smooth surface hardly leaves its facets.
    func testCoarseSmoothSphereSeesAnEmissiveMeshWithoutFalseShadow() throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Metal device unavailable") }
        let coarse = try emitterLitSphereLuminance(latitudeSegments: 8)
        let fine = try emitterLitSphereLuminance(latitudeSegments: 96)
        // Measured: coarse 0.997 of fine with the ray measured from its start; 0.18 from the facet.
        XCTAssertEqual(coarse, fine, accuracy: 0.03 * fine,
                       "the coarse sphere lost light to its emitter's own surface (coarse \(coarse), fine \(fine))")
    }

    /// Mean luminance of the middle of a 0.6 m smooth sphere lit only by an emissive panel behind the camera.
    private func emitterLitSphereLuminance(latitudeSegments: Int) throws -> Float {
        let scene = Scene(environment: .init(background: .color(Vector3(0, 0, 0)), ambientLight: .none))
        let camera = scene.addCamera(position: Vector3(0, 0, 3), lookAt: .zero, fov: 30)
        camera.getComponent(CameraComponent.self)?.aspect = 1
        scene.addMesh(name: "Sphere",
                      mesh: Primitives.sphere(radius: 0.6, latitudeSegments: latitudeSegments,
                                              longitudeSegments: latitudeSegments * 2),
                      material: BasicMaterial(color: Vector3(0.8, 0.8, 0.8), roughness: 1), position: .zero)
        let panel = BasicMaterial(color: Vector3(1, 1, 1), emissionColor: Vector3(1, 1, 1), emissionStrength: 4)
        scene.addMesh(name: "Panel", mesh: Primitives.cube(size: 1), material: panel, position: Vector3(0, 0, 10),
                      scale: Vector3(3, 3, 0.05))

        let luminances = Self.hollowLuminances(of: try pathTracedStill(of: scene, from: camera, backend: .compute),
                                               radius: 0.15)
        return luminances.reduce(0, +) / Float(luminances.count)
    }

    /// The luminances of the pixels within `radius` (a share of the image's width) of its middle, darkest first.
    fileprivate static func hollowLuminances(of image: RenderedImage, radius: Float) -> [Float] {
        let pixels = image.rgba8Pixels
        let middle = Float(image.width - 1) / 2
        let reach = radius * Float(image.width)
        var luminances: [Float] = []

        for y in 0..<image.height {
            for x in 0..<image.width where hypot(Float(x) - middle, Float(y) - middle) < reach {
                let i = (y * image.width + x) * 4
                let sum = Float(pixels[i]) * 0.2126 + Float(pixels[i + 1]) * 0.7152 + Float(pixels[i + 2]) * 0.0722
                luminances.append(sum / 255)
            }
        }

        return luminances.sorted()
    }

    /// Half a hollow sphere, open upwards, as one closed mesh with smooth normals: its profile (the hollow from its
    /// bottom up, a rounded rim, the outside down to its bottom) turned about the y axis.
    fileprivate static func closedBowl(radius: Float, thickness: Float, spacing: Float) -> Mesh {
        var profile: [(position: SIMD2<Float>, normal: SIMD2<Float>)] = []
        func addArc(center: SIMD2<Float>, radius: Float, from start: Float, to end: Float, facing: Float) {
            let steps = max(Int((abs(end - start) * radius / spacing).rounded()), 1)
            // An arc's first point is the one before's last.
            for step in (profile.isEmpty ? 0 : 1)...steps {
                let angle = start + (end - start) * Float(step) / Float(steps)
                let outward = SIMD2<Float>(cos(angle), sin(angle))
                profile.append((center + radius * outward, facing * outward))
            }
        }
        addArc(center: .zero, radius: radius, from: -.pi / 2, to: 0, facing: -1)
        addArc(center: [radius + thickness / 2, 0], radius: thickness / 2, from: .pi, to: 0, facing: 1)
        addArc(center: .zero, radius: radius + thickness, from: 0, to: -.pi / 2, facing: 1)

        let columns = Int((2 * .pi * radius / spacing).rounded())
        var vertices: [Vertex] = []
        for (position, normal) in profile {
            for column in 0..<columns {
                let turn = 2 * Float.pi * Float(column) / Float(columns)
                let around = Vector3(cos(turn), 0, sin(turn))
                vertices.append(Vertex(
                    position: around * position.x + Vector3(0, position.y, 0), color: Vector3(1, 1, 1),
                    normal: around * normal.x + Vector3(0, normal.y, 0)))
            }
        }

        var indices: [UInt32] = []
        for row in 0..<(profile.count - 1) {
            for column in 0..<columns {
                let next = (column + 1) % columns
                let (a, b) = (UInt32(row * columns + column), UInt32(row * columns + next))
                let (c, d) = (a + UInt32(columns), b + UInt32(columns))
                // The first and the last row stand on the axis: half of their triangles are empty.
                if row < profile.count - 2 { indices += [a, d, c] }
                if row > 0 { indices += [a, b, d] }
            }
        }

        return Mesh(vertices: vertices, indices: indices)
    }

    /// A 240 px still of 64 samples, linear and without denoising.
    private func pathTracedStill(of scene: Scene, from camera: Node, backend: RayTracingBackend) throws -> RenderedImage {
        let configuration = RenderConfiguration(
            renderMode: .pathTracer, pathTracerBackend: backend, pathTracerMaximumDimension: 240,
            pathTracerSettings: RendererPathTracerSettings(
                maxBounces: 4, denoiseStrength: 0, upscalerMode: .native,
                samplingBudget: .convergeTo(samples: 64), pathTracerDisplayTransform: RendererToneMappingMode.none))
        let renderer = try MetalRenderer(configuration: configuration)
        defer { renderer.teardown() }

        var image: RenderedImage?
        for _ in 0..<80 {
            image = renderer.renderPathTracerPreviewImageForTesting(
                scene: scene, camera: camera, size: CGSize(width: 240, height: 240))
        }

        return try XCTUnwrap(image)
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

    /// The hollow of a closed, coarse, smooth-shaded bowl, from straight above, under a light the whole hollow sees.
    /// There the smooth surface lies below the facets, and a shadow ray that started from it met the bowl's own facet
    /// from inside.
    func testCoarseSmoothHollowHasNoFalseShadow() async throws {
        guard let device = MTLCreateSystemDefaultDevice(), device.supportsRaytracing else {
            throw XCTSkip("Hardware ray tracing unavailable")
        }
        let scene = Scene(environment: .init(background: .color(Vector3(0, 0, 0)), ambientLight: .none))
        let camera = scene.addCamera(position: Vector3(0, 5, 0.001), lookAt: Vector3(0, -0.5, 0), fov: 24)
        camera.getComponent(CameraComponent.self)?.aspect = 1
        let bowl = PathTracerTerminatorTests.closedBowl(radius: 1, thickness: 0.5, spacing: 0.25)
        scene.addMesh(name: "Bowl", mesh: bowl, material: BasicMaterial(color: Vector3(0.8, 0.8, 0.8), roughness: 1),
                      position: Vector3(0, 0, 0))
        // At the middle of the sphere the hollow is half of, so that it lights all of the hollow alike.
        scene.addLight(type: .point, intensity: 3, range: 12, castsShadows: true, shadowTechnique: .rayTraced,
                       position: Vector3(0, 0, 0))

        let renderer = try MetalRenderer()
        defer { renderer.teardown() }
        renderer.antiAliasing = RendererAntiAliasingSettings(mode: .msaa(4))
        let rendered = await renderer.renderAccumulatedImage(
            scene: scene, camera: camera, size: CGSize(width: 240, height: 240), frames: 8)
        let image = try XCTUnwrap(rendered)
        XCTAssertGreaterThan(renderer.stats.rayTracedShadowRayCount, 0, "the light must actually be ray-traced")

        let luminances = PathTracerTerminatorTests.hollowLuminances(of: image, radius: 0.4)
        let median = luminances[luminances.count / 2]
        let darkest = luminances[0]
        // Measured: both 0.72, as without a shadow; both were 0 with shadow rays leaving from under the facets.
        XCTAssertGreaterThan(darkest, 0.75 * median, "the hollow has a false shadow (median \(median))")
    }
}

import CoreGraphics
import Foundation
import Metal
import XCTest
@testable import AtomicBase

/// Transmissive surfaces in the GPU path tracer.
@MainActor
final class PathTracerTransmissionTests: XCTestCase {
    /// A clear glass sphere in a dark room stays dark. The scene has no lights and a black background,
    /// only a uniform ambient fill: an opaque white diffuse sphere would render at `albedo × ambient`,
    /// a `transmission = 1` sphere has no diffuse lobe and so nothing for the fill to light — every
    /// path through it ends on the black environment. The integrator used to add the ambient fill at
    /// every glass interface without scaling it by `(1 − transmission)`, and a clear sphere rendered
    /// as a bright milky ball (measured 0.85 of full white here; the benchmark's glass spheres read as
    /// frosted-opaque in every path-traced view).
    func testClearGlassInADarkRoomStaysDark() async throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Metal device unavailable") }
        let scene = Scene(environment: .init(background: .color(Vector3(0, 0, 0)),
                                             ambientLight: .color(Vector3(0.5, 0.5, 0.5))))
        let camera = scene.addCamera(position: Vector3(0, 0, 3), lookAt: Vector3(0, 0, 0), fov: 40)
        let glass = BasicMaterial(color: Vector3(1, 1, 1), roughness: 0.02, transmission: 1)
        glass.surface.ior = 1.5
        scene.addMesh(name: "Glass", mesh: Primitives.sphere(radius: 0.8, latitudeSegments: 32, longitudeSegments: 64),
                      material: glass, position: Vector3(0, 0, 0))
        // Control: an opaque white sphere beside it must be lit by the fill, so the assertion below
        // measures the transmission term and not a broken ambient.
        scene.addMesh(name: "Opaque", mesh: Primitives.sphere(radius: 0.3, latitudeSegments: 24, longitudeSegments: 48),
                      material: BasicMaterial(color: Vector3(1, 1, 1), roughness: 1), position: Vector3(1.25, 0, 0))

        let size = CGSize(width: 160, height: 120)
        let configuration = RenderConfiguration(
            renderMode: .pathTracer, pathTracerBackend: .hardware, pathTracerMaximumDimension: 160,
            pathTracerSettings: RendererPathTracerSettings(
                maxBounces: 8, denoiseStrength: 0, upscalerMode: .native,
                samplingBudget: .convergeTo(samples: 64), pathTracerDisplayTransform: RendererToneMappingMode.none))
        let renderer = try MetalRenderer(configuration: configuration)
        defer { renderer.teardown() }
        var image: RenderedImage?
        for _ in 0..<80 {
            await Task.yield()
            image = renderer.renderPathTracerPreviewImageForTesting(scene: scene, camera: camera, size: size)
        }
        let pixels = try XCTUnwrap(image).rgba8Pixels
        let width = image!.width

        func meanLuminance(x0: Int, x1: Int, y0: Int, y1: Int) -> Float {
            var sum: Float = 0; var count: Float = 0
            for y in y0..<y1 { for x in x0..<x1 {
                let i = (y * width + x) * 4
                sum += (Float(pixels[i]) * 0.2126 + Float(pixels[i + 1]) * 0.7152 + Float(pixels[i + 2]) * 0.0722) / 255
                count += 1
            } }
            return sum / count
        }
        // Glass sphere centre (projects to the image centre) and the opaque control sphere to its right.
        let glassCentre = meanLuminance(x0: 70, x1: 90, y0: 50, y1: 70)
        let controlCentre = meanLuminance(x0: 134, x1: 146, y0: 54, y1: 66)

        XCTAssertGreaterThan(controlCentre, 0.3, "the opaque control sphere must be lit by the ambient fill (\(controlCentre))")
        XCTAssertLessThan(glassCentre, 0.08, "clear glass over a black world must stay dark (\(glassCentre))")
    }
}

/// Shading normals in the GPU path tracer.
@MainActor
final class PathTracerShadingNormalTests: XCTestCase {
    /// A coarse sphere must shade like a fine one: the hit interpolates the mesh's vertex normals
    /// (the raster path's smooth shading), so tessellation changes the silhouette, not the shading
    /// across a face. Before the vertex-normal lanes existed every hit shaded with the face normal and
    /// a 12×24 sphere that looked smooth in the viewport rendered faceted in the path tracer.
    /// Compared on the interior of the projected disc, away from the silhouette the tessellation
    /// legitimately moves.
    func testCoarseSphereShadesLikeAFineOne() async throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Metal device unavailable") }
        let size = CGSize(width: 160, height: 160)

        func render(latitude: Int, longitude: Int) async throws -> [Float] {
            let scene = Scene(environment: .init(background: .color(Vector3(0, 0, 0)), ambientLight: .none))
            let camera = scene.addCamera(position: Vector3(0, 0, 4), lookAt: Vector3(0, 0, 0), fov: 35)
            scene.addMesh(name: "Sphere",
                          mesh: Primitives.sphere(radius: 1, latitudeSegments: latitude, longitudeSegments: longitude),
                          material: BasicMaterial(color: Vector3(0.8, 0.8, 0.8), roughness: 1))
            scene.addLight(type: .directional, intensity: 1.5, rotation: Vector3(-0.6, 0.7, 0))
            let configuration = RenderConfiguration(
                renderMode: .pathTracer, pathTracerBackend: .hardware, pathTracerMaximumDimension: 160,
                pathTracerSettings: RendererPathTracerSettings(
                    maxBounces: 1, denoiseStrength: 0, upscalerMode: .native,
                    samplingBudget: .convergeTo(samples: 32), pathTracerDisplayTransform: RendererToneMappingMode.none))
            let renderer = try MetalRenderer(configuration: configuration)
            defer { renderer.teardown() }
            var image: RenderedImage?
            for _ in 0..<48 {
                await Task.yield()
                image = renderer.renderPathTracerPreviewImageForTesting(scene: scene, camera: camera, size: size)
            }
            let pixels = try XCTUnwrap(image).rgba8Pixels
            return stride(from: 0, to: pixels.count, by: 4).map { Float(pixels[$0 + 1]) / 255 }
        }

        let coarse = try await render(latitude: 8, longitude: 16)
        let fine = try await render(latitude: 64, longitude: 128)

        // Interior disc: the sphere of radius 1 at distance 4 with a 35° vertical FOV projects to a
        // radius of ≈ 63 px on a 160-px image; compare inside 0.6 of that.
        let width = 160
        let centre = Float(width) / 2
        var totalError: Float = 0
        var maxError: Float = 0
        var count = 0
        for y in 0..<width {
            for x in 0..<width {
                let dx = Float(x) + 0.5 - centre, dy = Float(y) + 0.5 - centre
                guard dx * dx + dy * dy < 38 * 38 else { continue }
                let error = abs(coarse[y * width + x] - fine[y * width + x])
                totalError += error
                maxError = max(maxError, error)
                count += 1
            }
        }
        let meanError = totalError / Float(count)
        // Measured: 0.002 mean / 0.016 max with interpolated normals; 0.028 mean / 0.149 max with the
        // face normal (the facets) — the bounds sit between the two with room on both sides.
        XCTAssertLessThan(meanError, 0.01, "coarse vs fine sphere interior mean |Δ| \(meanError)")
        XCTAssertLessThan(maxError, 0.06, "coarse vs fine sphere interior max |Δ| \(maxError)")
    }
}

/// Refraction through solid glass and shadows cast by it.
@MainActor
final class PathTracerGlassTests: XCTestCase {
    private struct Rendered {
        let luminance: [Float]
        let rgb: [SIMD3<Float>]
        let width: Int
        let height: Int
        func lum(_ x: Int, _ y: Int) -> Float { luminance[y * width + x] }
        func color(_ x: Int, _ y: Int) -> SIMD3<Float> { rgb[y * width + x] }
    }

    private func render(_ scene: Scene, camera: Node, size: CGSize, bounces: Int = 8,
                        samples: Int = 64, frames: Int = 80) async throws -> Rendered {
        let configuration = RenderConfiguration(
            renderMode: .pathTracer, pathTracerBackend: .hardware, pathTracerMaximumDimension: Int(max(size.width, size.height)),
            pathTracerSettings: RendererPathTracerSettings(
                maxBounces: bounces, denoiseStrength: 0, upscalerMode: .native,
                samplingBudget: .convergeTo(samples: samples), pathTracerDisplayTransform: RendererToneMappingMode.none))
        let renderer = try MetalRenderer(configuration: configuration)
        defer { renderer.teardown() }
        var image: RenderedImage?
        for _ in 0..<frames {
            await Task.yield()
            image = renderer.renderPathTracerPreviewImageForTesting(scene: scene, camera: camera, size: size)
        }
        let rendered = try XCTUnwrap(image)
        let pixels = rendered.rgba8Pixels
        let luminance = stride(from: 0, to: pixels.count, by: 4).map {
            (Float(pixels[$0]) * 0.2126 + Float(pixels[$0 + 1]) * 0.7152 + Float(pixels[$0 + 2]) * 0.0722) / 255
        }
        let rgb = stride(from: 0, to: pixels.count, by: 4).map {
            SIMD3<Float>(Float(pixels[$0]), Float(pixels[$0 + 1]), Float(pixels[$0 + 2])) / 255
        }
        return Rendered(luminance: luminance, rgb: rgb, width: rendered.width, height: rendered.height)
    }

    private func glass(roughness: Float, color: Vector3 = Vector3(1, 1, 1)) -> BasicMaterial {
        let material = BasicMaterial(color: color, roughness: roughness, transmission: 1)
        material.surface.ior = 1.5
        return material
    }

    /// A parallel-faced slab does not bend a ray: it enters with η 1→1.5 and leaves with 1.5→1, so the
    /// exit direction equals the incident one and a striped wall seen through the slab keeps the stripe
    /// spacing of the wall beside it (only a small lateral shift). The dielectric branch used to decide
    /// entering/leaving from a normal that always faces the ray, so both interfaces refracted as entries
    /// and the exit bent the ray further — the wall through the slab rendered at a different scale.
    func testParallelSlabKeepsTheStripePeriod() async throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Metal device unavailable") }
        let scene = Scene(environment: .init(background: .color(Vector3(0, 0, 0)), ambientLight: .none))
        // Camera looks at a striped wall (z = -6) at 35° obliquity; a 0.6 m thick slab covers the lower
        // half of the view at z ≈ -2.
        let camera = scene.addCamera(position: Vector3(2.8, 0, 0), lookAt: Vector3(0, 0, -4), fov: 28)
        for i in -24..<24 {
            let shade: Float = (i % 2 == 0) ? 0.95 : 0.05
            scene.addMesh(name: "stripe\(i)", mesh: Primitives.cube(size: 1),
                          material: BasicMaterial(color: Vector3(shade, shade, shade), roughness: 1),
                          position: Vector3(Float(i) * 0.25 + 0.125, 0, -6), scale: Vector3(0.25, 6, 0.05))
        }
        scene.addMesh(name: "Slab", mesh: Primitives.cube(size: 1), material: glass(roughness: 0.0),
                      position: Vector3(0.6, -1.5, -2.2), scale: Vector3(4, 3, 0.6))
        scene.addLight(type: .directional, intensity: 2, rotation: Vector3(-0.3, 0.2, 0))
        let size = CGSize(width: 240, height: 240)
        camera.getComponent(CameraComponent.self)?.aspect = 1
        let image = try await render(scene, camera: camera, size: size, bounces: 6, samples: 48, frames: 60)

        // Stripe period along a row: mean distance between dark→bright transitions.
        func period(row: Int) -> Float {
            var edges: [Int] = []
            var previousBright = image.lum(0, row) > 0.3
            for x in 1..<image.width {
                let bright = image.lum(x, row) > 0.3
                if bright && !previousBright { edges.append(x) }
                previousBright = bright
            }
            guard edges.count >= 3 else { return 0 }
            return Float(edges.last! - edges.first!) / Float(edges.count - 1)
        }
        let directPeriod = period(row: 60)     // wall seen directly (upper half)
        let slabPeriod = period(row: 180)      // wall seen through the slab (lower half)
        XCTAssertGreaterThan(directPeriod, 4, "the direct view must resolve stripes (period \(directPeriod))")
        XCTAssertGreaterThan(slabPeriod, 4, "the view through the slab must resolve stripes (period \(slabPeriod))")
        // Measured: 12.5 vs 12.5 px with paired interfaces; 12.5 vs 8.9 px when every interface refracts
        // as an entry.
        XCTAssertEqual(slabPeriod / directPeriod, 1, accuracy: 0.12,
                       "a parallel slab must not rescale what is seen through it (\(slabPeriod) vs \(directPeriod))")
    }

    /// Frosted glass blurs what is behind it: a rough dielectric spreads refracted directions over the
    /// microfacet lobe, so stripes seen through a roughness-0.5 sphere lose most of their contrast
    /// while a roughness-0 sphere keeps them sharp. Transmission used to be a smooth dielectric at any
    /// roughness, and frosted glass rendered clear.
    func testRoughGlassBlursWhatIsBehindIt() async throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Metal device unavailable") }
        func contrast(roughness: Float) async throws -> Float {
            let scene = Scene(environment: .init(background: .color(Vector3(0, 0, 0)), ambientLight: .none))
            let camera = scene.addCamera(position: Vector3(0, 0, 3), lookAt: Vector3(0, 0, 0), fov: 30)
            for i in -16..<16 {
                let shade: Float = (i % 2 == 0) ? 0.95 : 0.05
                scene.addMesh(name: "stripe\(i)", mesh: Primitives.cube(size: 1),
                              material: BasicMaterial(color: Vector3(shade, shade, shade), roughness: 1),
                              position: Vector3(Float(i) * 0.12 + 0.06, 0, -1.5), scale: Vector3(0.12, 4, 0.05))
            }
            scene.addMesh(name: "Glass", mesh: Primitives.sphere(radius: 0.5, latitudeSegments: 48, longitudeSegments: 96),
                          material: glass(roughness: roughness), position: Vector3(0, 0, 0))
            scene.addLight(type: .directional, intensity: 2, rotation: Vector3(-0.2, 0.1, 0))
            let size = CGSize(width: 200, height: 200)
            camera.getComponent(CameraComponent.self)?.aspect = 1
            let image = try await render(scene, camera: camera, size: size, bounces: 6, samples: 64, frames: 80)
            // Row-wise stripe contrast inside the sphere's disc (radius ≈ 62 px → use 40 px).
            var values: [Float] = []
            for y in 80..<120 { for x in 60..<140 { values.append(image.lum(x, y)) } }
            let mean = values.reduce(0, +) / Float(values.count)
            let variance = values.reduce(0) { $0 + ($1 - mean) * ($1 - mean) } / Float(values.count)
            return sqrt(variance)
        }
        let clear = try await contrast(roughness: 0)
        let frosted = try await contrast(roughness: 0.5)
        // Measured: clear 0.31, frosted 0.04 — with the smooth-only dielectric both were 0.31.
        XCTAssertGreaterThan(clear, 0.15, "clear glass must keep the stripes visible (σ \(clear))")
        XCTAssertLessThan(frosted, clear * 0.5, "frosted glass must blur the stripes (σ \(frosted) vs clear \(clear))")
    }

    /// Glass casts a light shadow, not a black one: shadow rays pass through transmissive surfaces
    /// scaled by what they transmit (two Fresnel interfaces, the tint), so the floor in a clear slab's
    /// shadow stays lit. Shadow rays used to treat glass as opaque. The light comes in at 45° so the
    /// slab's shadow lands on floor the camera sees directly, beside the slab's own footprint.
    func testGlassCastsALightShadow() async throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Metal device unavailable") }
        let scene = Scene(environment: .init(background: .color(Vector3(0, 0, 0)), ambientLight: .none))
        let camera = scene.addCamera(position: Vector3(0, 8, 0.01), lookAt: Vector3(0, 0, 0), fov: 40)
        scene.addMesh(name: "Floor", mesh: Primitives.plane(width: 8, depth: 8),
                      material: BasicMaterial(color: Vector3(0.8, 0.8, 0.8), roughness: 1))
        // Slab footprint z ∈ [0.2, 2.2], floating 2 m up; the light comes in at 45° travelling toward −z
        // (the engine's light forward is −z, tilted down by 45° about x), so the slab's shadow lands on
        // z ∈ [−1.8, 0.2] and z < −1.9 is the open-floor control. The camera looks straight down.
        scene.addMesh(name: "Slab", mesh: Primitives.cube(size: 1), material: glass(roughness: 0.0),
                      position: Vector3(0, 2.0, 1.2), scale: Vector3(4, 0.2, 2))
        scene.addLight(type: .directional, intensity: 1, castsShadows: true, rotation: Vector3(-0.7854, 0, 0))
        let size = CGSize(width: 200, height: 200)
        camera.getComponent(CameraComponent.self)?.aspect = 1
        let image = try await render(scene, camera: camera, size: size, bounces: 1, samples: 32, frames: 48)
        // 40° FOV at 8 m sees z ∈ [−2.91, 2.91] across 200 rows → 34.4 px/m on the floor; the camera
        // sits at +z looking down, so +z is the bottom of the image (row = 100 + z × 34.4). The slab
        // top is 2 m nearer the camera and projects 4/3 larger, covering rows ≈ 109…200.
        func mean(zFrom: Float, zTo: Float) -> Float {
            let y0 = Int(100 + zFrom * 34.4), y1 = Int(100 + zTo * 34.4)
            var sum: Float = 0; var count: Float = 0
            for y in min(y0, y1)..<max(y0, y1) { for x in 80..<120 { sum += image.lum(x, y); count += 1 } }
            return sum / count
        }
        let shadowed = mean(zFrom: -1.5, zTo: -0.2)
        let open = mean(zFrom: -2.8, zTo: -2.0)
        let slabOnScreen = mean(zFrom: 0.6, zTo: 2.6)
        // The camera sees the slab itself at bounce 1 (dark: the path stops inside it), which pins the
        // image orientation: that band must be the dark one.
        XCTAssertLessThan(slabOnScreen, 0.1, "the slab must be where the geometry says it is (\(slabOnScreen))")
        // Measured: shadow 0.90 of the open floor with pass-through ((1 − F)² at 45°), 0.00 with opaque
        // shadow rays.
        XCTAssertGreaterThan(open, 0.2, "the open floor must be lit (\(open))")
        XCTAssertGreaterThan(shadowed, 0.5 * open, "glass must cast a light shadow (\(shadowed) vs open \(open))")
    }

    /// A tinted volume absorbs along the path inside it: Beer–Lambert with the authored attenuation
    /// colour at `attenuationDistance`, so a white wall seen through a 1 m green-attenuating slab comes
    /// out green. The attenuation lanes were packed but never applied — tinted glass rendered as clear
    /// glass with only the base-colour tint.
    func testVolumeAttenuationTintsTransmittedLight() async throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Metal device unavailable") }
        let scene = Scene(environment: .init(background: .color(Vector3(0, 0, 0)), ambientLight: .none))
        let camera = scene.addCamera(position: Vector3(0, 0, 4), lookAt: Vector3(0, 0, 0), fov: 30)
        scene.addMesh(name: "Wall", mesh: Primitives.cube(size: 1),
                      material: BasicMaterial(color: Vector3(0.9, 0.9, 0.9), roughness: 1),
                      position: Vector3(0, 0, -3), scale: Vector3(6, 6, 0.1))
        let tinted = glass(roughness: 0.0)
        tinted.surface.attenuationColor = Vector3(0.2, 0.9, 0.3)
        tinted.surface.colorEncoding = .linear
        tinted.surface.attenuationDistance = 1
        scene.addMesh(name: "Slab", mesh: Primitives.cube(size: 1), material: tinted,
                      position: Vector3(0.9, 0, 0), scale: Vector3(1.6, 3, 1))   // 1 m thick, right half of view
        scene.addLight(type: .directional, intensity: 2, rotation: Vector3(-0.3, 0.2, 0))
        let size = CGSize(width: 200, height: 200)
        camera.getComponent(CameraComponent.self)?.aspect = 1
        let image = try await render(scene, camera: camera, size: size, bounces: 6, samples: 48, frames: 60)
        func mean(x0: Int, x1: Int) -> SIMD3<Float> {
            var sum = SIMD3<Float>(0, 0, 0); var count: Float = 0
            for y in 90..<110 { for x in x0..<x1 { sum += image.color(x, y); count += 1 } }
            return sum / count
        }
        let direct = mean(x0: 20, x1: 60)      // wall seen directly
        let through = mean(x0: 140, x1: 180)   // wall seen through the slab
        XCTAssertGreaterThan(direct.x, 0.3, "the wall must be lit (\(direct))")
        XCTAssertLessThan(abs(direct.x - direct.y), 0.05, "the wall is neutral (\(direct))")
        // Measured through 1 m of (0.2, 0.9, 0.3) at distance 1: G/R = 2.0 in the sRGB-encoded output
        // (4.5 linear); exactly 1.0 without attenuation.
        XCTAssertGreaterThan(through.y / max(through.x, 0.01), 1.6,
                             "transmitted light must carry the volume tint (\(through))")
    }
}

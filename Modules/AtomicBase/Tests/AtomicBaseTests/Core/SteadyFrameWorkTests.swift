import AppKit
import MetalKit
import XCTest
@testable import AtomicBase

/// A frame in which only the camera moves repeats none of the work that prepares a scene: no texture
/// or mesh reaches the GPU again, no material is prepared again, no shadow that nothing touched is
/// drawn again. Each of those is held by a cache, and a cache that quietly stops working shows up
/// first as CPU time in the viewport, long before anyone sees a wrong picture.
///
/// The scene turns on what the Design viewport turns on (TAA, injected reflections, GTAO with its
/// temporal pass and denoise, sun and lamp shadows), so every pass that keeps a cache runs. The
/// counts are exact, so the test does not depend on the machine's speed or the build configuration.
@MainActor
final class SteadyFrameWorkTests: XCTestCase {
    /// Work a frame can repeat; every count is summed over the measured frames.
    private struct RepeatedWork: Equatable, CustomStringConvertible {
        var textureUploads = 0
        var textureCacheMisses = 0
        /// Texture lookups made while preparing materials: a prepared material keeps its maps.
        var materialMapLookups = 0
        var synchronousTextureLoads = 0
        var textureRedecodes = 0
        var meshUploads = 0
        var meshCacheMisses = 0
        var meshBufferReuploads = 0
        var environmentPreparations = 0
        var pointShadowRedraws = 0
        var spotShadowRedraws = 0
        var skyOcclusionRedraws = 0
        var sceneIndexRebuilds = 0
        var drawBufferAllocations = 0
        var featureEdgeExtractions = 0

        var description: String {
            Mirror(reflecting: self).children
                .compactMap { child in (child.value as? Int).flatMap { $0 == 0 ? nil : "\(child.label ?? "?") \($0)" } }
                .joined(separator: ", ")
        }

        mutating func add(_ stats: RendererStats) {
            textureUploads += stats.textureUploadCount
            textureCacheMisses += stats.textureCacheMissCount
            materialMapLookups += stats.textureCacheHitCount
            synchronousTextureLoads += stats.synchronousTextureLoadCount
            textureRedecodes += stats.textureRedecodeCount
            meshUploads += stats.meshUploadCount
            meshCacheMisses += stats.meshCacheMissCount
            meshBufferReuploads += stats.meshBufferReuploadCount
            environmentPreparations += stats.iblPrepareCount
            pointShadowRedraws += stats.pointShadowRerenderCount
            spotShadowRedraws += stats.spotShadowRerenderCount
            skyOcclusionRedraws += stats.skyOcclusionRedrawCount
            sceneIndexRebuilds += stats.indexRebuildCount
            drawBufferAllocations += stats.forwardDrawBufferAllocationCount
            featureEdgeExtractions += stats.featureEdgeExtractionCount
        }
    }

    private final class Driver: NSObject, MTKViewDelegate {
        var draw: (() -> Void)?

        func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {}

        func draw(in view: MTKView) {
            draw?()
        }
    }

    /// Frames before the steady state: uploads land, histories fill, caches settle.
    private static let warmUpFrameCount = 30
    private static let measuredFrameCount = 60
    /// How far the camera turns per frame, radians: a slow orbit, as when the user drags.
    private static let orbitStep: Float = 0.02
    private static let viewSize = CGSize(width: 512, height: 384)

    func testAnOrbitingCameraRepeatsNoPreparationWork() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal unavailable") }

        let view = MTKView(frame: CGRect(origin: .zero, size: Self.viewSize), device: device)
        view.isPaused = true
        view.enableSetNeedsDisplay = false
        view.autoResizeDrawable = false
        view.drawableSize = Self.viewSize
        let window = NSWindow(contentRect: view.frame, styleMask: [.borderless], backing: .buffered, defer: false)
        window.contentView = view
        let renderer = try makeRenderer(view: view)
        let driver = Driver()
        view.delegate = driver
        defer {
            driver.draw = nil
            renderer.teardown()
            view.delegate = nil
            window.contentView = nil
        }

        let scene = Self.makeRoom()
        let camera = try XCTUnwrap(scene.activeCamera)
        var repeated = RepeatedWork()
        var lastStats = renderer.stats
        for frame in 0..<(Self.warmUpFrameCount + Self.measuredFrameCount) {
            let angle = Float(frame) * Self.orbitStep
            camera.position = Vector3(6 * sin(angle), 3, 6 * cos(angle))
            camera.lookAt(target: Vector3(0, 0.5, 0))
            try render(scene, renderer: renderer, driver: driver, view: view)
            lastStats = renderer.stats
            if frame >= Self.warmUpFrameCount {
                repeated.add(lastStats)
            }
        }

        XCTAssertEqual(repeated, RepeatedWork(), "repeated over \(Self.measuredFrameCount) frames: \(repeated)")
        XCTAssertTrue(lastStats.usedTemporalAntiAliasing, "the steady frame must run the temporal passes")
        XCTAssertTrue(lastStats.usedReducedResolutionAmbientOcclusion, "the steady frame must run the AO chain")
        XCTAssertGreaterThan(lastStats.drawCallCount, 0)
    }

    private func makeRenderer(view: MTKView) throws -> MetalRenderer {
        let renderer = try MetalRenderer()
        try renderer.attachTo(view: view)
        renderer.updateDrawableSize(to: view.drawableSize)
        renderer.collectsDetailedStats = true
        renderer.antiAliasing = RendererAntiAliasingSettings(mode: .temporal)
        renderer.ambientOcclusion = RendererAmbientOcclusionSettings(
            isEnabled: true, resolutionScale: 0.5, denoiseStrength: 0.5, technique: .gtao)
        renderer.screenSpaceReflection = RendererScreenSpaceReflectionSettings(
            isEnabled: true, replacesEnvironment: true)
        return renderer
    }

    private func render(_ scene: Scene, renderer: MetalRenderer, driver: Driver, view: MTKView) throws {
        let presented = expectation(description: "frame")
        driver.draw = {
            renderer.render(scene: scene, cameraOverride: nil) { outcome in
                XCTAssertEqual(outcome, .presented)
                presented.fulfill()
            }
        }
        view.draw()
        wait(for: [presented], timeout: 30)
        XCTAssertEqual(renderer.stats.frameStatus, .rendered)
    }

    /// A small furnished room: textured floor and walls, a few dozen textured and plain pieces, a
    /// glossy one for reflections, the sun and a shadow-casting lamp.
    private static func makeRoom() -> Scene {
        let scene = Scene()
        _ = scene.addCamera(position: Vector3(0, 3, 6), lookAt: Vector3(0, 0.5, 0), far: 100)
        let wood = TextureMaterial(diffuse: .generated(checker(seed: 1), colorEncoding: .sRGB))
        let fabric = TextureMaterial(diffuse: .generated(checker(seed: 2), colorEncoding: .sRGB))
        _ = scene.addMesh(name: "Floor", mesh: Primitives.plane(width: 8, depth: 8), material: wood,
                          castsShadows: true)
        _ = scene.addMesh(name: "Back Wall", mesh: Primitives.cube(size: 1), material: fabric,
                          position: Vector3(0, 1.25, -4), scale: Vector3(8, 2.5, 0.1), castsShadows: true)
        _ = scene.addMesh(name: "Side Wall", mesh: Primitives.cube(size: 1), material: BasicMaterial(),
                          position: Vector3(-4, 1.25, 0), scale: Vector3(0.1, 2.5, 8), castsShadows: true)

        let pieces: [any Material] = [wood, fabric, BasicMaterial()]
        for index in 0..<36 {
            let mesh = index.isMultiple(of: 3) ? Primitives.sphere(radius: 0.25) : Primitives.cube(size: 0.4)
            _ = scene.addMesh(name: "Piece \(index)", mesh: mesh, material: pieces[index % pieces.count],
                              position: Vector3(Float(index % 6) - 2.5, 0.25, Float(index / 6) - 2.5),
                              castsShadows: true)
        }
        _ = scene.addMesh(name: "Mirror", mesh: Primitives.cube(size: 1), material: glossy(),
                          position: Vector3(2, 1, -3.9), scale: Vector3(1.2, 1.2, 0.02))

        _ = scene.addLight(type: .directional, intensity: 1, castsShadows: true, rotation: Vector3(-0.8, 0.5, 0))
        _ = scene.addLight(type: .point, intensity: 2, range: 6, castsShadows: true, position: Vector3(1, 2, 1))
        return scene
    }

    private static func glossy() -> BasicMaterial {
        let material = BasicMaterial()
        material.roughness = 0.05
        material.metallic = 1
        return material
    }

    /// An 8×8 two-tone texture; `seed` makes each material's texture its own.
    private static func checker(seed: UInt8) -> TextureAsset {
        let size = 8
        var bytes: [UInt8] = []
        for y in 0..<size {
            for x in 0..<size {
                let light: UInt8 = (x + y).isMultiple(of: 2) ? 200 : 90
                bytes += [light, light &- seed &* 20, light &+ seed &* 10, 255]
            }
        }
        return TextureAsset(width: size, height: size, bytes: bytes)
    }
}

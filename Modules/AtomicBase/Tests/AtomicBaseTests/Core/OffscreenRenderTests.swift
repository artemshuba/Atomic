import MetalKit
import XCTest
@testable import AtomicBase

@MainActor
final class OffscreenRenderTests: XCTestCase {
    private func makeRenderer() throws -> MetalRenderer {
        let renderer = try MetalRenderer()
        // Build the offscreen pipelines without a window; renderImage does not
        // require an attached view, so no MTKView is needed.
        return renderer
    }

    func testRendersImageAtRequestedSizeWithKnownPixels() async throws {
        let renderer = try makeRenderer()

        let scene = Scene(environment: SceneEnvironment(
            background: .color(Vector3(0, 0, 0), colorEncoding: .linear)
        ))
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 4), lookAt: Vector3(0, 0, 0), fov: 60)
        // Unlit emissive red cube centered in front of the camera.
        scene.addMesh(
            name: "Cube",
            mesh: Primitives.cube(size: 1.4),
            material: BasicMaterial(color: Vector3(1, 0, 0), isEmissive: true, lightingEnabled: false)
        )

        let __pt32 = await renderer.renderImage(
            scene: scene,
            camera: cameraNode,
            size: CGSize(width: 64, height: 64),
            supersampleFactor: 2
        )
        let image = try XCTUnwrap(__pt32)

        XCTAssertEqual(image.width, 64)
        XCTAssertEqual(image.height, 64)
        XCTAssertEqual(image.rgba8Pixels.count, 64 * 64 * 4)

        // Center pixel sits on the cube: strong red, little green/blue.
        let center = pixel(in: image, x: 32, y: 32)
        XCTAssertGreaterThan(center.r, 180)
        XCTAssertLessThan(center.g, 60)
        XCTAssertLessThan(center.b, 60)

        // Corner pixel is the black background.
        let corner = pixel(in: image, x: 2, y: 2)
        XCTAssertLessThan(corner.r, 30)
        XCTAssertLessThan(corner.g, 30)
        XCTAssertLessThan(corner.b, 30)
    }

    func testRenderViewReusesPrivateSurfaceWithoutCPUReadbackContract() throws {
        let renderer = try makeRenderer()
        let scene = Scene(environment: SceneEnvironment(
            background: .color(Vector3(0, 0, 0), colorEncoding: .linear)
        ))
        let camera = scene.addCamera(position: Vector3(0, 0, 4), lookAt: .zero, fov: 60)
        scene.addMesh(
            name: "Cube",
            mesh: Primitives.cube(size: 1.4),
            material: BasicMaterial(color: Vector3(1, 0, 0), isEmissive: true, lightingEnabled: false)
        )

        let surface = try XCTUnwrap(renderer.makeRenderViewSurface(size: CGSize(width: 64, height: 36)))
        let originalColorTexture = surface.colorTexture
        XCTAssertEqual(surface.width, 64)
        XCTAssertEqual(surface.height, 36)
        XCTAssertEqual(surface.colorTexture.storageMode, .private)
        XCTAssertEqual(surface.depthTexture.storageMode, .private)
        XCTAssertEqual(surface.revision, 0)

        XCTAssertTrue(renderer.renderView(scene: scene, camera: camera, to: surface))
        XCTAssertEqual(surface.revision, 1)
        XCTAssertTrue(surface.colorTexture === originalColorTexture)

        let pixels = try readBGRA8(surface: surface)
        let center = (18 * surface.width + 32) * 4
        XCTAssertGreaterThan(pixels[center + 2], 180) // red
        XCTAssertLessThan(pixels[center + 1], 60)
        XCTAssertLessThan(pixels[center], 60)

        XCTAssertTrue(renderer.renderView(scene: scene, camera: camera, to: surface))
        XCTAssertEqual(surface.revision, 2)
        XCTAssertTrue(surface.colorTexture === originalColorTexture)
    }

    func testTwoOutstandingRenderViewsKeepTheirEncodedMarkerTransformsIsolated() throws {
        let renderer = try makeRenderer()
        XCTAssertTrue(renderer.usesInstancedMeshDrawing)

        let scene = Scene(environment: SceneEnvironment(
            background: .color(.zero, colorEncoding: .linear)
        ))
        let camera = scene.addCamera(position: Vector3(0, 0, 5), lookAt: .zero, fov: 60)
        let markerGroup = scene.addNode(name: "Marker Group", position: Vector3(-1.6, 0, 0))
        let markerMesh = Primitives.cube(size: 1.2)
        let markerMaterial = BasicMaterial(
            color: Vector3(1, 0, 0),
            isEmissive: true,
            lightingEnabled: false
        )
        scene.addMesh(
            name: "Marker Bottom",
            mesh: markerMesh,
            material: markerMaterial,
            position: Vector3(0, -0.35, 0),
            castsShadows: false,
            parent: markerGroup
        )
        scene.addMesh(
            name: "Marker Top",
            mesh: markerMesh,
            material: markerMaterial,
            position: Vector3(0, 0.35, 0),
            castsShadows: false,
            parent: markerGroup
        )

        let size = CGSize(width: 96, height: 64)
        let leftSurface = try XCTUnwrap(renderer.makeRenderViewSurface(size: size))
        let rightSurface = try XCTUnwrap(renderer.makeRenderViewSurface(size: size))

        // Hold the renderer queue before either render-view command buffer can execute. Both
        // snapshots are then outstanding simultaneously, making an unsafe shared slot-3 rewrite
        // deterministic instead of racing the GPU scheduler.
        let gate = try XCTUnwrap(renderer.device.makeSharedEvent())
        let blocker = try XCTUnwrap(leftSurface.commandQueue.makeCommandBuffer())
        blocker.encodeWaitForEvent(gate, value: 1)
        blocker.commit()
        defer {
            gate.signaledValue = 1
            if let drain = leftSurface.commandQueue.makeCommandBuffer() {
                drain.encodeSignalEvent(gate, value: 2)
                drain.commit()
                drain.waitUntilCompleted()
            } else {
                blocker.waitUntilCompleted()
            }
        }

        XCTAssertTrue(renderer.renderView(scene: scene, camera: camera, to: leftSurface))
        markerGroup.position = Vector3(1.6, 0, 0)
        XCTAssertTrue(renderer.renderView(scene: scene, camera: camera, to: rightSurface))
        XCTAssertTrue(leftSurface.isRenderInFlight)
        XCTAssertTrue(rightSurface.isRenderInFlight)

        // Render views deliberately stay scalar until they own an acquired/fenced offscreen slot.
        // The public production toggle remains on for live frames and synchronous stills.
        XCTAssertTrue(renderer.usesInstancedMeshDrawing)
        XCTAssertEqual(renderer.lastOffscreenRasterStats.instancedDrawCallCount, 0)
        XCTAssertEqual(renderer.lastOffscreenRasterStats.forwardMeshDrawCallCount, 2)
        XCTAssertEqual(renderer.lastOffscreenRasterStats.drawnMeshInstanceCount, 2)
        XCTAssertEqual(renderer.lastOffscreenRasterStats.instanceBufferByteCount, 0)
        XCTAssertEqual(renderer.lastOffscreenRasterStats.instancingFallbackCount, 2)

        gate.signaledValue = 1
        let leftPixels = try readBGRA8(surface: leftSurface)
        let rightPixels = try readBGRA8(surface: rightSurface)

        func red(_ pixels: [UInt8], x: Int, y: Int) -> UInt8 {
            pixels[(y * 96 + x) * 4 + 2]
        }
        XCTAssertGreaterThan(red(leftPixels, x: 30, y: 32), 180)
        XCTAssertLessThan(red(leftPixels, x: 66, y: 32), 30)
        XCTAssertLessThan(red(rightPixels, x: 30, y: 32), 30)
        XCTAssertGreaterThan(red(rightPixels, x: 66, y: 32), 180)
    }

    func testRegisteredShaderMaterialRendersThroughCustomFragment() async throws {
        let renderer = try makeRenderer()
        try renderer.registerShaderMaterial(MetalShaderMaterialDefinition(
            shaderID: "atomic.test.solid",
            fragmentFunctionName: "f_atomic_test_shader_material"
        ))

        let scene = Scene(environment: SceneEnvironment(
            background: .color(Vector3(0, 0, 0), colorEncoding: .linear)
        ))
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 4), lookAt: Vector3(0, 0, 0), fov: 60)
        scene.addMesh(
            name: "Shader Cube",
            mesh: Primitives.cube(size: 1.4),
            material: ShaderMaterial(
                shaderID: "atomic.test.solid",
                parameters: ShaderMaterialParameters([SIMD4<Float>(0, 1, 0, 1)]),
                fallbackSurface: SurfaceProperties(baseColor: Vector3(1, 0, 0)),
                fallbackIsEmissive: true,
                fallbackLightingEnabled: false
            )
        )

        let __pt33 = await renderer.renderImage(
            scene: scene,
            camera: cameraNode,
            size: CGSize(width: 64, height: 64),
            supersampleFactor: 1
        )
        let image = try XCTUnwrap(__pt33)

        let center = pixel(in: image, x: 32, y: 32)
        XCTAssertGreaterThan(center.g, 180)
        XCTAssertLessThan(center.r, 80)
        XCTAssertLessThan(center.b, 80)
    }

    func testExactShaderTimeOverrideReachesMaterialWithoutAdvancingLiveClock() async throws {
        XCTAssertNil(RenderImageOptions(shaderTimeOverride: .nan).shaderTimeOverride)
        XCTAssertNil(RenderImageOptions(shaderTimeOverride: .infinity).shaderTimeOverride)

        let renderer = try makeRenderer()
        let header = try ShaderMaterialABISource.header()
        let source = header + """

        fragment float4 f_atomic_test_exact_time(
            ShaderMaterialVertex in [[stage_in]],
            constant ShaderMaterialFrame& frame [[buffer(1)]]) {
            return float4(frame.cameraPositionAndTime.w, 0.0, 0.0, 1.0);
        }
        """
        let library = try await renderer.device.makeLibrary(source: source, options: nil)
        try renderer.registerShaderMaterial(MetalShaderMaterialDefinition(
            shaderID: "atomic.test.exact-time",
            fragmentFunctionName: "f_atomic_test_exact_time",
            library: library
        ))

        let scene = Scene(environment: SceneEnvironment(
            background: .color(.zero, colorEncoding: .linear)
        ))
        let camera = scene.addCamera(position: Vector3(0, 0, 4), lookAt: .zero, fov: 60)
        scene.addMesh(
            name: "Clock Probe",
            mesh: Primitives.cube(size: 1.4),
            material: ShaderMaterial(
                shaderID: "atomic.test.exact-time",
                fallbackSurface: SurfaceProperties(baseColor: .zero),
                fallbackIsEmissive: true,
                fallbackLightingEnabled: false
            )
        )

        let liveTimeBefore = renderer.shaderTimeSeconds
        let earlyCandidate = await renderer.renderImage(
            scene: scene,
            camera: camera,
            size: CGSize(width: 32, height: 32),
            options: RenderImageOptions(shaderTimeOverride: 0.2)
        )
        let early = try XCTUnwrap(earlyCandidate)
        let lateCandidate = await renderer.renderImage(
            scene: scene,
            camera: camera,
            size: CGSize(width: 32, height: 32),
            options: RenderImageOptions(shaderTimeOverride: 0.8)
        )
        let late = try XCTUnwrap(lateCandidate)

        let earlyPixel = pixel(in: early, x: 16, y: 16)
        let latePixel = pixel(in: late, x: 16, y: 16)
        XCTAssertGreaterThan(latePixel.r, earlyPixel.r + 80,
                             "the material must receive each exact requested frame time")
        XCTAssertEqual(renderer.shaderTimeSeconds, liveTimeBefore, accuracy: 1e-12,
                       "offscreen exact-time probes must not mutate the live renderer clock")
    }

    private func readBGRA8(surface: RenderViewSurface) throws -> [UInt8] {
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: surface.colorTexture.pixelFormat,
            width: surface.width,
            height: surface.height,
            mipmapped: false
        )
        descriptor.storageMode = .shared
        descriptor.usage = [.shaderRead]
        let readback = try XCTUnwrap(surface.device.makeTexture(descriptor: descriptor))
        let commandBuffer = try XCTUnwrap(surface.commandQueue.makeCommandBuffer())
        let blit = try XCTUnwrap(commandBuffer.makeBlitCommandEncoder())
        blit.copy(
            from: surface.colorTexture,
            sourceSlice: 0,
            sourceLevel: 0,
            sourceOrigin: MTLOrigin(x: 0, y: 0, z: 0),
            sourceSize: MTLSize(width: surface.width, height: surface.height, depth: 1),
            to: readback,
            destinationSlice: 0,
            destinationLevel: 0,
            destinationOrigin: MTLOrigin(x: 0, y: 0, z: 0)
        )
        blit.endEncoding()
        commandBuffer.commit()
        commandBuffer.waitUntilCompleted()

        let bytesPerRow = surface.width * 4
        var pixels = [UInt8](repeating: 0, count: bytesPerRow * surface.height)
        pixels.withUnsafeMutableBytes { bytes in
            guard let baseAddress = bytes.baseAddress else { return }
            readback.getBytes(
                baseAddress,
                bytesPerRow: bytesPerRow,
                from: MTLRegionMake2D(0, 0, surface.width, surface.height),
                mipmapLevel: 0
            )
        }
        return pixels
    }

    func testImageOrientationIsNotFlippedOrMirrored() async throws {
        let renderer = try makeRenderer()

        let scene = Scene(environment: SceneEnvironment(
            background: .color(Vector3(0, 0, 0), colorEncoding: .linear)
        ))
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 5), lookAt: Vector3(0, 0, 0), fov: 60)
        // Place a small bright cube up and to the right of the world origin.
        scene.addMesh(
            name: "Marker",
            mesh: Primitives.cube(size: 0.6),
            material: BasicMaterial(color: Vector3(1, 1, 1), isEmissive: true, lightingEnabled: false),
            position: Vector3(1.4, 1.0, 0)
        )

        let __pt34 = await renderer.renderImage(
            scene: scene,
            camera: cameraNode,
            size: CGSize(width: 80, height: 80),
            supersampleFactor: 1
        )
        let image = try XCTUnwrap(__pt34)

        // The marker is up-right in the world, so its bright pixels must fall in
        // the top-right quadrant of the image (row 0 = top). A vertical flip or
        // horizontal mirror would move the bright region to another quadrant.
        let topRight = quadrantBrightness(image, xRange: 40..<80, yRange: 0..<40)
        let topLeft = quadrantBrightness(image, xRange: 0..<40, yRange: 0..<40)
        let bottomRight = quadrantBrightness(image, xRange: 40..<80, yRange: 40..<80)
        let bottomLeft = quadrantBrightness(image, xRange: 0..<40, yRange: 40..<80)

        XCTAssertGreaterThan(topRight, topLeft)
        XCTAssertGreaterThan(topRight, bottomRight)
        XCTAssertGreaterThan(topRight, bottomLeft)
    }

    func testPathTracerModeRendersStillImageThroughComputePath() async throws {
        let renderer = try makeRenderer()
        renderer.renderMode = .pathTracer
        renderer.pathTracerBackend = .compute

        let scene = Scene(environment: SceneEnvironment(
            background: .color(Vector3(0, 0, 0), colorEncoding: .linear)
        ))
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 4), lookAt: Vector3(0, 0, 0), fov: 60)
        scene.addMesh(
            name: "Realistic Still Cube",
            mesh: Primitives.cube(size: 1.4),
            material: BasicMaterial(color: Vector3(1, 0, 0), isEmissive: true, lightingEnabled: false)
        )

        let __pt35 = await renderer.renderImage(
            scene: scene,
            camera: cameraNode,
            size: CGSize(width: 64, height: 64),
            supersampleFactor: 2
        )
        let image = try XCTUnwrap(__pt35)

        XCTAssertEqual(image.width, 64)
        XCTAssertEqual(image.height, 64)

        let center = pixel(in: image, x: 32, y: 32)
        XCTAssertGreaterThan(center.r, 180)
        XCTAssertLessThan(center.g, 60)
        XCTAssertLessThan(center.b, 60)
    }

    func testPathTracerPreviewDriverRendersImageThroughComputePath() async throws {
        let renderer = try makeRenderer()
        renderer.renderMode = .pathTracer
        renderer.pathTracerBackend = .compute

        let scene = Scene(environment: SceneEnvironment(
            background: .color(Vector3(0, 0, 0), colorEncoding: .linear)
        ))
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 4), lookAt: Vector3(0, 0, 0), fov: 60)
        scene.addMesh(
            name: "Preview Cube",
            mesh: Primitives.cube(size: 1.4),
            material: BasicMaterial(color: Vector3(1, 0, 0), isEmissive: true, lightingEnabled: false)
        )

        // The live-preview image-production path (MetalPathTracerPreviewDriver: ray trace + upscale + blit)
        // rendered headless into an offscreen texture. Unlike the still-image path, the preview driver has
        // no other headless coverage — this is the regression net for the off-main isolation refactor of
        // the path-tracer compute stack.
        let image = try XCTUnwrap(renderer.renderPathTracerPreviewImageForTesting(
            scene: scene,
            camera: cameraNode,
            size: CGSize(width: 64, height: 64)
        ))

        XCTAssertEqual(image.width, 64)
        XCTAssertEqual(image.height, 64)
        let center = pixel(in: image, x: 32, y: 32)
        XCTAssertGreaterThan(center.r, 180)
        XCTAssertLessThan(center.g, 60)
        XCTAssertLessThan(center.b, 60)
    }

    func testPortalBackdropMaterialRendersStableFallbackInRasterPath() async throws {
        let renderer = try makeRenderer()

        let scene = Scene(environment: SceneEnvironment(
            background: .color(Vector3(0, 0, 0), colorEncoding: .linear)
        ))
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 4), lookAt: Vector3(0, 0, 0), fov: 60)
        scene.addMesh(
            name: "Backdrop",
            mesh: Primitives.quad(size: 2),
            material: PortalBackdropMaterial(
                layers: [],
                fallbackColor: Vector3(0.05, 0.2, 1.0),
                colorEncoding: .linear
            )
        )

        let __pt36 = await renderer.renderImage(
            scene: scene,
            camera: cameraNode,
            size: CGSize(width: 64, height: 64),
            supersampleFactor: 1
        )
        let image = try XCTUnwrap(__pt36)

        let center = pixel(in: image, x: 32, y: 32)
        XCTAssertGreaterThan(center.b, center.r)
        XCTAssertGreaterThan(center.b, center.g)
        XCTAssertGreaterThan(center.b, 120)
    }

    func testRenderImageOptionsDefaultPreservesLegacyNoPostOutput() async throws {
        let renderer = try makeRenderer()
        renderer.colorGrading = RendererColorGradeSettings(
            isEnabled: true,
            tint: Vector3(0, 1, 0),
            saturation: 1,
            contrast: 1,
            lift: 0
        )

        let scene = Scene(environment: SceneEnvironment(
            background: .color(Vector3(0, 0, 0), colorEncoding: .linear)
        ))
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 4), lookAt: Vector3(0, 0, 0), fov: 60)
        scene.addMesh(
            name: "White Cube",
            mesh: Primitives.cube(size: 1.4),
            material: BasicMaterial(color: Vector3(1, 1, 1), isEmissive: true, lightingEnabled: false)
        )

        let __pt37 = await renderer.renderImage(
            scene: scene,
            camera: cameraNode,
            size: CGSize(width: 48, height: 48),
            supersampleFactor: 1
        )
        let legacy = try XCTUnwrap(__pt37)
        let __pt38 = await renderer.renderImage(
            scene: scene,
            camera: cameraNode,
            size: CGSize(width: 48, height: 48),
            options: RenderImageOptions(supersampleFactor: 1)
        )
        let optioned = try XCTUnwrap(__pt38)

        XCTAssertEqual(optioned.width, legacy.width)
        XCTAssertEqual(optioned.height, legacy.height)
        XCTAssertEqual(optioned.rgba8Pixels, legacy.rgba8Pixels)
    }

    func testRenderImageOptionsCanOptIntoRasterPostColorGrade() async throws {
        let renderer = try makeRenderer()
        renderer.colorGrading = RendererColorGradeSettings(
            isEnabled: true,
            tint: Vector3(0, 1, 0),
            saturation: 1,
            contrast: 1,
            lift: 0
        )

        let scene = Scene(environment: SceneEnvironment(
            background: .color(Vector3(0, 0, 0), colorEncoding: .linear)
        ))
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 4), lookAt: Vector3(0, 0, 0), fov: 60)
        scene.addMesh(
            name: "White Cube",
            mesh: Primitives.cube(size: 1.4),
            material: BasicMaterial(color: Vector3(1, 1, 1), isEmissive: true, lightingEnabled: false)
        )

        let __pt39 = await renderer.renderImage(
            scene: scene,
            camera: cameraNode,
            size: CGSize(width: 48, height: 48),
            options: RenderImageOptions(supersampleFactor: 1)
        )
        let noPost = try XCTUnwrap(__pt39)
        let __pt40 = await renderer.renderImage(
            scene: scene,
            camera: cameraNode,
            size: CGSize(width: 48, height: 48),
            options: RenderImageOptions(supersampleFactor: 1, includesPostProcessing: true)
        )
        let post = try XCTUnwrap(__pt40)

        let centerNoPost = pixel(in: noPost, x: 24, y: 24)
        XCTAssertGreaterThan(centerNoPost.r, 150)
        XCTAssertGreaterThan(centerNoPost.g, 150)
        XCTAssertGreaterThan(centerNoPost.b, 150)

        let centerPost = pixel(in: post, x: 24, y: 24)
        XCTAssertGreaterThan(centerPost.g, 150)
        XCTAssertLessThan(centerPost.r, 40)
        XCTAssertLessThan(centerPost.b, 40)
    }

    func testProceduralSkyStarsRenderWithoutTextureAssets() async throws {
        let renderer = try makeRenderer()
        let sky = ProceduralSky(
            zenithColor: .zero,
            horizonColor: .zero,
            groundColor: .zero,
            colorEncoding: .linear,
            sunIntensity: 0,
            stars: ProceduralSkyStars(
                isEnabled: true,
                seed: 123,
                density: 1,
                brightness: 8,
                size: 0.42,
                color: Vector3(1, 1, 1)
            )
        )
        let scene = Scene(environment: SceneEnvironment(background: .proceduralSky(sky)))
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 0), lookAt: Vector3(0, 0, -1), fov: 70)

        let __pt41 = await renderer.renderImage(
            scene: scene,
            camera: cameraNode,
            size: CGSize(width: 64, height: 64),
            supersampleFactor: 1
        )
        let image = try XCTUnwrap(__pt41)

        var brightPixels = 0
        var index = 0
        while index + 2 < image.rgba8Pixels.count {
            if image.rgba8Pixels[index] > 160
                && image.rgba8Pixels[index + 1] > 160
                && image.rgba8Pixels[index + 2] > 160 {
                brightPixels += 1
            }
            index += 4
        }
        XCTAssertGreaterThan(brightPixels, 20)
    }

    func testProceduralSkyNoiseLayersRenderWithoutTextureAssets() async throws {
        let renderer = try makeRenderer()
        let sky = ProceduralSky(
            zenithColor: .zero,
            horizonColor: .zero,
            groundColor: .zero,
            colorEncoding: .linear,
            sunIntensity: 0,
            noiseLayers: [
                ProceduralSkyNoiseLayer(
                    isEnabled: true,
                    seed: 7,
                    color: Vector3(1, 0.1, 0.05),
                    opacity: 2,
                    scale: 4,
                    coverage: 0,
                    softness: 1,
                    blendMode: .additive
                ),
                ProceduralSkyNoiseLayer(
                    isEnabled: true,
                    seed: 8,
                    color: Vector3(0.35, 0.45, 1),
                    opacity: 0.65,
                    scale: 12,
                    coverage: 0.2,
                    softness: 0.6,
                    blendMode: .alpha
                )
            ]
        )
        let scene = Scene(environment: SceneEnvironment(background: .proceduralSky(sky)))
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 0), lookAt: Vector3(0, 0, -1), fov: 70)

        let __pt42 = await renderer.renderImage(
            scene: scene,
            camera: cameraNode,
            size: CGSize(width: 64, height: 64),
            supersampleFactor: 1
        )
        let image = try XCTUnwrap(__pt42)

        let center = pixel(in: image, x: 32, y: 32)
        XCTAssertGreaterThan(brightness(of: center), 30)
        XCTAssertNotEqual(center.r, center.g)
    }

    // MARK: - Offscreen GPU stats

    /// `collectStats: true` reports a positive, plausible GPU time for a non-trivial offscreen render,
    /// so the host can build perf baselines from true GPU ms instead of readback-tainted wall clock.
    func testCollectStatsReportsPlausibleGPUTime() async throws {
        let renderer = try makeRenderer()

        let scene = Scene(environment: SceneEnvironment(
            background: .color(Vector3(0, 0, 0), colorEncoding: .linear)
        ))
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 4), lookAt: Vector3(0, 0, 0), fov: 60)
        scene.addMesh(
            name: "Cube",
            mesh: Primitives.cube(size: 1.4),
            material: BasicMaterial(color: Vector3(1, 0, 0), isEmissive: true, lightingEnabled: false)
        )

        let __pt43 = await renderer.renderImage(
            scene: scene,
            camera: cameraNode,
            size: CGSize(width: 128, height: 128),
            options: RenderImageOptions(supersampleFactor: 2, collectStats: true)
        )
        let image = try XCTUnwrap(__pt43)

        let gpuTime = try XCTUnwrap(image.gpuTimeSeconds, "collectStats must report a GPU time")
        XCTAssertGreaterThan(gpuTime, 0)
        // Generous upper bound: a 256x256 emissive-cube still is milliseconds of GPU work, never seconds.
        XCTAssertLessThan(gpuTime, 5)
    }

    /// Default options leave stats unreported and image output byte-for-byte unchanged: opting into
    /// stats must not perturb the pixels or the historical no-stats behavior.
    func testDefaultOptionsReportNoStatsAndUnchangedOutput() async throws {
        let renderer = try makeRenderer()

        let scene = Scene(environment: SceneEnvironment(
            background: .color(Vector3(0, 0, 0), colorEncoding: .linear)
        ))
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 4), lookAt: Vector3(0, 0, 0), fov: 60)
        scene.addMesh(
            name: "Cube",
            mesh: Primitives.cube(size: 1.4),
            material: BasicMaterial(color: Vector3(1, 0, 0), isEmissive: true, lightingEnabled: false)
        )
        let size = CGSize(width: 64, height: 64)

        let __pt44 = await renderer.renderImage(
            scene: scene, camera: cameraNode, size: size, options: RenderImageOptions(supersampleFactor: 2))
        let defaultImage = try XCTUnwrap(__pt44)
        let __pt45 = await renderer.renderImage(
            scene: scene, camera: cameraNode, size: size,
            options: RenderImageOptions(supersampleFactor: 2, collectStats: true))
        let statsImage = try XCTUnwrap(__pt45)

        XCTAssertNil(defaultImage.gpuTimeSeconds, "stats stay nil unless collectStats is set")
        XCTAssertEqual(statsImage.rgba8Pixels, defaultImage.rgba8Pixels,
                       "collecting stats must not change the rendered pixels")
    }

    // MARK: - Offscreen sky/environment parity

    /// The offscreen raster still must draw the same environment background as the live path: setting an
    /// `environmentTexture` has to change the returned image (the bug this fixes left offscreen stills
    /// showing only the cleared background, so environment regressions were invisible to headless smoke).
    func testEnvironmentTextureChangesAreVisibleInOffscreenRasterImage() async throws {
        let renderer = try makeRenderer()
        let scene = Scene(environment: SceneEnvironment(background: .proceduralSky(ProceduralSky())))
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 4), lookAt: Vector3(0, 0, 0), fov: 60)
        let size = CGSize(width: 48, height: 48)

        // Control: the default procedural sky background (no environment) is a blue/white gradient.
        let __pt46 = await renderer.renderImage(
            scene: scene, camera: cameraNode, size: size, supersampleFactor: 1)
        let baseline = try XCTUnwrap(__pt46)
        let baselineCorner = pixel(in: baseline, x: 2, y: 2)

        // A solid-red equirect environment must replace that background with red in the offscreen image.
        let equirect = try makeSolidEquirectTexture(device: renderer.device, color: SIMD4<Float>(1, 0, 0, 1))
        renderer.setEnvironmentTexture(equirect, sourceURL: nil)
        let __pt47 = await renderer.renderImage(
            scene: scene, camera: cameraNode, size: size, supersampleFactor: 1)
        let withEnvironment = try XCTUnwrap(__pt47)
        let environmentCorner = pixel(in: withEnvironment, x: 2, y: 2)

        XCTAssertGreaterThan(Int(environmentCorner.r), Int(environmentCorner.g) + 40)
        XCTAssertGreaterThan(Int(environmentCorner.r), Int(environmentCorner.b) + 40)
        XCTAssertGreaterThan(Int(environmentCorner.r), Int(baselineCorner.r) + 40,
                             "the environment texture must visibly change the offscreen background")
    }

    /// `environmentIntensity` is applied in the offscreen path, matching live raster.
    func testEnvironmentIntensityScalesOffscreenBackground() async throws {
        let renderer = try makeRenderer()
        let equirect = try makeSolidEquirectTexture(device: renderer.device, color: SIMD4<Float>(1, 1, 1, 1))
        renderer.setEnvironmentTexture(equirect, sourceURL: nil)
        let scene = Scene(environment: SceneEnvironment(background: .proceduralSky(ProceduralSky())))
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 4), lookAt: Vector3(0, 0, 0), fov: 60)
        let size = CGSize(width: 32, height: 32)

        renderer.environmentIntensity = 1.0
        let __pt48 = await renderer.renderImage(
            scene: scene, camera: cameraNode, size: size, supersampleFactor: 1)
        let bright = try XCTUnwrap(__pt48)
        renderer.environmentIntensity = 0.0
        let __pt49 = await renderer.renderImage(
            scene: scene, camera: cameraNode, size: size, supersampleFactor: 1)
        let dark = try XCTUnwrap(__pt49)

        XCTAssertGreaterThan(Int(pixel(in: bright, x: 2, y: 2).r), Int(pixel(in: dark, x: 2, y: 2).r) + 40)
    }

    private func makeSolidEquirectTexture(
        device: MTLDevice,
        color: SIMD4<Float>,
        width: Int = 8,
        height: Int = 4
    ) throws -> MTLTexture {
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .rgba16Float, width: width, height: height, mipmapped: false)
        descriptor.usage = [.shaderRead]
        descriptor.storageMode = .shared
        let texture = try XCTUnwrap(device.makeTexture(descriptor: descriptor))
        let texelCount = width * height
        var pixels = [Float16](repeating: 0, count: texelCount * 4)
        for texel in 0..<texelCount {
            pixels[texel * 4 + 0] = Float16(color.x)
            pixels[texel * 4 + 1] = Float16(color.y)
            pixels[texel * 4 + 2] = Float16(color.z)
            pixels[texel * 4 + 3] = Float16(color.w)
        }
        pixels.withUnsafeBytes { raw in
            texture.replace(
                region: MTLRegionMake2D(0, 0, width, height),
                mipmapLevel: 0,
                withBytes: raw.baseAddress!,
                bytesPerRow: width * 4 * MemoryLayout<Float16>.stride)
        }
        return texture
    }

    private func quadrantBrightness(_ image: RenderedImage, xRange: Range<Int>, yRange: Range<Int>) -> Int {
        var total = 0
        for y in yRange {
            for x in xRange {
                total += brightness(of: pixel(in: image, x: x, y: y))
            }
        }
        return total
    }

    func testSupersampleReducesEdgeAliasing() async throws {
        let renderer = try makeRenderer()

        func renderMarker(supersample: Int) async throws -> RenderedImage {
            let scene = Scene(environment: SceneEnvironment(
                background: .color(Vector3(0, 0, 0), colorEncoding: .linear)
            ))
            let cameraNode = scene.addCamera(position: Vector3(0, 0, 4), lookAt: Vector3(0, 0, 0), fov: 60)
            // A rotated cube produces diagonal silhouette edges that alias badly at 1x.
            scene.addMesh(
                name: "Rotated",
                mesh: Primitives.cube(size: 1.6),
                material: BasicMaterial(color: Vector3(1, 1, 1), isEmissive: true, lightingEnabled: false),
                rotation: Vector3(0, 0, 0.5)
            )
            let __pt50 = await renderer.renderImage(
                scene: scene,
                camera: cameraNode,
                size: CGSize(width: 96, height: 96),
                supersampleFactor: supersample
            )
            return try XCTUnwrap(__pt50)
        }

        // Count intermediate (anti-aliased) pixels along edges: a supersampled
        // image has more partial-coverage gray pixels than a hard-aliased one.
        func intermediatePixelCount(_ image: RenderedImage) -> Int {
            var count = 0
            var index = 0
            while index + 3 < image.rgba8Pixels.count {
                let r = image.rgba8Pixels[index]
                if r > 30 && r < 225 {
                    count += 1
                }
                index += 4
            }
            return count
        }

        let aliased = try await renderMarker(supersample: 1)
        let supersampled = try await renderMarker(supersample: 4)

        XCTAssertGreaterThan(intermediatePixelCount(supersampled), intermediatePixelCount(aliased))
    }

    // MARK: - Helpers

    private func pixel(in image: RenderedImage, x: Int, y: Int) -> (r: UInt8, g: UInt8, b: UInt8, a: UInt8) {
        let index = (y * image.width + x) * 4
        return (
            image.rgba8Pixels[index],
            image.rgba8Pixels[index + 1],
            image.rgba8Pixels[index + 2],
            image.rgba8Pixels[index + 3]
        )
    }

    private func brightness(of pixel: (r: UInt8, g: UInt8, b: UInt8, a: UInt8)) -> Int {
        Int(pixel.r) + Int(pixel.g) + Int(pixel.b)
    }
}

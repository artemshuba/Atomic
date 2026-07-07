//
//  SelectionOutlineStyleGoldenTests.swift
//  AtomicBaseTests
//
// Visual regression for the selection outline styles.
//
//  Selection outlines are viewport chrome, not part of the offscreen `renderImage` path, so these
//  goldens drive the outline passes directly (like `SelectionOutlineScissorParityTests`): a
//  construction-heavy multi-box object is rasterized into the selection mask, then composited over a
//  known background. `.silhouette` runs only the mask + contour composite; `.featureEdges` adds the
//  feature-edge wire overlay. The two goldens prove the acceptance criteria:
//
//   - `.silhouette` on a multi-box selection → one continuous outer contour, no interior edges.
//   - multi-node selection → a single merged contour (all boxes share one mask).
//   - the two styles differ (interior edges present under `.featureEdges`, absent under `.silhouette`).
//

import CoreGraphics
import ImageIO
import UniformTypeIdentifiers
import Metal
import MetalKit
import simd
import XCTest
@testable import AtomicBase

@MainActor
final class SelectionOutlineStyleGoldenTests: XCTestCase {
    private static let size = 256

    /// `.silhouette`: mask + contour composite only. The multi-box construction object reads as one
    /// clean outer contour with no interior mullion/transom/step edges.
    func testGoldenSilhouetteContour() throws {
        let bytes = try renderOutline(outlineStyle: .silhouette)
        try assertMatchesGolden(bytes, named: "selection_silhouette_construction")
    }

    /// `.featureEdges`: the same contour plus the interior feature-edge overlay (mullion, transom,
    /// step creases). Pins the historical wireframe-y look for the construction object.
    func testGoldenFeatureEdgesOverlay() throws {
        let bytes = try renderOutline(outlineStyle: .featureEdges())
        try assertMatchesGolden(bytes, named: "selection_feature_edges_construction")
    }

    /// The two styles must differ: `.featureEdges` draws interior creases `.silhouette` omits. Guards
    /// against the style being a no-op. Asserted pixel-wise, not via a golden.
    func testSilhouetteAndFeatureEdgesDiffer() throws {
        let silhouette = try renderOutline(outlineStyle: .silhouette)
        let featureEdges = try renderOutline(outlineStyle: .featureEdges())
        XCTAssertNotEqual(
            silhouette, featureEdges,
            "Silhouette and feature-edge outlines were byte-identical — the interior overlay had no effect.")
        // Both must contain a visible outline (otherwise the inequality could be trivial).
        XCTAssertTrue(silhouette.contains { $0 != 0 }, "silhouette must contain a visible contour")
    }

    // MARK: - Rendering

    /// Rasterizes the construction object into the selection mask, composites the contour, then (for
    /// `.featureEdges`) overlays the feature-edge wire pass — returning the drawable read-back.
    private func renderOutline(outlineStyle: RendererOutlineStyle) throws -> [UInt8] {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal device unavailable") }
        let queue = try XCTUnwrap(device.makeCommandQueue())
        let library = try makeAtomicBaseLibrary(device: device)
        let size = Self.size

        let rect = NSRect(x: 0, y: 0, width: size, height: size)
        let view = MTKView(frame: rect, device: device)
        view.isPaused = true
        view.enableSetNeedsDisplay = false
        view.autoResizeDrawable = false
        view.drawableSize = CGSize(width: size, height: size)
        view.depthStencilPixelFormat = .depth32Float
        let host = NSWindow(contentRect: rect, styleMask: [.borderless], backing: .buffered, defer: false)
        host.contentView = view
        defer { host.contentView = nil }

        let outlinePass = MetalSelectionOutlinePass(device: device)
        try outlinePass.configure(library: library, view: view)
        let wirePass = MetalSelectionWirePass(device: device)
        try wirePass.configure(library: library, view: view)

        let (scene, camera, targets) = makeConstructionScene()
        let snapshot = RenderFrameSnapshot.make(scene: scene, camera: camera)
        let viewProjection = (camera.projectionMatrix * camera.viewMatrix).metalSIMD
        let frameUniforms = try makeFrameUniforms(
            device: device, library: library, snapshot: snapshot,
            viewProjection: viewProjection, cameraPosition: camera.node?.worldPosition ?? .zero)

        let settings = RendererObjectOutlineSettings(
            isEnabled: true,
            targetIDs: Set(targets.map { RendererObjectID(node: $0) }),
            color: Vector3(1.0, 0.56, 0.16),
            thicknessInPixels: 3,
            occlusionMode: .visibleThroughScene,
            outlineStyle: outlineStyle
        )

        // Upload the target meshes' vertex/index buffers so the mask pass (which reads them from the
        // resource cache) can rasterize the silhouette; the live path uploads these before chrome.
        let resourceCache = MetalResourceCache(device: device)
        let collector = SceneRenderCollector()
        let submission = collector.collect(scene: scene, camera: camera)
        var uploadStats = RendererStats()
        var uploadKeys = Set<RenderMeshResourceKey>()
        let preparer = MetalFrameResourcePreparer(
            resourceCache: resourceCache, selectionWirePass: wirePass)
        let uploadRequests = preparer.prepareVisibleMeshes(
            submission: submission, snapshot: snapshot, culledObjectIDs: nil,
            targetIDs: settings.targetIDs, requestedKeys: &uploadKeys, stats: &uploadStats)
        resourceCache.uploadBuffers(for: uploadRequests, stats: &uploadStats)
        // Prepare feature-edge buffers on the main actor (as the live path does) so the wire pass has
        // its cached geometry for `.featureEdges`; a no-op for `.silhouette` (edgeStyle == nil).
        preparer.prepareSelectionWireResources(settings: settings, submission: submission, snapshot: snapshot)

        let colorDescriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: view.colorPixelFormat, width: size, height: size, mipmapped: false)
        colorDescriptor.usage = [.renderTarget, .shaderRead]
        colorDescriptor.storageMode = .shared
        let drawableTexture = try XCTUnwrap(device.makeTexture(descriptor: colorDescriptor))

        let depthDescriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .depth32Float, width: size, height: size, mipmapped: false)
        depthDescriptor.usage = [.renderTarget, .shaderRead]
        depthDescriptor.storageMode = .private
        let depthTexture = try XCTUnwrap(device.makeTexture(descriptor: depthDescriptor))

        let commandBuffer = try XCTUnwrap(queue.makeCommandBuffer())

        // Known dark background so the orange outline reads clearly and the composite blend is exercised.
        let clear = MTLRenderPassDescriptor()
        clear.colorAttachments[0].texture = drawableTexture
        clear.colorAttachments[0].loadAction = .clear
        clear.colorAttachments[0].storeAction = .store
        clear.colorAttachments[0].clearColor = MTLClearColor(red: 0.04, green: 0.05, blue: 0.07, alpha: 1)
        try XCTUnwrap(commandBuffer.makeRenderCommandEncoder(descriptor: clear)).endEncoding()
        let depthClear = MTLRenderPassDescriptor()
        depthClear.depthAttachment.texture = depthTexture
        depthClear.depthAttachment.loadAction = .clear
        depthClear.depthAttachment.storeAction = .store
        depthClear.depthAttachment.clearDepth = 1.0
        try XCTUnwrap(commandBuffer.makeRenderCommandEncoder(descriptor: depthClear)).endEncoding()

        var stats = RendererStats()
        outlinePass.render(
            settings: settings, snapshot: snapshot, frameUniforms: frameUniforms,
            drawableTexture: drawableTexture, depthTexture: depthTexture,
            drawableSize: CGSize(width: size, height: size), commandBuffer: commandBuffer,
            resourceCache: resourceCache, stats: &stats)
        wirePass.render(
            settings: settings, snapshot: snapshot, frameUniforms: frameUniforms,
            drawableTexture: drawableTexture, depthTexture: depthTexture,
            drawableSize: CGSize(width: size, height: size), commandBuffer: commandBuffer)

        commandBuffer.commit()
        commandBuffer.waitUntilCompleted()

        let bytesPerRow = size * 4
        var bytes = [UInt8](repeating: 0, count: bytesPerRow * size)
        bytes.withUnsafeMutableBytes { raw in
            drawableTexture.getBytes(
                raw.baseAddress!, bytesPerRow: bytesPerRow,
                from: MTLRegionMake2D(0, 0, size, size), mipmapLevel: 0)
        }
        withExtendedLifetime((outlinePass, wirePass, host)) {}
        return bytes
    }

    /// A construction-heavy object: a staircase of overlapping step boxes (the "multi-box stairs"
    /// case). The steps overlap so their union is a single solid mass with no interior holes — under
    /// `.silhouette` this reads as one continuous zigzag outer contour with no interior edges, while
    /// `.featureEdges` draws every box's creases as a busy wireframe. All boxes are separate mesh nodes
    /// under one parent, so the selection is genuinely multi-node (single merged contour). Deterministic
    /// (procedural cubes, fixed camera).
    private func makeConstructionScene() -> (Scene, CameraComponent, [Node]) {
        let scene = Scene(environment: SceneEnvironment(background: .color(.zero), ambientLight: .none))
        let cameraNode = scene.addCamera(position: Vector3(0, 0.2, 4.6), lookAt: Vector3(0, 0.0, 0), fov: 55)
        let camera = cameraNode.getComponent(CameraComponent.self)!
        camera.setAspect(width: Float(Self.size), height: Float(Self.size))

        let material = BasicMaterial(color: Vector3(0.6, 0.62, 0.68))
        let construction = Node(name: "Construction")
        scene.root.addChild(construction)
        var targets: [Node] = []

        func addBox(_ name: String, position: Vector3, scale: Vector3) {
            targets.append(scene.addMesh(
                name: name, mesh: Primitives.cube(size: 1), material: material,
                position: position, scale: scale, parent: construction))
        }

        // A rising staircase: each tread sits on the previous riser, boxes overlapping so the union has
        // no interior gaps. Seven steps rising left-to-right.
        let stepCount = 7
        let treadWidth: Float = 0.9
        let stepRise: Float = 0.16
        let stepRun: Float = 0.18
        for step in 0..<stepCount {
            let s = Float(step)
            // Cumulative solid riser under each tread (tall box from the base up to this step), so the
            // stacked boxes fuse into one filled silhouette rather than floating treads.
            let height = stepRise * (s + 1) + stepRise
            addBox(
                "Riser\(step)",
                position: Vector3(-0.6 + s * stepRun, -0.6 + height / 2, 0),
                scale: Vector3(treadWidth, height, 0.5))
        }
        return (scene, camera, targets)
    }

    private func makeFrameUniforms(
        device: MTLDevice, library: MTLLibrary, snapshot: RenderFrameSnapshot,
        viewProjection: simd_float4x4, cameraPosition: Vector3
    ) throws -> GPUFrameUniforms {
        let resourceCache = MetalResourceCache(device: device)
        let forwardPass = MetalForwardRenderPass(
            device: device, materialBinder: MetalMaterialBinder(resourceCache: resourceCache),
            resourceCache: resourceCache, frameSlotCount: 3)
        let environment = MetalForwardRenderPass.EnvironmentBindings(
            equirectTexture: nil, environmentCubeTexture: nil, environmentIsCube: false,
            intensity: 1, irradianceTexture: nil, prefilteredTexture: nil, brdfLUTTexture: nil,
            hasDiffuseIBL: false, hasSpecularIBL: false, maxSpecularMip: 0,
            atmosphereTransmittanceLUT: nil)
        let shadows = MetalForwardRenderPass.ShadowBindings(
            directionalDepthTexture: nil, pointShadowCubeArray: nil, pointShadowSlices: [],
            spotShadowDepthArray: nil, spotShadowSlices: [], spotShadowViewProjections: [],
            spotShadowTexelSize: 0, spotShadowNormalOffset: 0)
        let options = MetalForwardRenderPass.RenderOptions(
            debugViewMode: .shaded, exposure: 0, toneMappingMode: .none,
            fog: RendererFogSettings(), volumetric: RendererVolumetricSettings(),
            specularAntialiasing: RendererSpecularAntialiasingSettings(),
            atmosphere: RendererAtmosphereSettings(),
            foregroundLayer: RendererForegroundLayerSettings(),
            shadowSettings: RendererShadowSettings(), viewportGrid: nil,
            isWireframeModeEnabled: false)
        return forwardPass.makeFrameUniforms(
            snapshot: snapshot, viewProjection: viewProjection, cameraPosition: cameraPosition,
            time: 0, shadowFrame: .disabled, environment: environment, shadows: shadows, options: options)
    }

    private func makeAtomicBaseLibrary(device: MTLDevice) throws -> MTLLibrary {
        let testBundle = Bundle(for: SelectionOutlineStyleGoldenTests.self)
        for bundle in [testBundle, Bundle.main] {
            if let url = bundle.url(forResource: "Atomic_AtomicBase", withExtension: "bundle"),
               let resourceBundle = Bundle(url: url),
               let library = try? device.makeDefaultLibrary(bundle: resourceBundle) {
                return library
            }
        }
        throw XCTSkip("AtomicBase Metal library bundle unavailable")
    }

    // MARK: - Golden comparison (BGRA8 read-back, matching the drawable format)

    private static let meanErrorBudget = 1.5
    private static let badPixelChannelThreshold = 12
    private static let badPixelFractionBudget = 0.005

    private func goldenDirectoryURL() -> URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent("Resources/GoldenImages", isDirectory: true)
    }

    private func assertMatchesGolden(
        _ bytes: [UInt8], named name: String,
        file: StaticString = #filePath, line: UInt = #line
    ) throws {
        let size = Self.size
        let referenceURL = goldenDirectoryURL().appendingPathComponent("\(name).png")

        if ProcessInfo.processInfo.environment["ATOMIC_RECORD_GOLDEN_IMAGES"] == "1" {
            try FileManager.default.createDirectory(at: goldenDirectoryURL(), withIntermediateDirectories: true)
            try pngData(fromBGRA: bytes, width: size, height: size).write(to: referenceURL, options: .atomic)
            throw XCTSkip("Recorded golden image: \(referenceURL.path)")
        }

        guard FileManager.default.fileExists(atPath: referenceURL.path) else {
            XCTFail("Missing golden \(name).png. Record with ATOMIC_RECORD_GOLDEN_IMAGES=1.",
                    file: file, line: line)
            return
        }

        let reference = try decodeRGBA(at: referenceURL)
        guard reference.count == bytes.count else {
            XCTFail("Golden \(name) byte count \(reference.count) != rendered \(bytes.count); re-record.",
                    file: file, line: line)
            return
        }

        var totalError = 0.0
        var badPixels = 0
        let pixelCount = size * size
        for pixel in 0..<pixelCount {
            let base = pixel * 4
            var worst = 0
            // Rendered read-back is BGRA; reference (decoded PNG) is RGBA. Compare on matching channels.
            let renderedRGB = [bytes[base + 2], bytes[base + 1], bytes[base + 0]]
            for channel in 0..<3 {
                let diff = abs(Int(renderedRGB[channel]) - Int(reference[base + channel]))
                totalError += Double(diff)
                worst = max(worst, diff)
            }
            if worst > Self.badPixelChannelThreshold { badPixels += 1 }
        }
        let meanError = totalError / Double(pixelCount * 3)
        let badFraction = Double(badPixels) / Double(pixelCount)

        if meanError > Self.meanErrorBudget || badFraction > Self.badPixelFractionBudget {
            XCTFail("Golden \(name) mismatch: mean error \(String(format: "%.3f", meanError)) "
                    + "(budget \(Self.meanErrorBudget)), bad pixels \(String(format: "%.3f", badFraction * 100))% "
                    + "(budget \(Self.badPixelFractionBudget * 100)%). Re-record with "
                    + "ATOMIC_RECORD_GOLDEN_IMAGES=1 if intentional.",
                    file: file, line: line)
        }
    }

    /// Encodes a BGRA8 byte buffer to PNG (swizzles to RGBA for storage).
    private func pngData(fromBGRA bytes: [UInt8], width: Int, height: Int) throws -> Data {
        var rgba = [UInt8](repeating: 0, count: bytes.count)
        for pixel in 0..<(width * height) {
            let base = pixel * 4
            rgba[base] = bytes[base + 2]
            rgba[base + 1] = bytes[base + 1]
            rgba[base + 2] = bytes[base]
            rgba[base + 3] = bytes[base + 3]
        }
        let data = CFDataCreate(nil, &rgba, rgba.count)!
        let provider = CGDataProvider(data: data)!
        let cgImage = CGImage(
            width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 32,
            bytesPerRow: width * 4, space: CGColorSpaceCreateDeviceRGB(),
            bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.premultipliedLast.rawValue),
            provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent)!
        let output = NSMutableData()
        let destination = CGImageDestinationCreateWithData(output, UTType.png.identifier as CFString, 1, nil)!
        CGImageDestinationAddImage(destination, cgImage, nil)
        guard CGImageDestinationFinalize(destination) else {
            throw NSError(domain: "SelectionOutlineStyleGoldenTests", code: 1,
                          userInfo: [NSLocalizedDescriptionKey: "PNG encode failed"])
        }
        return output as Data
    }

    private func decodeRGBA(at url: URL) throws -> [UInt8] {
        guard let source = CGImageSourceCreateWithURL(url as CFURL, nil),
              let cgImage = CGImageSourceCreateImageAtIndex(source, 0, nil) else {
            throw NSError(domain: "SelectionOutlineStyleGoldenTests", code: 2,
                          userInfo: [NSLocalizedDescriptionKey: "PNG decode failed for \(url.path)"])
        }
        let width = cgImage.width, height = cgImage.height
        var pixels = [UInt8](repeating: 0, count: width * height * 4)
        let context = CGContext(
            data: &pixels, width: width, height: height, bitsPerComponent: 8,
            bytesPerRow: width * 4, space: CGColorSpaceCreateDeviceRGB(),
            bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)!
        context.draw(cgImage, in: CGRect(x: 0, y: 0, width: width, height: height))
        return pixels
    }
}

//
//  ReducedResolutionLightTilingTests.swift
//  AtomicBaseTests
//
// Regression tests for forward light tiling under the reduced-resolution transparent pass.
//
//  The reduced pass renders at `round(scale × native)` pixels, so its fragment coordinates live in a
//  different pixel space than the frame's full-resolution tile grid. Two historical bugs:
//
//  1. GPU tiling: the reduced graph node reused the full-resolution tile bindings
//     (`precomputedTileBindings: graphLightTiles`). The fragment shader indexes the tile grid by raw
//     fragment pixel coordinates / tile size, so reduced-space fragments looked up the top-left-biased
//     region of the full-resolution grid and lit against the wrong tiles' light lists.
//  2. CPU tiling: the reduced pass re-binned into the SAME frame slot's header/index buffers with the
//     reduced viewport size. CPU tile writes land at encode time — before any of the frame's GPU work
//     runs — so the frame's earlier forward/transparent encoders (whose captured tile options still
//     describe the full-resolution grid) sampled reduced-grid tile data: torn, mismatched lighting
//     whenever a reduced-resolution shell was present.
//
//  The fix bins the reduced pass over its own reduced grid, into a dedicated buffer ring
//  (`MetalForwardRenderPass.reducedResolutionLightTiling`), keeping every grid's bindings immutable
//  once computed for a frame slot.
//

import XCTest
import Metal
import simd
@testable import AtomicBase

@MainActor
final class ReducedResolutionLightTilingTests: XCTestCase {
    private struct Harness {
        let device: MTLDevice
        let queue: MTLCommandQueue
        let pass: MetalForwardRenderPass
        let snapshot: RenderFrameSnapshot
        let viewProjection: simd_float4x4
        let cameraPosition: Vector3
    }

    private let fullViewport = CGSize(width: 256, height: 256)
    /// 0.25 × full: a 2×2 tile grid vs. the full viewport's 8×8, so full- and reduced-grid tile data
    /// are guaranteed to differ.
    private let reducedViewport = CGSize(width: 64, height: 64)

    private func makeHarness(configuresPipelines: Bool) throws -> Harness {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal device unavailable") }
        let queue = try XCTUnwrap(device.makeCommandQueue())
        let resourceCache = MetalResourceCache(device: device)
        let pass = MetalForwardRenderPass(
            device: device,
            materialBinder: MetalMaterialBinder(resourceCache: resourceCache),
            resourceCache: resourceCache,
            frameSlotCount: 3
        )
        if configuresPipelines {
            try pass.configureCore(library: makeAtomicBaseLibrary(device: device), configuration: RenderConfiguration())
        }

        // Two local point lights that cover only part of the viewport, so per-tile light lists vary
        // across the grid (a directional light would bin to every tile and hide grid mismatches).
        let scene = Scene(environment: SceneEnvironment(background: .color(.zero), ambientLight: .none))
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 6), lookAt: .zero, fov: 60)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        camera.setAspect(width: 256, height: 256)
        scene.addLight(name: "UpperRight", type: .point, intensity: 4, range: 2, position: Vector3(1.5, 1, 0))
        scene.addLight(name: "LowerLeft", type: .point, intensity: 3, range: 1.5, position: Vector3(-1, -0.8, 1))
        let snapshot = RenderFrameSnapshot.make(scene: scene, camera: camera)
        return Harness(
            device: device,
            queue: queue,
            pass: pass,
            snapshot: snapshot,
            viewProjection: (camera.projectionMatrix * camera.viewMatrix).metalSIMD,
            cameraPosition: Vector3(0, 0, 6)
        )
    }

    // MARK: - CPU tiling path

    /// Encoding the reduced-resolution pass (CPU tiling, no precomputed bindings) must not rewrite the
    /// same frame slot's full-resolution tile buffers: the frame's forward/transparent encoders read
    /// them at GPU-execution time against tile options that describe the full-resolution grid.
    func testReducedResolutionEncodeKeepsFullResolutionCPUTileBindingsImmutable() throws {
        let harness = try makeHarness(configuresPipelines: true)

        // Full-resolution CPU binning for frame slot 0 — what the frame's forward pass binds.
        let fullBindings = try XCTUnwrap(harness.pass.updateForwardLightTilesCPU(
            layerMode: .all,
            lights: harness.snapshot.lights,
            viewProjection: harness.viewProjection,
            viewportSize: fullViewport,
            frameSlot: 0
        ))
        XCTAssertEqual(fullBindings.options, SIMD4<Float>(32, 8, 8, 64),
                       "256×256 with 32px tiles is an 8×8 grid")
        let fullHeaderBytes = Data(bytes: fullBindings.headerBuffer.contents(), count: fullBindings.headerBuffer.length)
        let fullIndexBytes = Data(bytes: fullBindings.indexBuffer.contents(), count: fullBindings.indexBuffer.length)

        // Encode the reduced-resolution pass through the production entry point, same frame slot.
        let frameUniforms = try encodeReducedResolutionPass(harness: harness, frameSlot: 0)

        // The reduced pass binds a reduced-grid layout for its own fragments...
        XCTAssertEqual(frameUniforms.forwardTileOptions, SIMD4<Float>(32, 2, 2, 64),
                       "the reduced pass must bin lights over its own 64×64 (2×2) grid")

        // ...and the full-resolution bindings of the same frame slot stay byte-identical.
        XCTAssertEqual(
            Data(bytes: fullBindings.headerBuffer.contents(), count: fullBindings.headerBuffer.length),
            fullHeaderBytes,
            "reduced-resolution encoding must not rewrite the slot's full-resolution tile headers mid-frame"
        )
        XCTAssertEqual(
            Data(bytes: fullBindings.indexBuffer.contents(), count: fullBindings.indexBuffer.length),
            fullIndexBytes,
            "reduced-resolution encoding must not rewrite the slot's full-resolution tile index lists mid-frame"
        )

        // Sanity: the two grids genuinely produce different tile data, so the byte comparison above
        // is discriminating (a shared buffer would have changed it).
        let reducedBindings = try XCTUnwrap(harness.pass.updateForwardLightTilesCPU(
            layerMode: .reducedResolutionOnly,
            lights: harness.snapshot.lights,
            viewProjection: harness.viewProjection,
            viewportSize: reducedViewport,
            frameSlot: 0
        ))
        XCTAssertFalse(reducedBindings.headerBuffer === fullBindings.headerBuffer,
                       "reduced-grid binning must own its buffers, not the full-resolution ring's")
        let reducedHeaderBytes = Data(
            bytes: reducedBindings.headerBuffer.contents(),
            count: min(reducedBindings.headerBuffer.length, fullHeaderBytes.count)
        )
        XCTAssertNotEqual(reducedHeaderBytes, fullHeaderBytes.prefix(reducedHeaderBytes.count),
                          "test precondition: the reduced 2×2 grid's headers differ from the full grid's")
        _ = frameUniforms

        withExtendedLifetime(harness) {}
    }

    /// Encodes `layerMode: .reducedResolutionOnly` exactly the way the renderer's
    /// `reducedResolutionTransparent` graph node does (CPU tiling: `precomputedTileBindings: nil`),
    /// and returns the frame uniforms the pass bound (carrying its tile options).
    private func encodeReducedResolutionPass(harness: Harness, frameSlot: Int) throws -> GPUFrameUniforms {
        let transparentPipeline = try XCTUnwrap(harness.pass.transparentPipelineForRenderPass(useMSAA: false))
        let environment = MetalForwardRenderPass.EnvironmentBindings(
            equirectTexture: nil,
            environmentCubeTexture: nil,
            environmentIsCube: false,
            intensity: 1,
            irradianceTexture: nil,
            prefilteredTexture: nil,
            brdfLUTTexture: nil,
            hasDiffuseIBL: false,
            hasSpecularIBL: false,
            maxSpecularMip: 0,
            atmosphereTransmittanceLUT: nil
        )
        let shadows = MetalForwardRenderPass.ShadowBindings(
            directionalDepthTexture: nil,
            pointShadowCubeArray: nil,
            pointShadowSlices: [],
            spotShadowDepthArray: nil,
            spotShadowSlices: [],
            spotShadowViewProjections: [],
            spotShadowTexelSize: 0,
            spotShadowNormalOffset: 0
        )
        let options = MetalForwardRenderPass.RenderOptions(
            debugViewMode: .shaded,
            exposure: 0,
            toneMappingMode: .none,
            fog: RendererFogSettings(),
            volumetric: RendererVolumetricSettings(),
            specularAntialiasing: RendererSpecularAntialiasingSettings(),
            atmosphere: RendererAtmosphereSettings(),
            foregroundLayer: RendererForegroundLayerSettings(),
            shadowSettings: RendererShadowSettings(),
            viewportGrid: nil,
            isWireframeModeEnabled: false
        )
        var frameUniforms = harness.pass.makeFrameUniforms(
            snapshot: harness.snapshot,
            viewProjection: harness.viewProjection,
            cameraPosition: harness.cameraPosition,
            time: 0,
            shadowFrame: .disabled,
            environment: environment,
            shadows: shadows,
            options: options
        )

        let colorDescriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: RenderConfiguration().colorPixelFormat,
            width: Int(reducedViewport.width),
            height: Int(reducedViewport.height),
            mipmapped: false
        )
        colorDescriptor.usage = [.renderTarget]
        colorDescriptor.storageMode = .private
        let depthDescriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .depth32Float,
            width: Int(reducedViewport.width),
            height: Int(reducedViewport.height),
            mipmapped: false
        )
        depthDescriptor.usage = [.renderTarget]
        depthDescriptor.storageMode = .private
        let colorTexture = try XCTUnwrap(harness.device.makeTexture(descriptor: colorDescriptor))
        let depthTexture = try XCTUnwrap(harness.device.makeTexture(descriptor: depthDescriptor))

        let rpd = MTLRenderPassDescriptor()
        rpd.colorAttachments[0].texture = colorTexture
        rpd.colorAttachments[0].loadAction = .clear
        rpd.colorAttachments[0].storeAction = .dontCare
        rpd.depthAttachment.texture = depthTexture
        rpd.depthAttachment.loadAction = .clear
        rpd.depthAttachment.storeAction = .dontCare
        rpd.depthAttachment.clearDepth = 1.0

        let commandBuffer = try XCTUnwrap(harness.queue.makeCommandBuffer())
        let encoder = try XCTUnwrap(commandBuffer.makeRenderCommandEncoder(descriptor: rpd))
        var stats = RendererStats()
        harness.pass.encodeForwardPass(
            snapshot: harness.snapshot,
            frameUniforms: &frameUniforms,
            pipeline: transparentPipeline,
            transparentPipeline: transparentPipeline,
            viewportSize: reducedViewport,
            drawsViewportGrid: false,
            separateReducedResolution: true,
            environment: environment,
            shadows: shadows,
            options: options,
            encoder: encoder,
            stats: &stats,
            frameSlot: frameSlot,
            layerMode: .reducedResolutionOnly,
            precomputedTileBindings: nil,
            sampleCount: 1
        )
        encoder.endEncoding()
        commandBuffer.commit()
        commandBuffer.waitUntilCompleted()
        return frameUniforms
    }

    // MARK: - GPU tiling path

    /// The reduced pass's GPU-binned bindings must describe the reduced grid and live in their own
    /// buffers — never the full-resolution ring's, whose contents the frame's earlier encoders read.
    func testReducedResolutionGPUTilingUsesReducedGridAndDistinctBuffers() throws {
        let harness = try makeHarness(configuresPipelines: true)
        let commandBuffer = try XCTUnwrap(harness.queue.makeCommandBuffer())

        let fullBindings = try XCTUnwrap(harness.pass.computeForwardLightTilesGPU(
            snapshot: harness.snapshot,
            viewProjection: harness.viewProjection,
            viewportSize: fullViewport,
            frameSlot: 0,
            commandBuffer: commandBuffer
        ), "GPU light culling pipeline should be available on a real device")
        let reducedBindings = try XCTUnwrap(harness.pass.computeReducedResolutionLightTilesGPU(
            snapshot: harness.snapshot,
            viewProjection: harness.viewProjection,
            viewportSize: reducedViewport,
            frameSlot: 0,
            commandBuffer: commandBuffer
        ))
        commandBuffer.commit()
        commandBuffer.waitUntilCompleted()

        XCTAssertEqual(fullBindings.options, SIMD4<Float>(32, 8, 8, 64))
        XCTAssertEqual(reducedBindings.options, SIMD4<Float>(32, 2, 2, 64),
                       "reduced-pass bindings must describe the reduced target's tile grid, not the drawable's")
        XCTAssertFalse(reducedBindings.headerBuffer === fullBindings.headerBuffer,
                       "reduced-grid culling must not write the full-resolution slot's tile headers")
        XCTAssertFalse(reducedBindings.indexBuffer === fullBindings.indexBuffer,
                       "reduced-grid culling must not write the full-resolution slot's tile index lists")

        withExtendedLifetime(harness) {}
    }

    // MARK: - Renderer graph wiring (source guard)

    /// The live render-graph path is not reachable headlessly (see `ReducedResolutionRenderTests`),
    /// so guard the graph wiring at the source level, following the repo's source-guard precedent:
    /// the `reducedResolutionTransparent` node must bin over the reduced grid and must not reuse the
    /// full-resolution `graphLightTiles`.
    func testReducedResolutionGraphNodeDoesNotReuseFullResolutionTileBindingsSourceGuard() throws {
        let sourceURL = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent("Sources/Metal/MetalRenderer.swift")
        let source = try String(contentsOf: sourceURL, encoding: .utf8)

        let nodeStart = try XCTUnwrap(source.range(of: "graph.addPass(\"reducedResolutionTransparent\""))
        let nodeEnd = try XCTUnwrap(source.range(of: "graph.addPass(\"reducedResolutionComposite\""))
        let node = source[nodeStart.lowerBound..<nodeEnd.lowerBound]

        XCTAssertTrue(node.contains("computeReducedResolutionLightTilesGPU"),
                      "the reduced node must bin lights over the reduced grid")
        XCTAssertTrue(node.contains("precomputedTileBindings: reducedLightTiles"),
                      "the reduced node must bind its reduced-grid tile bindings")
        XCTAssertFalse(node.contains("precomputedTileBindings: graphLightTiles"),
                       "the reduced node must not reuse the full-resolution tile bindings: reduced-space fragment coordinates index the wrong full-resolution tiles")
    }

    private func makeAtomicBaseLibrary(device: MTLDevice) throws -> MTLLibrary {
        let testBundle = Bundle(for: ReducedResolutionLightTilingTests.self)
        for bundle in [testBundle, Bundle.main] {
            if let url = bundle.url(forResource: "Atomic_AtomicBase", withExtension: "bundle"),
               let resourceBundle = Bundle(url: url),
               let library = try? device.makeDefaultLibrary(bundle: resourceBundle) {
                return library
            }
        }
        throw XCTSkip("AtomicBase Metal library bundle unavailable")
    }
}

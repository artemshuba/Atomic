//
//  ForwardPassBindingHygieneTests.swift
//  AtomicBaseTests
//
//  Guards the "bind nothing a draw will not consume" rules the forward pass and the path-tracer
//  preview follow. The rules themselves are enforced by the Metal debug layer — `verify_atomic.sh`
//  runs the live-render smoke tests under `MTL_DEBUG_LAYER=1` and fails the gate on any unused
//  binding — but two of them are predicates the encoder consults *before* opening or binding, and a
//  predicate that drifts from the thing it predicts fails silently in the other direction: a grid
//  that stops drawing, or a depth prepass that stops writing depth. Those are what this file pins.
//

import XCTest
import Metal
import MetalKit
import simd
@testable import AtomicBase

@MainActor
final class ForwardPassBindingHygieneTests: XCTestCase {
    private var window: NSWindow?

    override func tearDown() async throws {
        window?.contentView = nil
        window = nil
        try await super.tearDown()
    }

    // MARK: - Viewport grid predicate

    /// `viewportGridOverlayWouldDraw` decides whether the path-tracer preview opens a render encoder
    /// at all, so it must agree with `drawViewportGridOverlayIfNeeded` on every input. Disagreement
    /// in one direction leaves an encoder with no GPU work (the validation warning this predicate was
    /// added to remove); in the other it drops the grid from the path-traced viewport entirely.
    func testViewportGridOverlayPredicateAgreesWithTheDrawItPredicts() throws {
        let view = try makeHostedView()
        let renderer = try MetalRenderer()
        try renderer.attachTo(view: view)
        let forwardPass = renderer.forwardPass

        // Camera at y = +5, so `topSideOnly` is satisfied at elevation 0 and violated at elevation 10.
        let frameUniforms = try makeFrameUniforms(forwardPass: forwardPass, cameraPosition: Vector3(0, 5, 0))

        let cases: [(name: String, settings: RendererViewportGridSettings?, expected: Bool)] = [
            ("no settings", nil, false),
            ("disabled", RendererViewportGridSettings(isEnabled: false), false),
            ("enabled, two-sided", RendererViewportGridSettings(isEnabled: true), true),
            ("top-side only, camera above",
             RendererViewportGridSettings(isEnabled: true, visibility: .topSideOnly, elevation: 0), true),
            ("top-side only, camera below",
             RendererViewportGridSettings(isEnabled: true, visibility: .topSideOnly, elevation: 10), false)
        ]

        for testCase in cases {
            let predicted = forwardPass.viewportGridOverlayWouldDraw(
                settings: testCase.settings,
                frameUniforms: frameUniforms
            )
            XCTAssertEqual(predicted, testCase.expected,
                           "predicate verdict for \(testCase.name)")

            let drew = try encodeGridOverlay(
                forwardPass: forwardPass,
                settings: testCase.settings,
                frameUniforms: frameUniforms,
                view: view
            )
            XCTAssertEqual(drew, predicted,
                           "draw and predicate must agree for \(testCase.name)")
        }
    }

    // MARK: - Depth-prepass residency predicate

    /// The chrome depth prepass binds its frame uniforms and per-item draw uniforms only when at
    /// least one item can actually rasterize. A path-tracer-only session deliberately leaves the
    /// raster mesh cache cold (`MetalRenderer` uploads it for the prelude only when particles or
    /// selection outlines need scene depth), so the predicate must report the cold cache honestly —
    /// reporting `true` there restores the dead bindings, reporting `false` for a warm cache would
    /// silently drop the depth the editor chrome tests against.
    func testDepthPrepassResidencyPredicateTracksTheMeshBufferCache() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal device unavailable") }
        let resourceCache = MetalResourceCache(device: device)
        let drawEncoder = MetalForwardDrawEncoder(
            device: device,
            materialBinder: MetalMaterialBinder(resourceCache: resourceCache),
            resourceCache: resourceCache,
            pipelines: MetalForwardPipelineStore(device: device),
            frameSlotCount: 3
        )

        let mesh = Primitives.cube(size: 1)
        let item = makeHot(mesh: mesh)
        XCTAssertGreaterThan(item.vertexCount, 0, "fixture must have drawable geometry")

        XCTAssertFalse(drawEncoder.hasDrawableMeshBuffers([item]),
                       "a cold mesh cache must report no drawable buffers")

        var stats = RendererStats()
        XCTAssertNotNil(resourceCache.buffers(for: mesh, stats: &stats), "mesh upload must succeed")

        XCTAssertTrue(drawEncoder.hasDrawableMeshBuffers([item]),
                      "an uploaded mesh must report drawable buffers")
        XCTAssertFalse(drawEncoder.hasDrawableMeshBuffers([RasterRenderItemHot]()),
                       "an empty item list has nothing to draw")
    }

    // MARK: - Helpers

    /// Encodes one grid-overlay pass into a throwaway colour+depth target and reports whether the
    /// grid drew. Mirrors the encoder shape `MetalPathTracerPreviewDriver` opens for the grid.
    private func encodeGridOverlay(
        forwardPass: MetalForwardRenderPass,
        settings: RendererViewportGridSettings?,
        frameUniforms: GPUFrameUniforms,
        view: MTKView
    ) throws -> Bool {
        let device = try XCTUnwrap(view.device)
        let queue = try XCTUnwrap(device.makeCommandQueue())
        let commandBuffer = try XCTUnwrap(queue.makeCommandBuffer())

        let colorDescriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: view.colorPixelFormat, width: 64, height: 64, mipmapped: false)
        colorDescriptor.usage = [.renderTarget]
        colorDescriptor.storageMode = .private
        let depthDescriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .depth32Float, width: 64, height: 64, mipmapped: false)
        depthDescriptor.usage = [.renderTarget]
        depthDescriptor.storageMode = .private

        let descriptor = MTLRenderPassDescriptor()
        descriptor.colorAttachments[0].texture = try XCTUnwrap(device.makeTexture(descriptor: colorDescriptor))
        descriptor.colorAttachments[0].loadAction = .clear
        descriptor.colorAttachments[0].storeAction = .store
        descriptor.depthAttachment.texture = try XCTUnwrap(device.makeTexture(descriptor: depthDescriptor))
        descriptor.depthAttachment.loadAction = .clear
        descriptor.depthAttachment.storeAction = .store

        let encoder = try XCTUnwrap(commandBuffer.makeRenderCommandEncoder(descriptor: descriptor))
        let drew = forwardPass.drawViewportGridOverlayIfNeeded(
            settings: settings,
            frameUniforms: frameUniforms,
            encoder: encoder
        )
        encoder.endEncoding()
        commandBuffer.commit()
        commandBuffer.waitUntilCompleted()
        return drew
    }

    /// Frame uniforms whose only field this file cares about is the camera height the grid's
    /// `topSideOnly` rule tests, built through the renderer's own helper so the rest stays realistic.
    private func makeFrameUniforms(
        forwardPass: MetalForwardRenderPass,
        cameraPosition: Vector3
    ) throws -> GPUFrameUniforms {
        let scene = Scene()
        let cameraNode = scene.addCamera(position: cameraPosition, lookAt: Vector3(0, 0, -1), fov: 55)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        let snapshot = RenderFrameSnapshot.make(scene: scene, camera: camera)
        let environment = MetalForwardRenderPass.EnvironmentBindings(
            equirectTexture: nil, environmentCubeTexture: nil, environmentIsCube: false,
            intensity: 1, irradianceTexture: nil, prefilteredTexture: nil, brdfLUTTexture: nil,
            hasDiffuseIBL: false, hasSpecularIBL: false, maxSpecularMip: 0,
            atmosphereTransmittanceLUT: nil
        )
        let shadows = MetalForwardRenderPass.ShadowBindings(
            directionalDepthTexture: nil, pointShadowCubeArray: nil, pointShadowSlices: [],
            spotShadowDepthArray: nil, spotShadowSlices: [], spotShadowViewProjections: [],
            spotShadowTexelSize: 0, spotShadowNormalOffset: 0
        )
        let options = MetalForwardRenderPass.RenderOptions(
            debugViewMode: .shaded, exposure: 0, toneMappingMode: .none,
            fog: RendererFogSettings(), volumetric: RendererVolumetricSettings(),
            specularAntialiasing: RendererSpecularAntialiasingSettings(),
            atmosphere: RendererAtmosphereSettings(),
            foregroundLayer: RendererForegroundLayerSettings(),
            shadowSettings: RendererShadowSettings(), viewportGrid: nil,
            isWireframeModeEnabled: false
        )
        return forwardPass.makeFrameUniforms(
            snapshot: snapshot,
            viewProjection: Matrix4x4.identity().metalSIMD,
            cameraPosition: cameraPosition,
            time: 0,
            shadowFrame: .disabled,
            environment: environment,
            shadows: shadows,
            options: options
        )
    }

    private func makeHot(mesh: Mesh) -> RasterRenderItemHot {
        let node = Node(name: "Item")
        let item = RenderItem(
            node: node,
            mesh: mesh,
            material: nil,
            worldMatrix: node.worldMatrix,
            normalMatrix: node.worldNormalMatrix,
            worldBounds: mesh.bounds,
            renderLayer: .main,
            ignoresClipPlane: false
        )
        return RasterRenderItemHot(item: item, material: RasterMaterialSnapshot(material: nil), coldIndex: 0)
    }

    private func makeHostedView(size: CGFloat = 256) throws -> MTKView {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal device unavailable")
        }
        let rect = NSRect(x: 0, y: 0, width: size, height: size)
        let view = MTKView(frame: rect, device: device)
        view.isPaused = true
        view.enableSetNeedsDisplay = false
        view.autoResizeDrawable = false
        view.drawableSize = CGSize(width: size, height: size)
        let host = NSWindow(contentRect: rect, styleMask: [.borderless], backing: .buffered, defer: false)
        host.contentView = view
        window = host
        return view
    }
}

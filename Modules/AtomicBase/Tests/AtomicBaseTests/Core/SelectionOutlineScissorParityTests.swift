//
//  SelectionOutlineScissorParityTests.swift
//  AtomicBaseTests
//
// Byte-identity guard for the selection-outline scissor optimization.
//
//  The optimization restricts the mask + composite draws to the selection's inflated screen rect
//  instead of running the composite full-screen. It must produce byte-identical pixels: the mask
//  rasterizes only the target meshes, so every filled mask texel lies inside the selection's
//  projected AABB union, and the composite marks a drawable pixel only when a mask texel within
//  `ceil(thickness)` px is set — so no outline pixel can fall outside the union inflated by
//  `ceil(thickness) + 1`. This test encodes the pass twice on the SAME mask — once scissored
//  (production) and once forced full-screen (`forcesFullScreenScissor: true`) — and asserts the two
//  drawable read-backs are identical, proving the scissored region drops nothing.
//

import XCTest
import Metal
import MetalKit
import simd
@testable import AtomicBase

@MainActor
final class SelectionOutlineScissorParityTests: XCTestCase {
    /// A small object well in front of the camera: its projected screen rect is a small fraction of
    /// the drawable, so the scissor genuinely shrinks the composited region (the meaningful case).
    func testScissoredOutlineIsByteIdenticalToFullScreenForSmallSelection() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal device unavailable") }
        let queue = try XCTUnwrap(device.makeCommandQueue())
        let library = try makeAtomicBaseLibrary(device: device)
        let size: CGFloat = 256

        // Host an MTKView so the outline pass can configure against real drawable/depth formats.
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

        let pass = MetalSelectionOutlinePass(device: device)
        try pass.configure(library: library, view: view)

        // Scene: one small cube near the center, plus a second object elsewhere, both in front of the
        // camera. Select only the small cube.
        let scene = Scene(environment: SceneEnvironment(background: .color(.zero), ambientLight: .none))
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 6), lookAt: .zero, fov: 50)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        camera.setAspect(width: Float(size), height: Float(size))
        let target = scene.addMesh(
            name: "Selected",
            mesh: Primitives.cube(size: 0.4),
            material: BasicMaterial(color: Vector3(0.8, 0.8, 0.8)),
            position: Vector3(0.4, 0.2, 0)
        )
        scene.addMesh(
            name: "Other",
            mesh: Primitives.cube(size: 0.4),
            material: BasicMaterial(color: Vector3(0.3, 0.3, 0.3)),
            position: Vector3(-1.4, -0.8, 0)
        )

        let snapshot = RenderFrameSnapshot.make(scene: scene, camera: camera)
        let viewProjection = (camera.projectionMatrix * camera.viewMatrix).metalSIMD

        // The mask vertex shader reads only `frameUniforms.viewProj`; build a minimal set through the
        // renderer's own helper (empty environment/shadow bindings) so the field is populated exactly
        // as production would.
        let frameUniforms = try makeFrameUniforms(
            device: device, library: library, snapshot: snapshot,
            viewProjection: viewProjection, cameraPosition: Vector3(0, 0, 6)
        )

        let settings = RendererObjectOutlineSettings(
            isEnabled: true,
            targetIDs: [RendererObjectID(node: target)],
            thicknessInPixels: 3,
            occlusionMode: .visibleThroughScene,
            edgeStyle: nil
        )

        // Sanity: the production scissor rect for this selection is a strict sub-region of the
        // drawable, so the two paths below genuinely differ in what they rasterize.
        let items = snapshot.visibleItems.filter { settings.targetIDs.contains($0.objectID) }
        XCTAssertEqual(items.count, 1, "exactly the selected cube is outlined")
        let productionScissor = try XCTUnwrap(
            ScreenProjectedBounds.selectionScissorRect(
                forAABBs: items.map(\.worldBounds),
                viewProjection: viewProjection,
                inflatePixels: ceil(settings.thicknessInPixels) + 1,
                width: Int(size),
                height: Int(size)
            ),
            "the small in-front cube must yield a valid (non-fallback) scissor rect"
        )
        XCTAssertLessThan(productionScissor.width, Int(size),
                          "the scissor must be narrower than the drawable for this to be a meaningful test")
        XCTAssertLessThan(productionScissor.height, Int(size))

        let scissored = try renderOutline(
            pass: pass, settings: settings, snapshot: snapshot, frameUniforms: frameUniforms,
            device: device, queue: queue, size: Int(size), colorFormat: view.colorPixelFormat,
            forcesFullScreenScissor: false
        )
        let fullScreen = try renderOutline(
            pass: pass, settings: settings, snapshot: snapshot, frameUniforms: frameUniforms,
            device: device, queue: queue, size: Int(size), colorFormat: view.colorPixelFormat,
            forcesFullScreenScissor: true
        )

        XCTAssertEqual(scissored, fullScreen,
                       "the scissored outline composite must be byte-identical to the full-screen composite")
        // The outline must actually exist (otherwise the equality above is a trivial pass).
        XCTAssertTrue(fullScreen.contains { $0 != 0 }, "control must contain a visible outline")

        withExtendedLifetime((pass, host)) {}
    }

    /// Encodes the outline pass into a fresh drawable-format texture and returns its bytes.
    private func renderOutline(
        pass: MetalSelectionOutlinePass,
        settings: RendererObjectOutlineSettings,
        snapshot: RenderFrameSnapshot,
        frameUniforms: GPUFrameUniforms,
        device: MTLDevice,
        queue: MTLCommandQueue,
        size: Int,
        colorFormat: MTLPixelFormat,
        forcesFullScreenScissor: Bool
    ) throws -> [UInt8] {
        let colorDescriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: colorFormat, width: size, height: size, mipmapped: false)
        colorDescriptor.usage = [.renderTarget, .shaderRead]
        colorDescriptor.storageMode = .shared
        let drawableTexture = try XCTUnwrap(device.makeTexture(descriptor: colorDescriptor))

        let depthDescriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .depth32Float, width: size, height: size, mipmapped: false)
        depthDescriptor.usage = [.renderTarget, .shaderRead]
        depthDescriptor.storageMode = .private
        let depthTexture = try XCTUnwrap(device.makeTexture(descriptor: depthDescriptor))

        // Clear the drawable to a known non-zero background so the composite's blend is exercised
        // identically in both runs.
        let commandBuffer = try XCTUnwrap(queue.makeCommandBuffer())
        let clearDescriptor = MTLRenderPassDescriptor()
        clearDescriptor.colorAttachments[0].texture = drawableTexture
        clearDescriptor.colorAttachments[0].loadAction = .clear
        clearDescriptor.colorAttachments[0].storeAction = .store
        clearDescriptor.colorAttachments[0].clearColor = MTLClearColor(red: 0.1, green: 0.1, blue: 0.12, alpha: 1)
        let clearEncoder = try XCTUnwrap(commandBuffer.makeRenderCommandEncoder(descriptor: clearDescriptor))
        clearEncoder.endEncoding()
        // Clear the depth attachment too (the mask samples it depending on occlusion mode).
        let depthClear = MTLRenderPassDescriptor()
        depthClear.depthAttachment.texture = depthTexture
        depthClear.depthAttachment.loadAction = .clear
        depthClear.depthAttachment.storeAction = .store
        depthClear.depthAttachment.clearDepth = 1.0
        let depthEncoder = try XCTUnwrap(commandBuffer.makeRenderCommandEncoder(descriptor: depthClear))
        depthEncoder.endEncoding()

        var stats = RendererStats()
        pass.render(
            settings: settings,
            snapshot: snapshot,
            frameUniforms: frameUniforms,
            drawableTexture: drawableTexture,
            depthTexture: depthTexture,
            drawableSize: CGSize(width: size, height: size),
            commandBuffer: commandBuffer,
            resourceCache: MetalResourceCache(device: device),
            stats: &stats,
            forcesFullScreenScissor: forcesFullScreenScissor
        )
        commandBuffer.commit()
        commandBuffer.waitUntilCompleted()

        let bytesPerRow = size * 4
        var bytes = [UInt8](repeating: 0, count: bytesPerRow * size)
        bytes.withUnsafeMutableBytes { raw in
            drawableTexture.getBytes(
                raw.baseAddress!,
                bytesPerRow: bytesPerRow,
                from: MTLRegionMake2D(0, 0, size, size),
                mipmapLevel: 0
            )
        }
        return bytes
    }

    /// Builds a `GPUFrameUniforms` with `viewProj` set (the only field the mask shader reads), using
    /// the renderer's own helper with empty environment/shadow bindings.
    private func makeFrameUniforms(
        device: MTLDevice,
        library: MTLLibrary,
        snapshot: RenderFrameSnapshot,
        viewProjection: simd_float4x4,
        cameraPosition: Vector3
    ) throws -> GPUFrameUniforms {
        let resourceCache = MetalResourceCache(device: device)
        let forwardPass = MetalForwardRenderPass(
            device: device,
            materialBinder: MetalMaterialBinder(resourceCache: resourceCache),
            resourceCache: resourceCache,
            frameSlotCount: 3
        )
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
            snapshot: snapshot, viewProjection: viewProjection, cameraPosition: cameraPosition,
            time: 0, shadowFrame: .disabled, environment: environment, shadows: shadows,
            options: options
        )
    }

    private func makeAtomicBaseLibrary(device: MTLDevice) throws -> MTLLibrary {
        let testBundle = Bundle(for: SelectionOutlineScissorParityTests.self)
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

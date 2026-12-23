// Metal-backed presentation adapter for an opaque render-view surface.
import MetalKit
import SwiftUI

#if os(macOS)
import AppKit
private typealias RenderViewPlatformRepresentable = NSViewRepresentable
#elseif canImport(UIKit)
import UIKit
private typealias RenderViewPlatformRepresentable = UIViewRepresentable
#endif

/// Presents a ``RenderViewSurface`` directly from its GPU color texture.
///
/// `revision` is an explicit invalidation token so hosts can keep the surface reference stable while
/// asking the small Metal view to draw each newly submitted camera frame.
public struct RenderViewSurfaceView: View {
    private let surface: RenderViewSurface
    private let revision: UInt64

    public init(surface: RenderViewSurface, revision: UInt64) {
        self.surface = surface
        self.revision = revision
    }

    public var body: some View {
        RenderViewMetalContainer(surface: surface, revision: revision)
    }
}

private struct RenderViewMetalContainer: RenderViewPlatformRepresentable {
    let surface: RenderViewSurface
    let revision: UInt64

    func makeCoordinator() -> Coordinator {
        Coordinator(surface: surface, revision: revision)
    }

    private func configure(_ view: MTKView, coordinator: Coordinator) -> MTKView {
        view.device = surface.device
        view.colorPixelFormat = surface.colorTexture.pixelFormat
        view.framebufferOnly = true
        view.enableSetNeedsDisplay = true
        view.isPaused = true
        view.delegate = coordinator
        view.clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 1)
        coordinator.update(surface: surface, revision: revision, view: view)
        return view
    }

    #if os(macOS)
    func makeNSView(context: Context) -> MTKView {
        configure(MTKView(frame: .zero, device: surface.device), coordinator: context.coordinator)
    }

    func updateNSView(_ view: MTKView, context: Context) {
        context.coordinator.update(surface: surface, revision: revision, view: view)
    }
    #endif

    #if canImport(UIKit)
    func makeUIView(context: Context) -> MTKView {
        configure(MTKView(frame: .zero, device: surface.device), coordinator: context.coordinator)
    }

    func updateUIView(_ view: MTKView, context: Context) {
        context.coordinator.update(surface: surface, revision: revision, view: view)
    }
    #endif
}

private extension RenderViewMetalContainer {
    @MainActor
    final class Coordinator: NSObject, MTKViewDelegate {
        private var surface: RenderViewSurface
        private var revision: UInt64

        init(surface: RenderViewSurface, revision: UInt64) {
            self.surface = surface
            self.revision = revision
        }

        func update(surface: RenderViewSurface, revision: UInt64, view: MTKView) {
            self.surface = surface
            guard revision != self.revision || view.drawableSize == .zero else { return }
            self.revision = revision
            requestDraw(view)
        }

        func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {
            requestDraw(view)
        }

        func draw(in view: MTKView) {
            guard let drawable = view.currentDrawable,
                  let commandBuffer = surface.commandQueue.makeCommandBuffer() else {
                return
            }

            let descriptor = MTLRenderPassDescriptor()
            descriptor.colorAttachments[0].texture = drawable.texture
            descriptor.colorAttachments[0].loadAction = .clear
            descriptor.colorAttachments[0].storeAction = .store
            descriptor.colorAttachments[0].clearColor = view.clearColor
            guard let encoder = commandBuffer.makeRenderCommandEncoder(descriptor: descriptor) else {
                return
            }

            encoder.label = "Render View Presentation"
            encoder.setRenderPipelineState(surface.presentationPipeline)
            encoder.setFragmentTexture(surface.colorTexture, index: 0)
            var uniforms = GPUDownsampleUniforms(
                sourceTexelSize: SIMD2<Float>(
                    1 / Float(surface.width),
                    1 / Float(surface.height)
                ),
                factor: 1
            )
            encoder.setFragmentBytes(
                &uniforms,
                length: MemoryLayout<GPUDownsampleUniforms>.stride,
                index: 0
            )
            encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
            encoder.endEncoding()

            commandBuffer.label = "Atomic Render View Presentation"
            commandBuffer.present(drawable)
            commandBuffer.commit()
        }

        private func requestDraw(_ view: MTKView) {
            #if os(macOS)
            view.setNeedsDisplay(view.bounds)
            #else
            view.setNeedsDisplay()
            #endif
        }
    }
}

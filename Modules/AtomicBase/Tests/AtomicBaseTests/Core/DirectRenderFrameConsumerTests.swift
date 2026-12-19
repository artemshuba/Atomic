import AppKit
import Metal
import XCTest
import AtomicBase

/// A host that sees only the public API draws a direct frame: values in, a picture out, with no
/// `Scene`, `Node` or live `Material` anywhere. This file must not use `@testable`.
final class DirectRenderFrameConsumerTests: XCTestCase {
    private static let imageSize = CGSize(width: 32, height: 32)

    @MainActor
    func testHostDrawsADirectFrameThroughPublicAPI() async throws {
        let renderer = try MetalRenderer()
        defer { renderer.teardown() }
        let normal = Vector3(0, 0, 1)
        let white = Vector3(1, 1, 1)
        let mesh = Mesh(vertices: [
            Vertex(position: Vector3(-1, -1, 0), color: white, normal: normal),
            Vertex(position: Vector3(1, -1, 0), color: white, normal: normal),
            Vertex(position: Vector3(0, 1, 0), color: white, normal: normal),
        ])
        let material = RenderBasicMaterialSnapshot(
            surface: SurfaceProperties(baseColor: Vector3(0.9, 0.4, 0.2), colorEncoding: .linear))
        let frame = DirectRenderFrame(
            camera: DirectRenderCamera(worldMatrix: .identity(), projection: CameraProjection(fieldOfViewYDegrees: 60)),
            items: [DirectRenderItem(id: 1, mesh: DirectRenderMesh(mesh), material: .basic(material),
                                     worldMatrix: .translation(Vector3(0, 0, -3)))],
            environment: SceneEnvironment(background: .color(Vector3(0, 0, 0), colorEncoding: .linear),
                                          ambientLight: .color(Vector3(0.6, 0.6, 0.6))))

        let ticket = renderer.prepareResources(for: ResourcePreparationRequest(meshes: [mesh]), priority: .high)
        try await ticket.value
        defer { ticket.cancel() }
        let rendered = await renderer.renderImage(frame, size: Self.imageSize)
        let image = try XCTUnwrap(rendered, "\(String(describing: renderer.lastRenderFailure))")

        XCTAssertEqual(image.width, 32)
        XCTAssertEqual(image.height, 32)
        let centre = (16 * image.width + 16) * 4
        XCTAssertGreaterThan(image.rgba8Pixels[centre], 64, "the triangle covers the centre")
        XCTAssertEqual(image.rgba8Pixels[0], 0, "the corner shows the black background")
    }
    /// The same host puts a live view in its window and ends it.
    @MainActor
    func testHostMakesALiveViewThroughPublicAPI() throws {
        let renderer = try MetalRenderer()
        defer { renderer.teardown() }
        let view = try renderer.makeDirectRenderView(setup: DirectRenderSetup(sampleCount: 4), source: { tick in
            let angle = Float(tick.presentationTime)
            let camera = DirectRenderCamera(worldMatrix: .rotationY(angle) * .translation(Vector3(0, 0, 4)))
            return DirectFrameStep(frame: DirectRenderFrame(camera: camera, items: []), isAnimating: true)
        }, eventHandler: { event in
            if case .failed(let failure) = event { print(failure.message) }
        })

        view.frame = NSRect(x: 0, y: 0, width: 64, height: 48)
        view.setNeedsFrame()
        view.takeSettings(from: renderer)
        try view.use(DirectRenderSetup(sampleCount: 1), of: renderer)
        view.retire()
        view.retire()
    }
    /// The same host puts a pass of its own between the stock picture and the output, in a still and a view alike.
    @MainActor
    func testHostAddsItsOwnPassThroughPublicAPI() async throws {
        let renderer = try MetalRenderer()
        defer { renderer.teardown() }
        let library = try await renderer.device.makeLibrary(source: """
            #include <metal_stdlib>
            using namespace metal;
            vertex float4 v_host(uint id [[vertex_id]]) { return float4(id == 1 ? 3 : -1, id == 2 ? 3 : -1, 0, 1); }
            fragment float4 f_host(float4 p [[position]], texture2d<float> scene [[texture(0)]]) {
                return float4(1 - scene.read(uint2(p.xy)).rgb, 1);
            }
            """, options: nil)
        let descriptor = MTLRenderPipelineDescriptor()
        descriptor.vertexFunction = library.makeFunction(name: "v_host")
        descriptor.fragmentFunction = library.makeFunction(name: "f_host")
        descriptor.colorAttachments[0].pixelFormat = renderer.directOutputPixelFormat
        let pipeline = try await renderer.device.makeRenderPipelineState(descriptor: descriptor)

        var passes = DirectPassGraph()
        passes.addPass(DirectFramePass("invert", reads: [.sceneColor], writes: [.output]) { context in
            context.encoder.setRenderPipelineState(pipeline)
            context.encoder.setFragmentTexture(try context.texture(.sceneColor), index: 0)
            context.encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
        })
        XCTAssertEqual(try passes.check().passes, [DirectPassOrder.stockPassName, "invert"])

        let setup = DirectRenderSetup(passes: passes)
        let frame = DirectRenderFrame(
            camera: DirectRenderCamera(worldMatrix: .identity()), items: [],
            environment: SceneEnvironment(background: .color(Vector3(1, 0, 0), colorEncoding: .linear)))
        let image = try await renderer.renderImage(frame, size: Self.imageSize, setup: setup)
        XCTAssertEqual(Array(image.rgba8Pixels.prefix(4)), [0, 255, 255, 255])
        try renderer.makeDirectRenderView(setup: setup, source: { _ in DirectFrameStep(frame: frame) }).retire()
    }
}

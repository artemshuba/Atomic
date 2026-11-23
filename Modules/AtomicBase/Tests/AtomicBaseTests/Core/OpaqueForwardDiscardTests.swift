//
//  OpaqueForwardDiscardTests.swift
//  AtomicBaseTests
//
//  Opaque forward draws without a cutout use a twin of the forward pipeline whose fragment function
//  cannot discard (`kForwardOpaqueNoDiscard`), so Apple GPUs keep removing hidden surfaces before
//  shading. Cutout materials and section cuts keep the discarding pipeline; the picture is unchanged
//  (the alpha-cutout and section-cut render tests cover what the discard does).
//
import Metal
import XCTest
@testable import AtomicBase

@MainActor
final class OpaqueForwardDiscardTests: XCTestCase {

    private func makeAtomicBaseLibrary(device: MTLDevice) throws -> MTLLibrary {
        for bundle in [Bundle(for: OpaqueForwardDiscardTests.self), Bundle.main] {
            if let url = bundle.url(forResource: "Atomic_AtomicBase", withExtension: "bundle"),
               let resources = Bundle(url: url),
               let library = try? device.makeDefaultLibrary(bundle: resources) { return library }
        }
        throw XCTSkip("AtomicBase Metal library bundle unavailable")
    }

    func testOpaquePipelinesHaveACachedTwinThatCannotDiscard() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal device unavailable") }
        let store = MetalForwardPipelineStore(device: device)
        try store.configureCore(library: makeAtomicBaseLibrary(device: device), colorPixelFormat: RenderConfiguration().metalColorPixelFormat)
        let opaque = try XCTUnwrap(store.pipeline)
        let twin = try XCTUnwrap(store.nonDiscardingTwin(of: opaque))
        XCTAssertFalse(twin === opaque, "the twin is its own pipeline")
        XCTAssertTrue(store.nonDiscardingTwin(of: opaque) === twin, "built once, then cached")

        let hdr = try XCTUnwrap(store.formatMatchedOpaquePipeline(colorFormat: .rgba16Float, sampleCount: 1))
        XCTAssertNotNil(store.nonDiscardingTwin(of: hdr), "format-matched opaque variants have twins too")

        let transparent = try XCTUnwrap(store.transparentPipeline)
        XCTAssertNil(store.nonDiscardingTwin(of: transparent), "blended pipelines keep their discard")
    }

    /// A cutout card in front of an opaque wall, drawn by the live frame (no section cut, so opaque
    /// draws take the twin): the card's holes still show the wall, the card's solid part still hides it.
    func testCutoutCardsStillCutWhileOpaqueDrawsCannotDiscard() async throws {
        let renderer = try MetalRenderer()
        let scene = Scene(environment: SceneEnvironment(background: .color(Vector3(0, 0, 0)), ambientLight: .color(Vector3(1, 1, 1))))
        scene.addMesh(name: "Wall", mesh: Primitives.plane(width: 4, depth: 4),
                      material: BasicMaterial(color: Vector3(0, 1, 0), lightingEnabled: false),
                      position: Vector3(0, 0, -1), rotation: Vector3(Float.pi / 2, 0, 0))
        // Left half opaque red, right half transparent: alpha-tested at one half.
        let pixels: [UInt8] = [255, 0, 0, 255, 255, 0, 0, 0]
        let card = TextureMaterial(
            diffuse: TextureReference(source: .generated(.rgba8Unorm(width: 2, height: 1, bytes: pixels)), colorEncoding: .sRGB),
            lightingEnabled: false, opacityThreshold: 0.5, cullMode: .none)
        card.textureFiltering = .nearest
        scene.addMesh(name: "Card", mesh: Primitives.plane(width: 2, depth: 2), material: card,
                      position: Vector3(0, 0, 0), rotation: Vector3(Float.pi / 2, 0, 0))
        let camera = scene.addCamera(position: Vector3(0, 0, 3), lookAt: .zero, fov: 50, near: 0.1, far: 20)
        let rendered = await renderer.renderAccumulatedImage(
            scene: scene, camera: camera, size: CGSize(width: 64, height: 64), frames: 1)
        let image = try XCTUnwrap(rendered)
        func pixel(_ x: Int, _ y: Int) -> (r: UInt8, g: UInt8) {
            let offset = (y * image.width + x) * 4
            return (image.rgba8Pixels[offset], image.rgba8Pixels[offset + 1])
        }
        let left = pixel(24, 32), right = pixel(40, 32)
        XCTAssertGreaterThan(left.r, left.g, "the card's solid half hides the wall: \(left)")
        XCTAssertGreaterThan(right.g, right.r, "the card's hole shows the wall behind it: \(right)")
    }
}

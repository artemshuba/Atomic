import MetalKit
import XCTest
@testable import AtomicBase

@MainActor
final class ParticleRenderTests: XCTestCase {
    private func makeRenderer() throws -> MetalRenderer {
        try MetalRenderer()
    }

    private func pixel(in image: RenderedImage, x: Int, y: Int) -> (r: Int, g: Int, b: Int, a: Int) {
        let index = (y * image.width + x) * 4
        let p = image.rgba8Pixels
        return (Int(p[index]), Int(p[index + 1]), Int(p[index + 2]), Int(p[index + 3]))
    }

    // MARK: - GPU layout

    /// The CPU instance struct must match the `ParticleInstance` layout the vertex shader reads.
    func testGPUParticleInstanceMatchesShaderLayout() {
        XCTAssertEqual(MemoryLayout<GPUParticleInstance>.stride, 48)
        XCTAssertEqual(MemoryLayout<GPUParticleInstance>.alignment, 16)
        XCTAssertEqual(MemoryLayout<GPUParticleBatchUniforms>.stride, 48)
    }

    // MARK: - Component capture + collection

    /// A `BillboardComponent` captures a one-instance batch at its node's world position.
    func testBillboardComponentCapturesInstanceAtWorldPosition() {
        let scene = Scene()
        let node = scene.addNode(name: "Spark", position: Vector3(1, 2, 3))
        let billboard = BillboardComponent(size: 2, color: Vector3(1, 0, 0), alpha: 0.5)
        node.addComponent(billboard)

        let batch = try? XCTUnwrap(billboard.captureParticleBatch())
        XCTAssertEqual(batch?.instances.count, 1)
        XCTAssertEqual(batch?.instances.first?.worldPosition, Vector3(1, 2, 3))
        XCTAssertEqual(batch?.instances.first?.size, 2)
        XCTAssertEqual(batch?.instances.first?.alpha, 0.5)
    }

    /// An invisible or fully transparent billboard contributes nothing.
    func testBillboardComponentSkipsWhenNotDrawable() {
        let scene = Scene()
        let node = scene.addNode(name: "Hidden")
        let billboard = BillboardComponent(size: 1)
        node.addComponent(billboard)

        billboard.isVisible = false
        XCTAssertNil(billboard.captureParticleBatch())
        billboard.isVisible = true
        billboard.alpha = 0
        XCTAssertNil(billboard.captureParticleBatch())
    }

    /// The collector gathers billboard sources into the submission's particle batches.
    func testCollectorGathersBillboardBatches() throws {
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 5), lookAt: .zero, fov: 60)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        let node = scene.addNode(name: "Spark", position: .zero)
        node.addComponent(BillboardComponent(size: 1, color: Vector3(0, 1, 0)))

        let submission = SceneRenderCollector().collect(scene: scene, camera: camera)
        XCTAssertEqual(submission.particleBatches.count, 1)
        XCTAssertEqual(submission.particleBatches.first?.instances.first?.color, Vector3(0, 1, 0))
    }

    // MARK: - Flipbook playback

    /// Flipbook playback advances and loops the sprite frame over time.
    func testBillboardFlipbookAdvancesAndLoops() {
        let billboard = BillboardComponent(
            spriteSheet: ParticleSpriteSheet(columns: 4, rows: 1),
            framesPerSecond: 10,
            loops: true
        )
        billboard.update(deltaTime: 0.1)
        XCTAssertEqual(billboard.spriteFrame, 1)
        billboard.update(deltaTime: 0.2)
        XCTAssertEqual(billboard.spriteFrame, 3)
        billboard.update(deltaTime: 0.1) // wraps 3 -> 0
        XCTAssertEqual(billboard.spriteFrame, 0)
    }

    /// Non-looping flipbook playback clamps on the last frame.
    func testBillboardFlipbookClampsWhenNotLooping() {
        let billboard = BillboardComponent(
            spriteSheet: ParticleSpriteSheet(columns: 3, rows: 1),
            framesPerSecond: 10,
            loops: false
        )
        billboard.update(deltaTime: 10)
        XCTAssertEqual(billboard.spriteFrame, 2)
    }

    // MARK: - Rendering

    /// A colored billboard is rasterized as a camera-facing quad: it fills the image center and leaves
    /// the corners at the cleared background. This exercises the full path component -> collector ->
    /// snapshot -> particle pass -> pixels in the offscreen renderer.
    func testColoredBillboardRendersOverBackground() async throws {
        let renderer = try makeRenderer()
        let scene = Scene(environment: SceneEnvironment(
            background: .color(Vector3(0, 0, 0), colorEncoding: .linear)
        ))
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 4), lookAt: .zero, fov: 60)
        let node = scene.addNode(name: "Billboard", position: .zero)
        node.addComponent(BillboardComponent(
            size: 3,
            color: Vector3(1, 0, 0),
            alpha: 1,
            blendMode: .alpha,
            shape: .texturedQuad
        ))

        let __pt52 = await renderer.renderImage(
            scene: scene,
            camera: cameraNode,
            size: CGSize(width: 64, height: 64),
            supersampleFactor: 1
        )
        let image = try XCTUnwrap(__pt52)

        let center = pixel(in: image, x: 32, y: 32)
        XCTAssertGreaterThan(center.r, 120, "billboard center should be lit red")
        XCTAssertGreaterThan(center.r, center.g + 40)
        XCTAssertGreaterThan(center.r, center.b + 40)

        let corner = pixel(in: image, x: 2, y: 2)
        XCTAssertLessThan(corner.r, 40, "corner should remain the cleared background")
    }

    /// The `.square` fast-path shape renders a solid tinted quad without a texture bind: it fills the
    /// center and leaves corners at the background, matching the untextured `texturedQuad` look.
    func testSquareShapeRendersFlatColoredQuad() async throws {
        let renderer = try makeRenderer()
        let scene = Scene(environment: SceneEnvironment(
            background: .color(Vector3(0, 0, 0), colorEncoding: .linear)
        ))
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 4), lookAt: .zero, fov: 60)
        let node = scene.addNode(name: "Square", position: .zero)
        node.addComponent(BillboardComponent(
            size: 3,
            color: Vector3(0, 0, 1),
            alpha: 1,
            blendMode: .alpha,
            shape: .square
        ))

        let rendered = await renderer.renderImage(
            scene: scene, camera: cameraNode,
            size: CGSize(width: 64, height: 64), supersampleFactor: 1)
        let image = try XCTUnwrap(rendered)

        let center = pixel(in: image, x: 32, y: 32)
        XCTAssertGreaterThan(center.b, 120, "square center should be lit blue")
        XCTAssertGreaterThan(center.b, center.r + 40)
        XCTAssertGreaterThan(center.b, center.g + 40)

        let corner = pixel(in: image, x: 2, y: 2)
        XCTAssertLessThan(corner.b, 40, "corner should remain the cleared background")
    }

    /// A transparent billboard does not change the rendered image.
    func testTransparentBillboardLeavesBackgroundUnchanged() async throws {
        let renderer = try makeRenderer()
        func render(addBillboard: Bool) async throws -> RenderedImage {
            let scene = Scene(environment: SceneEnvironment(
                background: .color(Vector3(0, 0, 0), colorEncoding: .linear)
            ))
            let cameraNode = scene.addCamera(position: Vector3(0, 0, 4), lookAt: .zero, fov: 60)
            if addBillboard {
                let node = scene.addNode(name: "Billboard", position: .zero)
                node.addComponent(BillboardComponent(size: 3, color: Vector3(1, 0, 0), alpha: 0))
            }
            let __pt53 = await renderer.renderImage(
                scene: scene, camera: cameraNode,
                size: CGSize(width: 32, height: 32), supersampleFactor: 1)
            return try XCTUnwrap(__pt53)
        }
        let withBillboard = try await render(addBillboard: true)
        let withoutBillboard = try await render(addBillboard: false)
        XCTAssertEqual(withBillboard.rgba8Pixels, withoutBillboard.rgba8Pixels)
    }
}

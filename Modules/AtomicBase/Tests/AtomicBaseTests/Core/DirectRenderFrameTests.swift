import Metal
import XCTest
@testable import AtomicBase

/// Direct frames (`DirectRenderFrame`, Photon P1a): the stock raster still drawn from values, with no
/// scene collected, against the scene-driven still of the same triangle; residency through preparation
/// tickets, and failures that upload, release and clear nothing.
@MainActor
final class DirectRenderFrameTests: XCTestCase {
    private static let imageSize = CGSize(width: 64, height: 48)
    /// A black background and a bright ambient fill: no lights, yet the lit stock shading shows.
    private static let environment = SceneEnvironment(
        background: .color(Vector3(0, 0, 0), colorEncoding: .linear),
        ambientLight: .color(Vector3(0.6, 0.6, 0.6)))
    private static let triangleColor = Vector3(0.9, 0.4, 0.2)

    // MARK: Helpers

    /// One triangle in the XY plane, facing `+Z`.
    private static func triangle() -> Mesh {
        let normal = Vector3(0, 0, 1)
        let white = Vector3(1, 1, 1)
        return Mesh(vertices: [
            Vertex(position: Vector3(-1, -1, 0), color: white, normal: normal),
            Vertex(position: Vector3(1, -1, 0), color: white, normal: normal),
            Vertex(position: Vector3(0, 1, 0), color: white, normal: normal),
        ])
    }

    private static func material() -> BasicMaterial {
        BasicMaterial(color: triangleColor, colorEncoding: .linear)
    }

    /// The triangle three metres in front of a camera at the origin.
    private func makeScene(_ mesh: Mesh) -> (scene: Scene, triangle: Node, camera: Node) {
        let scene = Scene(environment: Self.environment)
        let triangle = scene.addMesh(name: "Triangle", mesh: mesh, material: Self.material(),
                                     position: Vector3(0, 0, -3))
        let camera = scene.addCamera(position: .zero, lookAt: Vector3(0, 0, -1), fov: 60)
        return (scene, triangle, camera)
    }

    /// The same view as values, read from the scene's nodes.
    private func makeFrame(_ mesh: Mesh, triangle: Node, camera: Node) throws -> DirectRenderFrame {
        let projection = try XCTUnwrap(camera.getComponent(CameraComponent.self)).projection
        let item = DirectRenderItem(
            id: 1, mesh: DirectRenderMesh(mesh),
            material: .basic(RenderBasicMaterialSnapshot(material: Self.material())),
            worldMatrix: triangle.worldMatrix, name: "Triangle")
        return DirectRenderFrame(camera: DirectRenderCamera(worldMatrix: camera.worldMatrix, projection: projection),
                                 items: [item], environment: Self.environment)
    }

    private func render(_ frame: DirectRenderFrame, with renderer: MetalRenderer) async -> RenderedImage? {
        await renderer.renderImage(frame, size: Self.imageSize, options: RenderImageOptions(supersampleFactor: 1))
    }

    private func render(_ scene: Scene, camera: Node, with renderer: MetalRenderer) async -> RenderedImage? {
        await renderer.renderImage(scene: scene, camera: camera, size: Self.imageSize, supersampleFactor: 1)
    }

    private func prepare(_ mesh: Mesh, on renderer: MetalRenderer) async throws -> ResourcePreparationTicket {
        let ticket = renderer.prepareResources(for: ResourcePreparationRequest(meshes: [mesh]), priority: .high)
        try await ticket.value
        return ticket
    }

    private func assertPixelEqual(_ actual: RenderedImage, _ expected: RenderedImage, _ message: String,
                                  file: StaticString = #filePath, line: UInt = #line) {
        XCTAssertEqual(actual.width, expected.width, message, file: file, line: line)
        XCTAssertEqual(actual.height, expected.height, message, file: file, line: line)
        let differing = zip(actual.rgba8Pixels, expected.rgba8Pixels).enumerated()
            .filter { $0.element.0 != $0.element.1 }
        if let first = differing.first {
            let pixel = first.offset / 4
            XCTFail("\(message): \(differing.count) bytes differ, first at pixel (\(pixel % actual.width), "
                    + "\(pixel / actual.width)) \(first.element.0) vs \(first.element.1)", file: file, line: line)
        }
    }

    /// The red channel at the image's centre, where the triangle is.
    private func centreRed(_ image: RenderedImage) -> UInt8 {
        image.rgba8Pixels[((image.height / 2) * image.width + image.width / 2) * 4]
    }

    // MARK: Values

    func testCameraSnapshotFromValuesMatchesTheLiveCamera() throws {
        let scene = Scene()
        let node = scene.addCamera(position: Vector3(1, 2, 3), lookAt: Vector3(0, 0.5, -2), fov: 50)
        let camera = try XCTUnwrap(node.getComponent(CameraComponent.self))
        camera.setAspect(width: 1600, height: 900)
        let live = RenderCameraSnapshot(camera: camera)
        let values = RenderCameraSnapshot(worldMatrix: node.worldMatrix, projection: camera.projection)

        for index in 0..<16 {
            XCTAssertEqual(values.viewMatrix[index], live.viewMatrix[index], accuracy: 1e-6)
            XCTAssertEqual(values.viewProjectionMatrix[index], live.viewProjectionMatrix[index], accuracy: 1e-6)
        }
        XCTAssertEqual(values.position, live.position)
        XCTAssertEqual(values.forward, live.forward)
        XCTAssertEqual(values.right, live.right)
        XCTAssertEqual(values.up, live.up)
        XCTAssertEqual(values.aspectRatio, live.aspectRatio)
    }

    func testDirectSnapshotIsBuiltOffTheMainActorWithoutLiveObjects() async throws {
        let mesh = Self.triangle()
        let (_, triangle, camera) = makeScene(mesh)
        let frame = try makeFrame(mesh, triangle: triangle, camera: camera)

        let snapshot = await Task.detached {
            RenderFrameSnapshot(
                direct: frame, camera: frame.camera.snapshot(width: 64, height: 48),
                ambientLight: Vector3(0.6, 0.6, 0.6), settings: RenderFrameSettingsSnapshot(),
                target: RenderFrameTargetSnapshot(width: 64, height: 48))
        }.value

        XCTAssertEqual(snapshot.visibleItems.count, 1)
        XCTAssertEqual(snapshot.shadowItems.count, 1)
        XCTAssertEqual(snapshot.visibleItems.hot[0].mesh, DirectRenderMesh(mesh).key)
        XCTAssertEqual(snapshot.visibleItems.cold[0].material,
                       .basic(RenderBasicMaterialSnapshot(material: Self.material())))
        XCTAssertTrue(snapshot.lights.isEmpty, "zero lights")
        XCTAssertTrue(snapshot.activeTextureReferences.isEmpty)
        XCTAssertNil(snapshot.rayTracedSceneSnapshot)
        XCTAssertEqual(snapshot.sceneTriangleCount, 1)
    }

    // MARK: Rendering

    func testDirectTriangleMatchesTheSceneDrivenStill() async throws {
        let mesh = Self.triangle()
        let (scene, triangle, camera) = makeScene(mesh)
        let sceneRenderer = try MetalRenderer()
        defer { sceneRenderer.teardown() }
        let directRenderer = try MetalRenderer()
        defer { directRenderer.teardown() }

        let sceneImage = await render(scene, camera: camera, with: sceneRenderer)
        let expected = try XCTUnwrap(sceneImage)
        let ticket = try await prepare(mesh, on: directRenderer)
        defer { ticket.cancel() }
        let frame = try makeFrame(mesh, triangle: triangle, camera: camera)
        let directImage = await render(frame, with: directRenderer)
        let actual = try XCTUnwrap(directImage, "\(String(describing: directRenderer.lastRenderFailure))")

        XCTAssertGreaterThan(centreRed(expected), 64, "the triangle is lit by the ambient fill")
        assertPixelEqual(actual, expected, "the direct still equals the scene-driven still")
        XCTAssertEqual(directRenderer.lastOffscreenRasterStats.meshUploadCount, 0, "a direct frame uploads nothing")
        XCTAssertEqual(directRenderer.lastOffscreenRasterStats.frameStatus, .rendered)
    }

    func testDirectFrameWithoutResidentMeshFailsAndUploadsNothing() async throws {
        let mesh = Self.triangle()
        let (_, triangle, camera) = makeScene(mesh)
        let renderer = try MetalRenderer()
        defer { renderer.teardown() }
        let frame = try makeFrame(mesh, triangle: triangle, camera: camera)

        let image = await render(frame, with: renderer)

        XCTAssertNil(image)
        XCTAssertEqual(renderer.lastRenderFailure?.stage, "direct frame residency")
        XCTAssertFalse(renderer.isMeshResident(DirectRenderMesh(mesh).key), "the failed frame uploaded nothing")
        XCTAssertEqual(renderer.resourceCacheEntryCounts.meshGenerations, 0)

        let ticket = try await prepare(mesh, on: renderer)
        let retried = await render(frame, with: renderer)
        XCTAssertNotNil(retried, "the renderer is unharmed: the prepared frame renders")
        XCTAssertNil(renderer.lastRenderFailure)
        ticket.cancel()
    }

    func testDirectMeshStaysWhileItsTicketPinsItAndGoesAfterCancel() async throws {
        let mesh = Self.triangle()
        let (_, triangle, camera) = makeScene(mesh)
        let renderer = try MetalRenderer()
        defer { renderer.teardown() }
        let frame = try makeFrame(mesh, triangle: triangle, camera: camera)
        let key = DirectRenderMesh(mesh).key
        // A scene that does not draw the triangle: its frames prune what they do not reference.
        let other = Scene(environment: Self.environment)
        let otherCamera = other.addCamera(position: .zero, lookAt: Vector3(0, 0, -1))

        let ticket = try await prepare(mesh, on: renderer)
        let direct = await render(frame, with: renderer)
        let otherImage = await render(other, camera: otherCamera, with: renderer)
        XCTAssertNotNil(direct)
        XCTAssertNotNil(otherImage)
        XCTAssertTrue(renderer.isMeshResident(key), "the scene's prune keeps a pinned mesh")
        XCTAssertEqual(renderer.resourcePreparationDiagnostics.pins, 1, "no scene took the pin over")

        ticket.cancel()
        let afterCancel = await render(other, camera: otherCamera, with: renderer)
        XCTAssertNotNil(afterCancel)
        XCTAssertFalse(renderer.isMeshResident(key), "the next prune releases the cancelled ticket's mesh")
        XCTAssertEqual(renderer.resourcePreparationDiagnostics.pins, 0)
        let released = await render(frame, with: renderer)
        XCTAssertNil(released)
        XCTAssertEqual(renderer.lastRenderFailure?.stage, "direct frame residency")
    }

    func testDirectFrameKeepsWhatTheSceneHasResident() async throws {
        let sceneMesh = Self.triangle()
        let (scene, _, camera) = makeScene(sceneMesh)
        let directMesh = Self.triangle()
        let renderer = try MetalRenderer()
        defer { renderer.teardown() }
        let first = await render(scene, camera: camera, with: renderer)
        XCTAssertNotNil(first)
        XCTAssertTrue(renderer.isMeshResident(DirectRenderMesh(sceneMesh).key))

        let ticket = try await prepare(directMesh, on: renderer)
        defer { ticket.cancel() }
        let directTriangle = Node(name: "Direct")
        directTriangle.position = Vector3(0, 0, -3)
        let direct = await render(try makeFrame(directMesh, triangle: directTriangle, camera: camera), with: renderer)
        XCTAssertNotNil(direct)

        XCTAssertTrue(renderer.isMeshResident(DirectRenderMesh(sceneMesh).key), "the direct frame pruned nothing")
        let again = await render(scene, camera: camera, with: renderer)
        XCTAssertNotNil(again)
        XCTAssertEqual(renderer.lastOffscreenRasterStats.meshUploadCount, 0, "the scene's mesh is still there")
    }

    func testUnsupportedMaterialFailsBeforeEncoding() async throws {
        let mesh = Self.triangle()
        let (_, triangle, camera) = makeScene(mesh)
        let renderer = try MetalRenderer()
        defer { renderer.teardown() }
        let ticket = try await prepare(mesh, on: renderer)
        defer { ticket.cancel() }
        var frame = try makeFrame(mesh, triangle: triangle, camera: camera)
        frame.items[0].material = .grid(RenderGridMaterialSnapshot(material: GridMaterial()))

        let image = await render(frame, with: renderer)

        XCTAssertNil(image)
        XCTAssertEqual(renderer.lastRenderFailure?.stage, "direct frame")
        XCTAssertTrue(renderer.isMeshResident(DirectRenderMesh(mesh).key), "a refused frame releases nothing")
    }
}

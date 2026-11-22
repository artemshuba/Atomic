//
//  ShadowOnlyMeshTests.swift
//  AtomicBaseTests
//
//  A shadow-only mesh (`MeshComponent.isShadowOnly`, `InstanceSetComponent.isShadowOnly`) casts its
//  shadow but never draws in the camera's view, nor joins the ray-traced and path-traced scene.
//

import CoreGraphics
import XCTest
@testable import AtomicBase

@MainActor
final class ShadowOnlyMeshTests: XCTestCase {
    /// The collector keeps a shadow-only mesh and instance set among the shadow casters only, on its
    /// first collect and on the cached ones after it.
    func testShadowOnlyRenderablesAreShadowCastersOnly() throws {
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 12), lookAt: .zero, fov: 70, far: 100)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        let seen = scene.addMesh(
            name: "Seen", mesh: Primitives.cube(), material: BasicMaterial(), position: Vector3(-2, 0, 0),
            castsShadows: true, contributesToPathTracing: true)
        let hidden = scene.addMesh(
            name: "Hidden", mesh: Primitives.cube(), material: BasicMaterial(), position: Vector3(2, 0, 0),
            castsShadows: true, contributesToPathTracing: true)
        try XCTUnwrap(hidden.getComponent(MeshComponent.self)).isShadowOnly = true
        let setNode = Node(name: "Set")
        let set = InstanceSetComponent(
            mesh: Primitives.cube(), material: BasicMaterial(),
            transforms: [Matrix4x4.translation(Vector3(0, 2, 0))])
        set.isShadowOnly = true
        setNode.addComponent(set)
        scene.root.addChild(setNode)

        let collector = SceneRenderCollector()
        collector.collectsSceneItems = true
        for pass in 0..<3 {
            let submission = collector.collect(scene: scene, camera: camera)
            let drawn = Set(submission.renderItems.map { ObjectIdentifier($0.node) })
            let casters = Set(submission.shadowItems.map { ObjectIdentifier($0.node) })
            let traced = Set(submission.sceneItems.map { ObjectIdentifier($0.node) })
            let hiddenFromCamera = Set(submission.sceneItems.filter(\.isHiddenFromCamera).map { ObjectIdentifier($0.node) })

            XCTAssertEqual(drawn, [ObjectIdentifier(seen)], "collect \(pass): only the seen mesh draws")
            XCTAssertEqual(
                casters, [ObjectIdentifier(seen), ObjectIdentifier(hidden), ObjectIdentifier(setNode)],
                "collect \(pass): every one casts")
            // Ray tracing keeps them so light meets them; only camera rays pass through them.
            XCTAssertEqual(
                traced, [ObjectIdentifier(seen), ObjectIdentifier(hidden), ObjectIdentifier(setNode)],
                "collect \(pass): every one is traced")
            XCTAssertEqual(
                hiddenFromCamera, [ObjectIdentifier(hidden), ObjectIdentifier(setNode)],
                "collect \(pass): the shadow-only ones are hidden from camera rays")
            XCTAssertEqual(submission.culledMeshCount, 0, "collect \(pass): nothing counts as culled")
        }
    }

    /// A red post over a white floor, lit by a sun from −x: drawn shadow-only, it shadows the floor as
    /// the drawn post does, and nothing red reaches the image.
    func testShadowOnlyMeshCastsItsShadowUnseen() async throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Metal unavailable") }
        let renderer = try MetalRenderer()
        let size = 160

        /// The image, and the shadow visibility (0 shadowed, 255 lit) at the floor's `point`, in the
        /// shadows debug view at full strength.
        func render(
            postIsShadowOnly: Bool, debugShadows: Bool
        ) async throws -> (image: RenderedImage, camera: Node) {
            renderer.debugViewMode = debugShadows ? .shadows : .shaded
            var shadows = renderer.shadowSettings
            shadows.strength = 1
            renderer.shadowSettings = shadows
            let scene = Scene(environment: SceneEnvironment(
                background: .color(Vector3(0, 0, 0), colorEncoding: .linear), ambientLight: .none))
            let cameraNode = scene.addCamera(
                position: Vector3(0, 8, 0.01), lookAt: .zero, fov: 60, near: 0.1, far: 100)
            scene.addMesh(
                name: "Floor", mesh: Primitives.plane(width: 20, depth: 20),
                material: BasicMaterial(color: Vector3(1, 1, 1)), castsShadows: false)
            let post = scene.addMesh(
                name: "Post", mesh: Primitives.cube(size: 1), material: BasicMaterial(color: Vector3(1, 0, 0)),
                position: Vector3(0, 1, 0), scale: Vector3(1, 2, 1), castsShadows: true)
            try XCTUnwrap(post.getComponent(MeshComponent.self)).isShadowOnly = postIsShadowOnly
            // The sun travels (1, −1, 0): the post's shadow runs 2 m along +x from its foot.
            let sun = scene.addLight(
                name: "Sun", type: .directional, color: Vector3(1, 1, 1), intensity: 3, castsShadows: true,
                position: Vector3(-5, 5, 0))
            sun.lookAt(target: .zero)

            let rendered = await renderer.renderImage(
                scene: scene, camera: cameraNode, size: CGSize(width: size, height: size), supersampleFactor: 1)
            return (try XCTUnwrap(rendered), cameraNode)
        }

        /// The red channel at the floor's `point` in `image` seen from `cameraNode`.
        func red(at point: Vector3, in image: RenderedImage, from cameraNode: Node) throws -> Int {
            let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
            var projection = camera.projection
            projection.aspectRatio = 1
            camera.projection = projection
            let clip = camera.projectionMatrix * camera.viewMatrix * Vector4(point.x, point.y, point.z, 1)
            let x = Int((clip.x / clip.w + 1) / 2 * Float(size)), y = Int((1 - clip.y / clip.w) / 2 * Float(size))
            return Int(image.rgba8Pixels[(y * image.width + x) * 4])
        }

        let shadowPoint = Vector3(1.5, 0, 0)
        let openPoint = Vector3(-2.5, 0, 0)
        let seenShadows = try await render(postIsShadowOnly: false, debugShadows: true)
        let hiddenShadows = try await render(postIsShadowOnly: true, debugShadows: true)
        let seenShadow = try red(at: shadowPoint, in: seenShadows.image, from: seenShadows.camera)
        let hiddenShadow = try red(at: shadowPoint, in: hiddenShadows.image, from: hiddenShadows.camera)
        let hiddenOpen = try red(at: openPoint, in: hiddenShadows.image, from: hiddenShadows.camera)
        XCTAssertLessThan(seenShadow, 40, "the drawn post shadows the floor (got \(seenShadow))")
        XCTAssertLessThan(hiddenShadow, 40, "the shadow-only post shadows the floor too (got \(hiddenShadow))")
        XCTAssertGreaterThan(hiddenOpen, 200, "the open floor is lit (got \(hiddenOpen))")

        let seen = try await render(postIsShadowOnly: false, debugShadows: false).image
        let hidden = try await render(postIsShadowOnly: true, debugShadows: false).image
        func redCount(_ image: RenderedImage) -> Int {
            stride(from: 0, to: image.rgba8Pixels.count, by: 4).filter { i in
                image.rgba8Pixels[i] > 120 && image.rgba8Pixels[i + 1] < 60 && image.rgba8Pixels[i + 2] < 60
            }.count
        }
        XCTAssertGreaterThan(redCount(seen), 50, "the drawn post is in the image")
        XCTAssertEqual(redCount(hidden), 0, "the shadow-only post is not")
    }
}

//
//  DirectionalShadowReachRenderTests.swift
//  AtomicBaseTests
//
//  A standing figure throws its shadow onto the floor behind it, farther from the camera than the
//  figure itself. The cascades used to end just past the casters, so that part of the shadow was cut
//  off by a straight line; they now reach as far as the shadow can land on the receivers
//  (`DirectionalShadowFitting.shadowReach`).
//

import CoreGraphics
import XCTest
@testable import AtomicBase

@MainActor
final class DirectionalShadowReachRenderTests: XCTestCase {
    func testShadowBehindTheCasterIsNotCutOff() async throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Metal unavailable") }
        let renderer = try MetalRenderer()
        renderer.debugViewMode = .shadows
        // Full-strength shadows, so the debug view reads 0 in shadow and 255 in light.
        var shadows = renderer.shadowSettings
        shadows.strength = 1
        renderer.shadowSettings = shadows
        let size = 240

        let scene = Scene(environment: SceneEnvironment(
            background: .color(Vector3(0, 0, 0), colorEncoding: .linear), ambientLight: .none))
        let cameraNode = scene.addCamera(position: Vector3(0, 1, 4), lookAt: Vector3(0, 0, -1), fov: 60,
                                         near: 0.1, far: 100)
        // The floor only receives; a 2 m post, 1 m square, is the only caster.
        scene.addMesh(name: "Floor", mesh: Primitives.plane(width: 20, depth: 20),
                      material: BasicMaterial(color: Vector3(1, 1, 1)), castsShadows: false)
        scene.addMesh(name: "Post", mesh: Primitives.cube(size: 1), material: BasicMaterial(color: Vector3(1, 1, 1)),
                      position: Vector3(0, 1, 0), scale: Vector3(1, 2, 1), castsShadows: true)
        // A low sun travelling (1, −0.4, −1): the post's shadow runs far back and to the right, a point
        // at height h landing at (2.5h, 0, −2.5h).
        let sun = scene.addLight(name: "Sun", type: .directional, color: Vector3(1, 1, 1), intensity: 3,
                                 castsShadows: true, position: Vector3(-5, 2, 5))
        sun.lookAt(target: .zero)

        let rendered = await renderer.renderImage(scene: scene, camera: cameraNode,
                                                  size: CGSize(width: size, height: size), supersampleFactor: 1)
        let image = try XCTUnwrap(rendered)

        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        var projection = camera.projection
        projection.aspectRatio = 1
        camera.projection = projection
        let viewProjection = camera.projectionMatrix * camera.viewMatrix
        /// The darkest shadow visibility (0 shadowed, 255 lit) within four pixels of the point, so a
        /// slightly off projection still reaches the shadow's core.
        func visibility(at point: Vector3) -> Double {
            let clip = viewProjection * Vector4(point.x, point.y, point.z, 1)
            let x = Int((clip.x / clip.w + 1) / 2 * Float(size)), y = Int((1 - clip.y / clip.w) / 2 * Float(size))
            var darkest = 255.0
            for py in (y - 4)...(y + 4) {
                for px in (x - 4)...(x + 4) {
                    darkest = min(darkest, Double(image.rgba8Pixels[(py * image.width + px) * 4]))
                }
            }
            return darkest
        }
        // The shadow of the post at 1.7 m lands at (4.25, 0, −4.25), about 8.4 m from the camera along
        // its view — twice as far as the post, past where the cascades used to reach.
        let shadowed = visibility(at: Vector3(4.25, 0, -4.25))
        let open = visibility(at: Vector3(-4.25, 0, -4.25))
        XCTAssertGreaterThan(open, 200, "open floor must be lit (got \(open))")
        XCTAssertLessThan(shadowed, 40, "the post's shadow behind it must not be cut off (got \(shadowed))")
    }
}

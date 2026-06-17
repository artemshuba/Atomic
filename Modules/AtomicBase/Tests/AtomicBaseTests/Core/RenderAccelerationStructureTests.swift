import XCTest
@testable import AtomicBase

final class RenderAccelerationStructureTests: XCTestCase {
    @MainActor
    func testBuildsTrianglesFromFullSnapshotGeometry() throws {
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 5), lookAt: Vector3(0, 0, 0), fov: 90, far: 20)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        scene.addMesh(name: "Quad", mesh: Primitives.quad(size: 2), material: BasicMaterial(color: Vector3(0.8, 0.2, 0.1)))

        let snapshot = SceneRenderSnapshot.make(scene: scene, camera: camera)
        let accelerationStructure = RenderAccelerationStructure(snapshot: snapshot)

        XCTAssertEqual(accelerationStructure.triangles.count, 2)
        XCTAssertFalse(accelerationStructure.nodes.isEmpty)
        XCTAssertNotNil(accelerationStructure.rootNodeIndex)
    }

    @MainActor
    func testIntersectsNearestTriangleAndReturnsMaterial() throws {
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 5), lookAt: Vector3(0, 0, 0), fov: 90, far: 20)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        scene.addMesh(name: "Near", mesh: Primitives.quad(size: 2), material: BasicMaterial(color: Vector3(1, 0, 0)), position: Vector3(0, 0, 0))
        scene.addMesh(name: "Far", mesh: Primitives.quad(size: 2), material: BasicMaterial(color: Vector3(0, 1, 0)), position: Vector3(0, 0, -2))

        let snapshot = SceneRenderSnapshot.make(scene: scene, camera: camera)
        let accelerationStructure = RenderAccelerationStructure(snapshot: snapshot)
        let hit = try XCTUnwrap(accelerationStructure.intersect(Ray(origin: Vector3(0, 0, 5), direction: Vector3(0, 0, -1))))

        XCTAssertEqual(hit.distance, 5, accuracy: 0.0001)
        guard case .basic(let material) = hit.material else {
            return XCTFail("Expected basic material")
        }
        XCTAssertEqual(material.surface.baseColor, Vector3(1, 0, 0))
    }

    @MainActor
    func testFirstHitPreviewRendererProducesVisibleHitPixels() throws {
        let scene = Scene(environment: SceneEnvironment(background: .color(Vector3(0, 0, 0), colorEncoding: .linear)))
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 5), lookAt: Vector3(0, 0, 0), fov: 60, far: 20)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        scene.addLight(type: .directional, color: Vector3(1, 1, 1), intensity: 1, rotation: Vector3(-0.4, 0, 0))
        scene.addMesh(name: "Cube", mesh: Primitives.cube(size: 2), material: BasicMaterial(color: Vector3(1, 0, 0)))

        let snapshot = SceneRenderSnapshot.make(scene: scene, camera: camera)
        let image = FirstHitPreviewRenderer(maximumDimension: 64).render(snapshot: snapshot, requestedWidth: 64, requestedHeight: 64)
        let center = ((image.height / 2) * image.width + (image.width / 2)) * 4

        XCTAssertEqual(image.width, 64)
        XCTAssertEqual(image.height, 64)
        XCTAssertGreaterThan(image.rgba8Pixels[center], image.rgba8Pixels[center + 1])
        XCTAssertGreaterThan(image.rgba8Pixels[center], image.rgba8Pixels[center + 2])
    }

    @MainActor
    func testFirstHitPreviewRendererDownscalesLargeRequests() throws {
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 5), lookAt: Vector3(0, 0, 0), fov: 60, far: 20)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        let snapshot = SceneRenderSnapshot.make(scene: scene, camera: camera)

        let image = FirstHitPreviewRenderer(maximumDimension: 100).render(snapshot: snapshot, requestedWidth: 400, requestedHeight: 200)

        XCTAssertEqual(image.width, 100)
        XCTAssertEqual(image.height, 50)
    }

    @MainActor
    func testFirstProgressivePreviewSampleMatchesSingleFirstHitRender() throws {
        let scene = Scene(environment: SceneEnvironment(background: .color(Vector3(0, 0, 0), colorEncoding: .linear)))
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 5), lookAt: Vector3(0, 0, 0), fov: 60, far: 20)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        scene.addLight(type: .directional, color: Vector3(1, 1, 1), intensity: 1, rotation: Vector3(-0.4, 0, 0))
        scene.addMesh(name: "Cube", mesh: Primitives.cube(size: 2), material: BasicMaterial(color: Vector3(1, 0, 0)))

        let snapshot = SceneRenderSnapshot.make(scene: scene, camera: camera)
        let accelerationStructure = RenderAccelerationStructure(snapshot: snapshot)
        let renderer = FirstHitPreviewRenderer(maximumDimension: 64)
        let single = renderer.render(
            snapshot: snapshot,
            accelerationStructure: accelerationStructure,
            requestedWidth: 64,
            requestedHeight: 64
        )
        var accumulator = FirstHitPreviewAccumulator()
        let progressive = renderer.renderProgressive(
            snapshot: snapshot,
            accelerationStructure: accelerationStructure,
            requestedWidth: 64,
            requestedHeight: 64,
            accumulator: &accumulator
        )

        XCTAssertEqual(progressive.rgba8Pixels, single.rgba8Pixels)
        XCTAssertEqual(accumulator.width, 64)
        XCTAssertEqual(accumulator.height, 64)
        XCTAssertEqual(accumulator.sampleCount, 1)
    }

    @MainActor
    func testProgressivePreviewAccumulatesSamplesAndResetsOnSizeChange() throws {
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 5), lookAt: Vector3(0, 0, 0), fov: 60, far: 20)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        let snapshot = SceneRenderSnapshot.make(scene: scene, camera: camera)
        let accelerationStructure = RenderAccelerationStructure(snapshot: snapshot)
        let renderer = FirstHitPreviewRenderer(maximumDimension: 128)
        var accumulator = FirstHitPreviewAccumulator()

        _ = renderer.renderProgressive(
            snapshot: snapshot,
            accelerationStructure: accelerationStructure,
            requestedWidth: 80,
            requestedHeight: 40,
            accumulator: &accumulator
        )
        _ = renderer.renderProgressive(
            snapshot: snapshot,
            accelerationStructure: accelerationStructure,
            requestedWidth: 80,
            requestedHeight: 40,
            accumulator: &accumulator
        )
        XCTAssertEqual(accumulator.sampleCount, 2)

        _ = renderer.renderProgressive(
            snapshot: snapshot,
            accelerationStructure: accelerationStructure,
            requestedWidth: 64,
            requestedHeight: 64,
            accumulator: &accumulator
        )
        XCTAssertEqual(accumulator.width, 64)
        XCTAssertEqual(accumulator.height, 64)
        XCTAssertEqual(accumulator.sampleCount, 1)
    }

    @MainActor
    func testFirstHitPreviewRendererUsesDirectionalShadowVisibility() throws {
        let litPixel = try centerFloorPixel(blockerEnabled: false)
        let shadowedPixel = try centerFloorPixel(blockerEnabled: true)

        XCTAssertGreaterThan(litPixel.red, shadowedPixel.red)
        XCTAssertGreaterThan(litPixel.green, shadowedPixel.green)
        XCTAssertGreaterThan(litPixel.blue, shadowedPixel.blue)
    }

    @MainActor
    func testProgressivePreviewSoftensDirectionalShadowEdge() throws {
        let renderer = FirstHitPreviewRenderer(maximumDimension: 64, directionalLightAngularRadiusRadians: 0.25)
        let litPixel = try centerFloorPixel(blockerEnabled: false, renderer: renderer, progressiveSamples: 32)
        let fullShadowPixel = try centerFloorPixel(
            blockerEnabled: true,
            renderer: FirstHitPreviewRenderer(maximumDimension: 64, directionalLightAngularRadiusRadians: 0),
            progressiveSamples: 32
        )
        let softEdgePixel = try centerFloorPixel(
            blockerEnabled: true,
            renderer: renderer,
            progressiveSamples: 32,
            blockerPosition: Vector3(0.68, 0.35, 0)
        )

        XCTAssertGreaterThan(
            Int(softEdgePixel.red),
            Int(fullShadowPixel.red) + 5,
            "Expected soft shadow edge to be brighter than the fully blocked hard shadow"
        )
        XCTAssertLessThan(
            Int(softEdgePixel.red),
            Int(litPixel.red) - 5,
            "Expected soft shadow edge to stay darker than an unblocked floor sample"
        )
    }

    @MainActor
    func testFirstHitPreviewRendererRespondsToDirectionalLightIntensity() throws {
        let dimPixel = try centerFloorPixel(
            blockerEnabled: false,
            ambientLight: .zero,
            directionalLightIntensity: 0.2
        )
        let brightPixel = try centerFloorPixel(
            blockerEnabled: false,
            ambientLight: .zero,
            directionalLightIntensity: 1.4
        )

        XCTAssertGreaterThan(brightPixel.red, dimPixel.red)
        XCTAssertGreaterThan(brightPixel.green, dimPixel.green)
        XCTAssertGreaterThan(brightPixel.blue, dimPixel.blue)
    }

    @MainActor
    func testFirstHitPreviewRendererUsesPointLightContribution() throws {
        let darkPixel = try localLightFloorPixel(type: .point, intensity: 0)
        let litPixel = try localLightFloorPixel(type: .point, intensity: 4)

        XCTAssertGreaterThan(Int(litPixel.red), Int(darkPixel.red) + 20)
        XCTAssertGreaterThan(Int(litPixel.green), Int(darkPixel.green) + 20)
        XCTAssertGreaterThan(Int(litPixel.blue), Int(darkPixel.blue) + 20)
    }

    @MainActor
    func testFirstHitPreviewRendererUsesPointLightShadowVisibility() throws {
        let litPixel = try localLightFloorPixel(
            type: .point,
            position: Vector3(1.5, 2, 0),
            intensity: 5,
            castsShadows: true
        )
        let shadowedPixel = try localLightFloorPixel(
            type: .point,
            position: Vector3(1.5, 2, 0),
            intensity: 5,
            castsShadows: true,
            blockerPosition: Vector3(0.75, 1, 0)
        )

        XCTAssertGreaterThan(Int(litPixel.red), Int(shadowedPixel.red) + 20)
        XCTAssertGreaterThan(Int(litPixel.green), Int(shadowedPixel.green) + 20)
        XCTAssertGreaterThan(Int(litPixel.blue), Int(shadowedPixel.blue) + 20)
    }

    @MainActor
    func testFirstHitPreviewRendererUsesSpotLightConeFalloff() throws {
        let insideConePixel = try localLightFloorPixel(
            type: .spot,
            position: Vector3(0, 2, 0),
            target: .zero,
            intensity: 5,
            innerConeAngle: 20 * .pi / 180,
            outerConeAngle: 30 * .pi / 180
        )
        let outsideConePixel = try localLightFloorPixel(
            type: .spot,
            position: Vector3(0, 2, 0),
            target: Vector3(2, 2, 0),
            intensity: 5,
            innerConeAngle: 20 * .pi / 180,
            outerConeAngle: 30 * .pi / 180
        )

        XCTAssertGreaterThan(Int(insideConePixel.red), Int(outsideConePixel.red) + 20)
        XCTAssertGreaterThan(Int(insideConePixel.green), Int(outsideConePixel.green) + 20)
        XCTAssertGreaterThan(Int(insideConePixel.blue), Int(outsideConePixel.blue) + 20)
    }

    @MainActor
    func testFirstHitPreviewRendererUsesAmbientLightColor() throws {
        let pixel = try centerFloorPixel(
            blockerEnabled: false,
            ambientLight: Vector3(0.8, 0.1, 0.1),
            directionalLightIntensity: 0
        )

        XCTAssertGreaterThan(pixel.red, pixel.green)
        XCTAssertGreaterThan(pixel.red, pixel.blue)
    }

    @MainActor
    func testProgressivePreviewAddsDiffuseIndirectColorBleed() throws {
        let directOnly = try indirectBounceFloorPixel(indirectIntensity: 0)
        let indirect = try indirectBounceFloorPixel(indirectIntensity: 1.5)

        XCTAssertLessThanOrEqual(abs(Int(directOnly.red) - Int(directOnly.green)), 1)
        XCTAssertGreaterThan(
            Int(indirect.red),
            Int(directOnly.red) + 5,
            "Expected a red secondary bounce from the nearby wall to brighten the floor"
        )
        XCTAssertGreaterThan(
            Int(indirect.red) - Int(indirect.green),
            Int(directOnly.red) - Int(directOnly.green) + 5,
            "Expected indirect bounce to add red-biased color bleed, not only brightness"
        )
    }

    @MainActor
    func testFirstHitPreviewRendererClampsNegativeIndirectDiffuseBounceIntensity() throws {
        let disabled = try indirectBounceFloorPixel(indirectIntensity: 0)
        let negative = try indirectBounceFloorPixel(indirectIntensity: -1)

        XCTAssertEqual(negative.red, disabled.red)
        XCTAssertEqual(negative.green, disabled.green)
        XCTAssertEqual(negative.blue, disabled.blue)
    }

    @MainActor
    private func localLightFloorPixel(
        type: LightType,
        position: Vector3 = Vector3(0, 2, 0),
        target: Vector3 = .zero,
        intensity: Float,
        range: Float = 5,
        castsShadows: Bool = false,
        blockerPosition: Vector3? = nil,
        innerConeAngle: Float = LightComponent.defaultInnerConeAngle,
        outerConeAngle: Float = LightComponent.defaultOuterConeAngle
    ) throws -> (red: UInt8, green: UInt8, blue: UInt8) {
        let scene = Scene(environment: SceneEnvironment(
            background: .color(Vector3(0, 0, 0), colorEncoding: .linear),
            ambientLight: .zero
        ))
        let cameraNode = scene.addCamera(position: Vector3(0, 3, 4), lookAt: .zero, fov: 45, far: 20)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        let lightNode = scene.addLight(
            type: type,
            intensity: intensity,
            range: range,
            castsShadows: castsShadows,
            innerConeAngle: innerConeAngle,
            outerConeAngle: outerConeAngle,
            position: position
        )
        lightNode.lookAt(target: target)

        scene.addMesh(
            name: "Floor",
            mesh: Primitives.plane(width: 4, depth: 4),
            material: BasicMaterial(color: Vector3(0.8, 0.8, 0.8))
        )
        if let blockerPosition {
            scene.addMesh(
                name: "Blocker",
                mesh: Primitives.cube(size: 0.35),
                material: BasicMaterial(color: Vector3(0.2, 0.2, 0.2)),
                position: blockerPosition
            )
        }

        let snapshot = SceneRenderSnapshot.make(scene: scene, camera: camera)
        let image = FirstHitPreviewRenderer(maximumDimension: 64).render(snapshot: snapshot, requestedWidth: 64, requestedHeight: 64)
        let center = ((image.height / 2) * image.width + (image.width / 2)) * 4
        return (
            red: image.rgba8Pixels[center],
            green: image.rgba8Pixels[center + 1],
            blue: image.rgba8Pixels[center + 2]
        )
    }

    @MainActor
    private func indirectBounceFloorPixel(
        indirectIntensity: Float,
        progressiveSamples: Int = 48
    ) throws -> (red: UInt8, green: UInt8, blue: UInt8) {
        let scene = Scene(environment: SceneEnvironment(
            background: .color(Vector3(0, 0, 0), colorEncoding: .linear),
            ambientLight: .zero
        ))
        let cameraNode = scene.addCamera(position: Vector3(0, 3, 4), lookAt: .zero, fov: 45, far: 20)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        scene.addLight(
            type: .point,
            color: Vector3(1, 1, 1),
            intensity: 2.5,
            range: 5,
            position: Vector3(-1.5, 2, 0.3)
        )
        scene.addMesh(
            name: "Floor",
            mesh: Primitives.plane(width: 4, depth: 4),
            material: BasicMaterial(color: Vector3(0.55, 0.55, 0.55))
        )
        scene.addMesh(
            name: "Red Bounce Wall",
            mesh: Primitives.cube(size: 1),
            material: BasicMaterial(color: Vector3(1, 0, 0)),
            position: Vector3(0.9, 1, 0),
            scale: Vector3(0.05, 2, 4)
        )

        let snapshot = SceneRenderSnapshot.make(scene: scene, camera: camera)
        let accelerationStructure = RenderAccelerationStructure(snapshot: snapshot)
        let renderer = FirstHitPreviewRenderer(
            maximumDimension: 64,
            directionalLightAngularRadiusRadians: 0,
            indirectDiffuseBounceIntensity: indirectIntensity
        )
        var accumulator = FirstHitPreviewAccumulator()
        var image: RenderedImage?
        for _ in 0..<progressiveSamples {
            image = renderer.renderProgressive(
                snapshot: snapshot,
                accelerationStructure: accelerationStructure,
                requestedWidth: 64,
                requestedHeight: 64,
                accumulator: &accumulator
            )
        }

        let resolved = try XCTUnwrap(image)
        let center = ((resolved.height / 2) * resolved.width + (resolved.width / 2)) * 4
        return (
            red: resolved.rgba8Pixels[center],
            green: resolved.rgba8Pixels[center + 1],
            blue: resolved.rgba8Pixels[center + 2]
        )
    }

    @MainActor
    private func centerFloorPixel(
        blockerEnabled: Bool,
        ambientLight: Vector3 = Vector3(0, 0, 0),
        directionalLightIntensity: Float = 1,
        directionalLightColor: Vector3 = Vector3(1, 1, 1),
        renderer: FirstHitPreviewRenderer = FirstHitPreviewRenderer(maximumDimension: 64),
        progressiveSamples: Int = 1,
        blockerPosition: Vector3 = Vector3(0.45, 0.35, 0)
    ) throws -> (red: UInt8, green: UInt8, blue: UInt8) {
        let scene = Scene(environment: SceneEnvironment(
            background: .color(Vector3(0, 0, 0), colorEncoding: .linear),
            ambientLight: ambientLight
        ))
        let cameraNode = scene.addCamera(position: Vector3(0, 3, 4), lookAt: Vector3(0, 0, 0), fov: 45, far: 20)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        let lightNode = scene.addLight(
            type: .directional,
            color: directionalLightColor,
            intensity: directionalLightIntensity,
            castsShadows: true
        )
        lightNode.lookAt(target: Vector3(-1, -1, 0))

        scene.addMesh(
            name: "Floor",
            mesh: Primitives.plane(width: 4, depth: 4),
            material: BasicMaterial(color: Vector3(0.8, 0.8, 0.8))
        )
        if blockerEnabled {
            scene.addMesh(
                name: "Blocker",
                mesh: Primitives.cube(size: 0.5),
                material: BasicMaterial(color: Vector3(0.2, 0.2, 0.2)),
                position: blockerPosition
            )
        }

        let snapshot = SceneRenderSnapshot.make(scene: scene, camera: camera)
        let accelerationStructure = RenderAccelerationStructure(snapshot: snapshot)
        let image: RenderedImage
        if progressiveSamples <= 1 {
            image = renderer.render(
                snapshot: snapshot,
                accelerationStructure: accelerationStructure,
                requestedWidth: 64,
                requestedHeight: 64
            )
        } else {
            var accumulator = FirstHitPreviewAccumulator()
            var progressiveImage: RenderedImage?
            for _ in 0..<progressiveSamples {
                progressiveImage = renderer.renderProgressive(
                    snapshot: snapshot,
                    accelerationStructure: accelerationStructure,
                    requestedWidth: 64,
                    requestedHeight: 64,
                    accumulator: &accumulator
                )
            }
            image = try XCTUnwrap(progressiveImage)
        }
        let center = ((image.height / 2) * image.width + (image.width / 2)) * 4
        return (
            red: image.rgba8Pixels[center],
            green: image.rgba8Pixels[center + 1],
            blue: image.rgba8Pixels[center + 2]
        )
    }
}

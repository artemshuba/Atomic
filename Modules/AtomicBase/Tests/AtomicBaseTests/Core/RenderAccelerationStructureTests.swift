import CoreGraphics
import ImageIO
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
    func testReusableTraversalScratchMatchesConvenienceIntersect() throws {
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 5), lookAt: Vector3(0, 0, 0), fov: 90, far: 20)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        scene.addMesh(name: "Near", mesh: Primitives.quad(size: 2), material: BasicMaterial(color: Vector3(1, 0, 0)), position: Vector3(0, 0, 0))
        scene.addMesh(name: "Far", mesh: Primitives.quad(size: 2), material: BasicMaterial(color: Vector3(0, 1, 0)), position: Vector3(0, 0, -2))

        let snapshot = SceneRenderSnapshot.make(scene: scene, camera: camera)
        let accelerationStructure = RenderAccelerationStructure(snapshot: snapshot)
        var scratch = RenderAccelerationTraversalScratch(reservedCapacity: 1)
        let hitRay = Ray(origin: Vector3(0, 0, 5), direction: Vector3(0, 0, -1))
        let missRay = Ray(origin: Vector3(4, 4, 5), direction: Vector3(0, 0, -1))

        XCTAssertEqual(
            accelerationStructure.intersect(hitRay),
            accelerationStructure.intersect(hitRay, scratch: &scratch)
        )
        XCTAssertEqual(
            accelerationStructure.intersect(missRay),
            accelerationStructure.intersect(missRay, scratch: &scratch)
        )
    }

    func testCPUPreviewBVHTraversalUsesReusableScratchStorage() throws {
        let renderingSourcesURL = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent("Sources/Rendering")
        let accelerationSource = try String(
            contentsOf: renderingSourcesURL.appendingPathComponent("RenderAccelerationStructure.swift"),
            encoding: .utf8
        )
        let previewSource = try String(
            contentsOf: renderingSourcesURL.appendingPathComponent("FirstHitPreviewRenderer.swift"),
            encoding: .utf8
        )

        XCTAssertFalse(accelerationSource.contains("var stack = [rootNodeIndex]"))
        XCTAssertTrue(accelerationSource.contains("stack.removeAll(keepingCapacity: true)"))
        XCTAssertTrue(accelerationSource.contains("scratch.stack.popLast()"))
        XCTAssertTrue(previewSource.contains("RenderAccelerationTraversalScratch()"))
        XCTAssertFalse(previewSource.contains("accelerationStructure.intersect(ray)"))
        XCTAssertFalse(previewSource.contains("accelerationStructure.intersect(bounceRay, tMin: rayBias)"))
        XCTAssertFalse(previewSource.contains("accelerationStructure.intersect(reflectionRay, tMin: rayBias)"))
        XCTAssertFalse(previewSource.contains("accelerationStructure.intersect(ray, tMin: shadowBias, tMax: tMax)"))
    }

    func testCPUPreviewDirectLightingUsesPBRDiffuseBRDFSourceGuard() throws {
        let sourceURL = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent("Sources/Rendering/FirstHitPreviewRenderer.swift")
        let source = try String(contentsOf: sourceURL, encoding: .utf8)

        XCTAssertTrue(source.contains("fresnelSchlick(cosTheta: hDotV, f0: f0)"))
        XCTAssertTrue(source.contains("componentMultiply(diffuseWeight, material.baseColor) / Float.pi"))
    }

    @MainActor
    func testFirstHitPreviewRendererClampsFirefliesBeforeDisplay() throws {
        let scene = Scene(environment: SceneEnvironment(
            background: .color(Vector3(100, 100, 100), colorEncoding: .linear)
        ))
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 5), lookAt: Vector3(0, 0, 0), fov: 60, far: 20)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        let snapshot = SceneRenderSnapshot.make(scene: scene, camera: camera)
        let accelerationStructure = RenderAccelerationStructure(snapshot: snapshot)

        let frame = FirstHitPreviewRenderer(maximumDimension: 32).renderFrame(
            snapshot: snapshot,
            accelerationStructure: accelerationStructure,
            requestedWidth: 32,
            requestedHeight: 32,
            exposure: -5,
            toneMappingMode: .none
        )
        let center = ((frame.image.height / 2) * frame.image.width + (frame.image.width / 2)) * 4

        XCTAssertGreaterThan(frame.image.rgba8Pixels[center], 200)
        XCTAssertLessThan(frame.image.rgba8Pixels[center], 245)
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
    func testFirstHitPreviewRendererPublishesHitAttributes() throws {
        let scene = Scene(environment: SceneEnvironment(background: .color(Vector3(0, 0, 0), colorEncoding: .linear)))
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 5), lookAt: Vector3(0, 0, 0), fov: 60, far: 20)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        scene.addLight(type: .directional, color: Vector3(1, 1, 1), intensity: 1, rotation: Vector3(-0.4, 0, 0))
        scene.addMesh(name: "Cube", mesh: Primitives.cube(size: 2), material: BasicMaterial(color: Vector3(1, 0, 0)))

        let snapshot = SceneRenderSnapshot.make(scene: scene, camera: camera)
        let frame = FirstHitPreviewRenderer(maximumDimension: 64).renderFrame(
            snapshot: snapshot,
            accelerationStructure: RenderAccelerationStructure(snapshot: snapshot),
            requestedWidth: 64,
            requestedHeight: 64
        )
        let centerIndex = (frame.image.height / 2) * frame.image.width + (frame.image.width / 2)
        let centerAttributes = frame.attributes[centerIndex]

        XCTAssertEqual(frame.attributes.count, frame.image.width * frame.image.height)
        XCTAssertGreaterThan(centerAttributes.hitDistance, 0)
        XCTAssertGreaterThan(centerAttributes.normal.length(), 0.9)
        XCTAssertLessThan(centerAttributes.normal.length(), 1.1)
    }

    @MainActor
    func testCPUTextureSamplerUsesBilinearFiltering() throws {
        let textureURL = try makeHorizontalTexture(left: 0, right: 255)
        let scene = Scene(environment: SceneEnvironment(background: .color(Vector3(0, 0, 0), colorEncoding: .linear)))
        let cameraNode = scene.addCamera(position: Vector3(0, 3, 4), lookAt: .zero, fov: 45, far: 20)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        scene.addMesh(
            name: "Textured Floor",
            mesh: Primitives.plane(width: 4, depth: 4),
            material: TextureMaterial(diffuse: .file(textureURL, colorEncoding: .linear))
        )
        let snapshot = SceneRenderSnapshot.make(scene: scene, camera: camera)
        let sampler = CPUTextureSampler(snapshot: snapshot)
        let sample = try XCTUnwrap(sampler.sample(reference: .file(textureURL, colorEncoding: .linear), uv: Vector2(0.5, 0.5)))

        XCTAssertEqual(sample.x, 0.5, accuracy: 0.02)
        XCTAssertEqual(sample.y, 0.5, accuracy: 0.02)
        XCTAssertEqual(sample.z, 0.5, accuracy: 0.02)
    }

    @MainActor
    func testCPUTextureSamplerSamplesGeneratedTextureAsset() throws {
        let textureAsset = TextureAsset.rgba8Unorm(
            width: 2,
            height: 1,
            bytes: [
                0, 0, 0, 255,
                255, 255, 255, 255
            ]
        )
        let reference = TextureReference.generated(textureAsset, colorEncoding: .linear)
        let scene = Scene(environment: SceneEnvironment(background: .color(Vector3(0, 0, 0), colorEncoding: .linear)))
        let cameraNode = scene.addCamera(position: Vector3(0, 3, 4), lookAt: .zero, fov: 45, far: 20)
        _ = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        scene.addMesh(
            name: "Generated Texture Floor",
            mesh: Primitives.plane(width: 4, depth: 4),
            material: TextureMaterial(diffuse: reference)
        )
        let snapshot = SceneRenderSnapshot.make(scene: scene, camera: try XCTUnwrap(cameraNode.getComponent(CameraComponent.self)))
        let sampler = CPUTextureSampler(snapshot: snapshot)
        let sample = try XCTUnwrap(sampler.sample(reference: reference, uv: Vector2(0.5, 0.5)))

        XCTAssertEqual(sample.x, 0.5, accuracy: 0.02)
        XCTAssertEqual(sample.y, 0.5, accuracy: 0.02)
        XCTAssertEqual(sample.z, 0.5, accuracy: 0.02)
    }

    @MainActor
    func testFirstHitPreviewRendererSamplesDiffuseTexture() throws {
        let textureURL = try makeSolidTexture(red: 32, green: 220, blue: 48)
        let scene = Scene(environment: SceneEnvironment(background: .color(Vector3(0, 0, 0), colorEncoding: .linear)))
        let cameraNode = scene.addCamera(position: Vector3(0, 3, 4), lookAt: .zero, fov: 45, far: 20)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        scene.addMesh(
            name: "Textured Floor",
            mesh: Primitives.plane(width: 4, depth: 4),
            material: TextureMaterial(
                color: Vector3(0.5, 0.2, 0.1),
                diffuse: .file(textureURL, colorEncoding: .sRGB),
                lightingEnabled: false
            )
        )

        let snapshot = SceneRenderSnapshot.make(scene: scene, camera: camera)
        let image = FirstHitPreviewRenderer(maximumDimension: 64).render(snapshot: snapshot, requestedWidth: 64, requestedHeight: 64)
        let pixel = centerPixel(in: image)

        XCTAssertGreaterThan(pixel.green, pixel.red)
        XCTAssertGreaterThan(pixel.green, pixel.blue)
    }

    @MainActor
    func testFirstHitPreviewRendererSamplesAmbientOcclusionTexture() throws {
        let occludedTextureURL = try makeSolidTexture(red: 0, green: 0, blue: 0)
        let unoccluded = try ambientOnlyFloorPixel(material: TextureMaterial(
            color: Vector3(1, 1, 1),
            colorEncoding: .linear
        ))
        let occluded = try ambientOnlyFloorPixel(material: TextureMaterial(
            color: Vector3(1, 1, 1),
            colorEncoding: .linear,
            ambientOcclusionTexture: .file(occludedTextureURL, colorEncoding: .linear),
            textureFactors: MaterialTextureFactors(ambientOcclusionStrength: 1)
        ))

        XCTAssertGreaterThan(Int(unoccluded.red), Int(occluded.red) + 80)
        XCTAssertGreaterThan(Int(unoccluded.green), Int(occluded.green) + 80)
        XCTAssertGreaterThan(Int(unoccluded.blue), Int(occluded.blue) + 80)
    }

    @MainActor
    func testFirstHitPreviewRendererSamplesNormalTexture() throws {
        let sideFacingNormalURL = try makeSolidTexture(red: 255, green: 128, blue: 128)
        let flat = try sideLitFloorPixel(material: TextureMaterial(
            color: Vector3(1, 1, 1),
            colorEncoding: .linear
        ))
        let normalMapped = try sideLitFloorPixel(material: TextureMaterial(
            color: Vector3(1, 1, 1),
            colorEncoding: .linear,
            normal: .file(sideFacingNormalURL, colorEncoding: .linear)
        ))

        XCTAssertGreaterThan(Int(normalMapped.red), Int(flat.red) + 80)
        XCTAssertGreaterThan(Int(normalMapped.green), Int(flat.green) + 80)
        XCTAssertGreaterThan(Int(normalMapped.blue), Int(flat.blue) + 80)
    }

    @MainActor
    func testFirstHitPreviewRendererUsesDisplacementTextureAsBumpFallback() throws {
        let sideFacingHeightURL = try makeLeftHighRightLowHeightTexture()
        let flat = try sideLitFloorPixel(material: TextureMaterial(
            color: Vector3(1, 1, 1),
            colorEncoding: .linear
        ))
        let bumped = try sideLitFloorPixel(material: TextureMaterial(
            color: Vector3(1, 1, 1),
            colorEncoding: .linear,
            displacementTexture: .file(sideFacingHeightURL, colorEncoding: .linear),
            textureFactors: MaterialTextureFactors(displacementScale: 0.1)
        ))

        XCTAssertGreaterThan(Int(bumped.red), Int(flat.red) + 80)
        XCTAssertGreaterThan(Int(bumped.green), Int(flat.green) + 80)
        XCTAssertGreaterThan(Int(bumped.blue), Int(flat.blue) + 80)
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
    func testProgressivePreviewCancellationDoesNotAdvanceAccumulator() throws {
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 5), lookAt: Vector3(0, 0, 0), fov: 60, far: 20)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        scene.addMesh(name: "Cube", mesh: Primitives.cube(size: 2), material: BasicMaterial(color: Vector3(1, 0, 0)))

        let snapshot = SceneRenderSnapshot.make(scene: scene, camera: camera)
        let accelerationStructure = RenderAccelerationStructure(snapshot: snapshot)
        let renderer = FirstHitPreviewRenderer(maximumDimension: 64)
        var accumulator = FirstHitPreviewAccumulator()

        let image = renderer.renderProgressive(
            snapshot: snapshot,
            accelerationStructure: accelerationStructure,
            requestedWidth: 64,
            requestedHeight: 64,
            accumulator: &accumulator,
            shouldCancel: { true }
        )

        XCTAssertNil(image)
        XCTAssertEqual(accumulator.sampleCount, 0)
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
    func testFirstHitPreviewRendererUsesSpecularRoughness() throws {
        let glossy = try specularFloorPixel(roughness: 0.25, specularStrength: 1)
        let rough = try specularFloorPixel(roughness: 1, specularStrength: 1)

        XCTAssertGreaterThan(
            Int(glossy.red),
            Int(rough.red) + 40,
            "Expected a low-roughness surface to show a stronger direct specular highlight"
        )
        XCTAssertEqual(glossy.red, glossy.green, accuracy: 1)
        XCTAssertEqual(glossy.red, glossy.blue, accuracy: 1)
    }

    @MainActor
    func testFirstHitPreviewRendererTintsMetallicSpecularWithBaseColor() throws {
        let dielectric = try specularFloorPixel(
            roughness: 0.25,
            specularStrength: 1,
            color: Vector3(1, 0, 0),
            metallic: 0,
            sample: .center
        )
        let metal = try specularFloorPixel(
            roughness: 0.25,
            specularStrength: 1,
            color: Vector3(1, 0, 0),
            metallic: 1,
            sample: .center
        )

        XCTAssertGreaterThan(
            Int(dielectric.green),
            Int(metal.green) + 20,
            "Expected dielectric red material to keep a white specular component"
        )
        XCTAssertGreaterThan(
            Int(metal.red),
            Int(metal.green) + 40,
            "Expected metallic red material to tint specular reflection by base color"
        )
    }

    @MainActor
    func testFirstHitPreviewRendererUsesSpecularStrength() throws {
        let disabled = try specularFloorPixel(roughness: 0.06, specularStrength: 0)
        let enabled = try specularFloorPixel(roughness: 0.06, specularStrength: 1)

        XCTAssertGreaterThan(
            Int(enabled.red),
            Int(disabled.red) + 40,
            "Expected specularStrength to scale the direct specular highlight"
        )
        XCTAssertLessThanOrEqual(disabled.red, 1)
        XCTAssertLessThanOrEqual(disabled.green, 1)
        XCTAssertLessThanOrEqual(disabled.blue, 1)
    }

    @MainActor
    func testFirstHitPreviewRendererUsesClearcoatSpecularLobe() throws {
        let uncoated = try specularFloorPixel(roughness: 0.8, specularStrength: 0)
        let coated = try specularFloorPixel(
            roughness: 0.8,
            specularStrength: 0,
            clearcoat: 1,
            clearcoatRoughness: 0.06
        )

        XCTAssertGreaterThan(
            Int(coated.red),
            Int(uncoated.red) + 20,
            "Expected clearcoat to add a visible dielectric highlight even when base specular is disabled"
        )
        XCTAssertEqual(coated.red, coated.green, accuracy: 1)
        XCTAssertEqual(coated.red, coated.blue, accuracy: 1)
    }

    @MainActor
    func testFirstHitPreviewRendererUsesSheenSpecularLobe() throws {
        let plain = try specularFloorPixel(roughness: 0.8, specularStrength: 0)
        let sheened = try specularFloorPixel(
            roughness: 0.8,
            specularStrength: 0,
            sheen: 1,
            sheenTint: Vector3(1, 1, 1),
            sheenRoughness: 0.25
        )

        XCTAssertGreaterThan(
            Int(sheened.red),
            Int(plain.red) + 8,
            "Expected sheen to add a visible grazing fabric highlight even when base specular is disabled"
        )
        XCTAssertEqual(sheened.red, sheened.green, accuracy: 1)
        XCTAssertEqual(sheened.red, sheened.blue, accuracy: 1)
    }

    @MainActor
    func testFirstHitPreviewRendererSamplesSpecularTexture() throws {
        let blackSpecularURL = try makeSolidTexture(red: 0, green: 0, blue: 0)
        let whiteSpecularURL = try makeSolidTexture(red: 255, green: 255, blue: 255)
        let disabled = try specularFloorPixel(
            roughness: 0.06,
            specularStrength: 1,
            specularTexture: .file(blackSpecularURL, colorEncoding: .linear)
        )
        let enabled = try specularFloorPixel(
            roughness: 0.06,
            specularStrength: 1,
            specularTexture: .file(whiteSpecularURL, colorEncoding: .linear)
        )

        XCTAssertGreaterThan(
            Int(enabled.red),
            Int(disabled.red) + 40,
            "Expected the specular texture to scale direct specular highlights"
        )
        XCTAssertLessThanOrEqual(disabled.red, 1)
        XCTAssertLessThanOrEqual(disabled.green, 1)
        XCTAssertLessThanOrEqual(disabled.blue, 1)
    }

    func testReflectedSpecularSamplingJittersRoughReflectionsInsideVisibleHemisphere() throws {
        let normal = Vector3(0, 1, 0)
        let mirror = Vector3(0, 1, -1).normalized()
        let firstSample = FirstHitPreviewRenderer.sampledReflectionDirection(
            mirrorDirection: mirror,
            normal: normal,
            roughness: 0.8,
            sampleIndex: 0,
            pixelIndex: 123
        )
        let glossySample = FirstHitPreviewRenderer.sampledReflectionDirection(
            mirrorDirection: mirror,
            normal: normal,
            roughness: 0.8,
            sampleIndex: 7,
            pixelIndex: 123
        )
        let smoothSample = FirstHitPreviewRenderer.sampledReflectionDirection(
            mirrorDirection: mirror,
            normal: normal,
            roughness: SurfaceProperties.minimumRoughness,
            sampleIndex: 7,
            pixelIndex: 123
        )

        XCTAssertEqual(firstSample.x, mirror.x, accuracy: 0.0001)
        XCTAssertEqual(firstSample.y, mirror.y, accuracy: 0.0001)
        XCTAssertEqual(firstSample.z, mirror.z, accuracy: 0.0001)
        XCTAssertEqual(smoothSample.x, mirror.x, accuracy: 0.0001)
        XCTAssertEqual(smoothSample.y, mirror.y, accuracy: 0.0001)
        XCTAssertEqual(smoothSample.z, mirror.z, accuracy: 0.0001)
        XCTAssertEqual(glossySample.length(), 1, accuracy: 0.0001)
        XCTAssertGreaterThan(Vector3.dot(glossySample, normal), 0.0001)
        XCTAssertGreaterThan((glossySample - mirror).length(), 0.01)
    }

    @MainActor
    func testFirstHitPreviewRendererAddsReflectedSpecularBounce() throws {
        let rough = try reflectedSpecularFloorPixel(roughness: 1, specularStrength: 1)
        let glossy = try reflectedSpecularFloorPixel(roughness: 0.04, specularStrength: 1)

        XCTAssertGreaterThan(
            Int(glossy.red),
            Int(rough.red) + 40,
            "Expected the mirror-like floor to reflect the red unlit panel"
        )
        XCTAssertGreaterThan(
            Int(glossy.red),
            Int(glossy.green) + 25,
            "Expected reflected specular to preserve the reflected panel color, not only add brightness"
        )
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
    private func sideLitFloorPixel(material: Material) throws -> (red: UInt8, green: UInt8, blue: UInt8) {
        let scene = Scene(environment: SceneEnvironment(
            background: .color(Vector3(0, 0, 0), colorEncoding: .linear),
            ambientLight: .zero
        ))
        let cameraNode = scene.addCamera(position: Vector3(0, 3, 4), lookAt: .zero, fov: 45, far: 20)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        scene.addLight(
            type: .point,
            color: Vector3(1, 1, 1),
            intensity: 3,
            range: 5,
            position: Vector3(2, 0.05, 0)
        )
        scene.addMesh(name: "Side-lit Floor", mesh: Primitives.plane(width: 4, depth: 4), material: material)

        let snapshot = SceneRenderSnapshot.make(scene: scene, camera: camera)
        let image = FirstHitPreviewRenderer(
            maximumDimension: 64,
            directionalLightAngularRadiusRadians: 0,
            indirectDiffuseBounceIntensity: 0
        ).render(snapshot: snapshot, requestedWidth: 64, requestedHeight: 64)
        return centerPixel(in: image)
    }

    @MainActor
    private func ambientOnlyFloorPixel(material: Material) throws -> (red: UInt8, green: UInt8, blue: UInt8) {
        let scene = Scene(environment: SceneEnvironment(
            background: .color(Vector3(0, 0, 0), colorEncoding: .linear),
            ambientLight: Vector3(1, 1, 1)
        ))
        let cameraNode = scene.addCamera(position: Vector3(0, 3, 4), lookAt: .zero, fov: 45, far: 20)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        scene.addMesh(name: "Ambient Floor", mesh: Primitives.plane(width: 4, depth: 4), material: material)
        let snapshot = SceneRenderSnapshot.make(scene: scene, camera: camera)
        let image = FirstHitPreviewRenderer(
            maximumDimension: 64,
            directionalLightAngularRadiusRadians: 0,
            indirectDiffuseBounceIntensity: 0
        ).render(snapshot: snapshot, requestedWidth: 64, requestedHeight: 64)
        return centerPixel(in: image)
    }

    private enum SpecularSampleMode {
        case brightest
        case center
    }

    @MainActor
    private func specularFloorPixel(
        roughness: Float,
        specularStrength: Float,
        color: Vector3 = Vector3(0, 0, 0),
        metallic: Float = 0,
        clearcoat: Float = 0,
        clearcoatRoughness: Float = 0.1,
        sheen: Float = 0,
        sheenTint: Vector3 = Vector3(1, 1, 1),
        sheenRoughness: Float = 0.5,
        anisotropy: Float = 0,
        anisotropyRotation: Float = 0,
        specularTexture: TextureReference? = nil,
        sample: SpecularSampleMode = .brightest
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
            intensity: 20,
            range: 10,
            position: Vector3(0, 3, -4)
        )
        scene.addMesh(
            name: "Specular Floor",
            mesh: Primitives.plane(width: 4, depth: 4),
            material: TextureMaterial(
                color: color,
                colorEncoding: .linear,
                specular: specularTexture,
                specularStrength: specularStrength,
                roughness: roughness,
                metallic: metallic,
                clearcoat: clearcoat,
                clearcoatRoughness: clearcoatRoughness,
                sheen: sheen,
                sheenTint: sheenTint,
                sheenRoughness: sheenRoughness,
                anisotropy: anisotropy,
                anisotropyRotation: anisotropyRotation
            )
        )

        let snapshot = SceneRenderSnapshot.make(scene: scene, camera: camera)
        let accelerationStructure = RenderAccelerationStructure(snapshot: snapshot)
        let renderer = FirstHitPreviewRenderer(
            maximumDimension: 64,
            directionalLightAngularRadiusRadians: 0,
            indirectDiffuseBounceIntensity: 0
        )
        let image = renderer.render(
            snapshot: snapshot,
            accelerationStructure: accelerationStructure,
            requestedWidth: 64,
            requestedHeight: 64
        )
        switch sample {
        case .brightest:
            return brightestPixel(in: image, radiusAroundCenter: 8)
        case .center:
            return centerPixel(in: image)
        }
    }

    private func centerPixel(in image: RenderedImage) -> (red: UInt8, green: UInt8, blue: UInt8) {
        let index = ((image.height / 2) * image.width + (image.width / 2)) * 4
        return (
            red: image.rgba8Pixels[index],
            green: image.rgba8Pixels[index + 1],
            blue: image.rgba8Pixels[index + 2]
        )
    }

    private func makeSolidTexture(red: UInt8, green: UInt8, blue: UInt8) throws -> URL {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString, isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let url = directory.appendingPathComponent("solid.png")
        let pixels: [UInt8] = [red, green, blue, 255]
        let provider = try XCTUnwrap(CGDataProvider(data: Data(pixels) as CFData))
        let image = try XCTUnwrap(CGImage(
            width: 1,
            height: 1,
            bitsPerComponent: 8,
            bitsPerPixel: 32,
            bytesPerRow: 4,
            space: CGColorSpace(name: CGColorSpace.sRGB)!,
            bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.premultipliedLast.rawValue | CGImageByteOrderInfo.order32Big.rawValue),
            provider: provider,
            decode: nil,
            shouldInterpolate: false,
            intent: .defaultIntent
        ))
        let destination = try XCTUnwrap(CGImageDestinationCreateWithURL(url as CFURL, "public.png" as CFString, 1, nil))
        CGImageDestinationAddImage(destination, image, nil)
        XCTAssertTrue(CGImageDestinationFinalize(destination))
        return url
    }

    private func makeHorizontalTexture(left: UInt8, right: UInt8) throws -> URL {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString, isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let url = directory.appendingPathComponent("horizontal.png")
        let pixels: [UInt8] = [
            left, left, left, 255,
            right, right, right, 255
        ]
        let provider = try XCTUnwrap(CGDataProvider(data: Data(pixels) as CFData))
        let image = try XCTUnwrap(CGImage(
            width: 2,
            height: 1,
            bitsPerComponent: 8,
            bitsPerPixel: 32,
            bytesPerRow: 8,
            space: CGColorSpace(name: CGColorSpace.sRGB)!,
            bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.premultipliedLast.rawValue | CGImageByteOrderInfo.order32Big.rawValue),
            provider: provider,
            decode: nil,
            shouldInterpolate: false,
            intent: .defaultIntent
        ))
        let destination = try XCTUnwrap(CGImageDestinationCreateWithURL(url as CFURL, "public.png" as CFString, 1, nil))
        CGImageDestinationAddImage(destination, image, nil)
        XCTAssertTrue(CGImageDestinationFinalize(destination))
        return url
    }

    private func makeLeftHighRightLowHeightTexture() throws -> URL {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString, isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let url = directory.appendingPathComponent("height.png")
        var pixels: [UInt8] = []
        for _ in 0..<4 {
            for x in 0..<4 {
                let value: UInt8 = x < 2 ? 255 : 0
                pixels.append(contentsOf: [value, value, value, 255])
            }
        }
        let provider = try XCTUnwrap(CGDataProvider(data: Data(pixels) as CFData))
        let image = try XCTUnwrap(CGImage(
            width: 4,
            height: 4,
            bitsPerComponent: 8,
            bitsPerPixel: 32,
            bytesPerRow: 16,
            space: CGColorSpace(name: CGColorSpace.sRGB)!,
            bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.premultipliedLast.rawValue | CGImageByteOrderInfo.order32Big.rawValue),
            provider: provider,
            decode: nil,
            shouldInterpolate: false,
            intent: .defaultIntent
        ))
        let destination = try XCTUnwrap(CGImageDestinationCreateWithURL(url as CFURL, "public.png" as CFString, 1, nil))
        CGImageDestinationAddImage(destination, image, nil)
        XCTAssertTrue(CGImageDestinationFinalize(destination))
        return url
    }

    private func brightestPixel(
        in image: RenderedImage,
        radiusAroundCenter radius: Int
    ) -> (red: UInt8, green: UInt8, blue: UInt8) {
        let centerX = image.width / 2
        let centerY = image.height / 2
        var best = (red: UInt8(0), green: UInt8(0), blue: UInt8(0))
        var bestLuminance = -1
        for y in max(0, centerY - radius)..<min(image.height, centerY + radius + 1) {
            for x in max(0, centerX - radius)..<min(image.width, centerX + radius + 1) {
                let index = (y * image.width + x) * 4
                let red = image.rgba8Pixels[index]
                let green = image.rgba8Pixels[index + 1]
                let blue = image.rgba8Pixels[index + 2]
                let luminance = Int(red) + Int(green) + Int(blue)
                if luminance > bestLuminance {
                    best = (red: red, green: green, blue: blue)
                    bestLuminance = luminance
                }
            }
        }
        return best
    }

    @MainActor
    private func reflectedSpecularFloorPixel(
        roughness: Float,
        specularStrength: Float
    ) throws -> (red: UInt8, green: UInt8, blue: UInt8) {
        let scene = Scene(environment: SceneEnvironment(
            background: .color(Vector3(0, 0, 0), colorEncoding: .linear),
            ambientLight: .zero
        ))
        let cameraNode = scene.addCamera(position: Vector3(0, 3, 4), lookAt: .zero, fov: 45, far: 20)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        scene.addMesh(
            name: "Reflective Floor",
            mesh: Primitives.plane(width: 4, depth: 4),
            material: BasicMaterial(
                color: Vector3(0, 0, 0),
                colorEncoding: .linear,
                specularStrength: specularStrength,
                roughness: roughness
            )
        )
        scene.addMesh(
            name: "Reflected Red Panel",
            mesh: Primitives.quad(size: 2),
            material: BasicMaterial(
                color: Vector3(1, 0, 0),
                colorEncoding: .linear,
                isEmissive: true,
                lightingEnabled: false
            ),
            position: Vector3(0, 2.25, -3)
        )

        let snapshot = SceneRenderSnapshot.make(scene: scene, camera: camera)
        let accelerationStructure = RenderAccelerationStructure(snapshot: snapshot)
        let renderer = FirstHitPreviewRenderer(
            maximumDimension: 64,
            directionalLightAngularRadiusRadians: 0,
            indirectDiffuseBounceIntensity: 0
        )
        let image = renderer.render(
            snapshot: snapshot,
            accelerationStructure: accelerationStructure,
            requestedWidth: 64,
            requestedHeight: 64
        )
        return centerPixel(in: image)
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

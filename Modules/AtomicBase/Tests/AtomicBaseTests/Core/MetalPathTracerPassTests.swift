import CoreGraphics
import Foundation
import ImageIO
import Metal
import simd
import XCTest
@testable import AtomicBase

#if canImport(MetalFX)
import MetalFX
#endif

final class MetalPathTracerPassTests: XCTestCase {
    @MainActor
    func testPackTrianglesUsesWorldSpaceGeometryAndMaterialProperties() throws {
        let snapshot = try makeSnapshot()

        let triangles = MetalPathTracerPass.packTriangles(from: snapshot)

        XCTAssertEqual(triangles.count, 1)
        let triangle = try XCTUnwrap(triangles.first)
        XCTAssertEqual(triangle.v0, SIMD4<Float>(2, 3, 4, 0))
        XCTAssertEqual(triangle.v1, SIMD4<Float>(3, 3, 4, 0))
        XCTAssertEqual(triangle.v2, SIMD4<Float>(2, 4, 4, 0))
        XCTAssertEqual(triangle.normalAndLighting.x, 0, accuracy: 0.0001)
        XCTAssertEqual(triangle.normalAndLighting.y, 0, accuracy: 0.0001)
        XCTAssertEqual(triangle.normalAndLighting.z, 1, accuracy: 0.0001)
        XCTAssertEqual(triangle.normalAndLighting.w, 0)
        XCTAssertEqual(triangle.baseColorAndRoughness, SIMD4<Float>(0.2, 0.3, 0.4, 0.25))
        XCTAssertEqual(triangle.material, SIMD4<Float>(0.5, 0.7, 0, -1))
        XCTAssertEqual(triangle.clearcoat, SIMD4<Float>(0.6, 0.18, 0, 0))
        XCTAssertEqual(triangle.sheen, SIMD4<Float>(0.9, 0.7, 0.5, 0.35))
        XCTAssertEqual(triangle.anisotropy, SIMD4<Float>(0.65, 1.2, 0.42, 0))
        XCTAssertEqual(triangle.textureSlots, SIMD4<Float>(repeating: -1))
        XCTAssertEqual(triangle.textureSlots2, SIMD4<Float>(repeating: -1))
        XCTAssertEqual(triangle.textureSlots3, SIMD4<Float>(repeating: -1))
        XCTAssertEqual(triangle.textureFactors, SIMD4<Float>(1, 1, 1, 0))
    }

    @MainActor
    func testPackAccelerationStructureBuildsBVHNodesAndOrderedTriangles() throws {
        let snapshot = try makeMultiTriangleSnapshot()

        let acceleration = MetalPathTracerPass.packAccelerationStructure(
            from: snapshot,
            leafTriangleLimit: 1
        )

        XCTAssertEqual(acceleration.triangles.count, 5)
        XCTAssertGreaterThan(acceleration.nodes.count, 1)
        let rootIndex = try XCTUnwrap(acceleration.rootNodeIndex)
        XCTAssertLessThan(Int(rootIndex), acceleration.nodes.count)

        let root = acceleration.nodes[Int(rootIndex)]
        XCTAssertEqual(root.data.w, 0)
        XCTAssertLessThan(root.data.x, UInt32(acceleration.nodes.count))
        XCTAssertLessThan(root.data.y, UInt32(acceleration.nodes.count))

        let leaves = acceleration.nodes.filter { $0.data.w > 0 }
        XCTAssertEqual(leaves.reduce(UInt32(0)) { $0 + $1.data.w }, UInt32(acceleration.triangles.count))
        for leaf in leaves {
            XCTAssertLessThanOrEqual(Int(leaf.data.z + leaf.data.w), acceleration.triangles.count)
            XCTAssertEqual(leaf.data.x, UInt32.max)
            XCTAssertEqual(leaf.data.y, UInt32.max)
        }
    }

    @MainActor
    func testPackAccelerationStructureAssignsDiffuseTextureSlotsAndUVs() throws {
        let textureURL = URL(fileURLWithPath: "/tmp/atomic-preview-texture.png")
        let textureReference = TextureReference.file(textureURL, colorEncoding: .sRGB)
        let scene = Scene(environment: SceneEnvironment(background: .color(Vector3(0, 0, 0), colorEncoding: .linear)))
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 5), lookAt: Vector3(0, 0, 0), fov: 45, far: 20)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        let mesh = Mesh(vertices: [
            Vertex(position: Vector3(0, 0, 0), color: Vector3(1, 1, 1), uv: Vector2(0, 0)),
            Vertex(position: Vector3(1, 0, 0), color: Vector3(1, 1, 1), uv: Vector2(1, 0)),
            Vertex(position: Vector3(0, 1, 0), color: Vector3(1, 1, 1), uv: Vector2(0, 1))
        ])
        scene.addMesh(
            name: "Textured",
            mesh: mesh,
            material: TextureMaterial(
                diffuse: textureReference,
                uvTransform: MaterialUVTransform(offset: Vector2(0.1, 0.2), scale: Vector2(2, 3))
            )
        )

        let acceleration = MetalPathTracerPass.packAccelerationStructure(
            from: SceneRenderSnapshot.make(scene: scene, camera: camera)
        )

        XCTAssertEqual(acceleration.textureReferences, [textureReference])
        let triangle = try XCTUnwrap(acceleration.triangles.first)
        XCTAssertEqual(triangle.material.w, 0)
        XCTAssertEqual(triangle.uv2AndTexture.z, 0)
        XCTAssertEqual(triangle.textureSlots, SIMD4<Float>(0, -1, -1, -1))
        XCTAssertEqual(triangle.textureSlots2, SIMD4<Float>(repeating: -1))
        XCTAssertEqual(triangle.textureSlots3, SIMD4<Float>(repeating: -1))
        XCTAssertEqual(triangle.uv0uv1.x, 0.1, accuracy: 0.0001)
        XCTAssertEqual(triangle.uv0uv1.y, 0.2, accuracy: 0.0001)
        XCTAssertEqual(triangle.uv0uv1.z, 2.1, accuracy: 0.0001)
        XCTAssertEqual(triangle.uv0uv1.w, 0.2, accuracy: 0.0001)
        XCTAssertEqual(triangle.uv2AndTexture.x, 0.1, accuracy: 0.0001)
        XCTAssertEqual(triangle.uv2AndTexture.y, 3.2, accuracy: 0.0001)
    }

    @MainActor
    func testPackAccelerationStructureSupportsLargeDiffuseTextureCounts() throws {
        let textureCount = 81
        let scene = Scene(environment: SceneEnvironment(background: .color(Vector3(0, 0, 0), colorEncoding: .linear)))
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 5), lookAt: Vector3(0, 0, 0), fov: 45, far: 20)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        let mesh = Mesh(vertices: [
            Vertex(position: Vector3(0, 0, 0), color: Vector3(1, 1, 1), uv: Vector2(0, 0)),
            Vertex(position: Vector3(1, 0, 0), color: Vector3(1, 1, 1), uv: Vector2(1, 0)),
            Vertex(position: Vector3(0, 1, 0), color: Vector3(1, 1, 1), uv: Vector2(0, 1))
        ])

        for index in 0..<textureCount {
            let textureReference = TextureReference.file(
                URL(fileURLWithPath: "/tmp/atomic-preview-texture-\(index).png"),
                colorEncoding: .sRGB
            )
            scene.addMesh(
                name: "Textured \(index)",
                mesh: mesh,
                material: TextureMaterial(diffuse: textureReference)
            )
        }

        let acceleration = MetalPathTracerPass.packAccelerationStructure(
            from: SceneRenderSnapshot.make(scene: scene, camera: camera)
        )

        XCTAssertEqual(acceleration.textureReferences.count, textureCount)
        let diffuseSlots = acceleration.triangles.map { Int($0.textureSlots.x) }
        XCTAssertEqual(Set(diffuseSlots).count, textureCount)
        XCTAssertEqual(diffuseSlots.min(), 0)
        XCTAssertEqual(diffuseSlots.max(), textureCount - 1)
        XCTAssertFalse(diffuseSlots.contains(-1))
    }

    @MainActor
    func testPackAccelerationStructureSupportsMoreThanLegacyStaticTextureTable() throws {
        let textureCount = 128
        let scene = Scene(environment: SceneEnvironment(background: .color(Vector3(0, 0, 0), colorEncoding: .linear)))
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 5), lookAt: Vector3(0, 0, 0), fov: 45, far: 20)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        let mesh = Mesh(vertices: [
            Vertex(position: Vector3(0, 0, 0), color: Vector3(1, 1, 1), uv: Vector2(0, 0)),
            Vertex(position: Vector3(1, 0, 0), color: Vector3(1, 1, 1), uv: Vector2(1, 0)),
            Vertex(position: Vector3(0, 1, 0), color: Vector3(1, 1, 1), uv: Vector2(0, 1))
        ])

        for index in 0..<textureCount {
            let textureReference = TextureReference.file(
                URL(fileURLWithPath: "/tmp/atomic-preview-atlas-texture-\(index).png"),
                colorEncoding: .sRGB
            )
            scene.addMesh(
                name: "Atlas Textured \(index)",
                mesh: mesh,
                material: TextureMaterial(diffuse: textureReference)
            )
        }

        let acceleration = MetalPathTracerPass.packAccelerationStructure(
            from: SceneRenderSnapshot.make(scene: scene, camera: camera),
            materialTextureBindingLimit: textureCount
        )

        XCTAssertEqual(acceleration.textureReferences.count, textureCount)
        let diffuseSlots = acceleration.triangles.map { Int($0.textureSlots.x) }
        XCTAssertEqual(Set(diffuseSlots).count, textureCount)
        XCTAssertEqual(diffuseSlots.min(), 0)
        XCTAssertEqual(diffuseSlots.max(), textureCount - 1)
        XCTAssertFalse(diffuseSlots.contains(-1))
    }

    @MainActor
    func testPackAccelerationStructureHonorsMaterialTextureBindingLimit() throws {
        let textureCount = 6
        let textureLimit = 4
        let scene = Scene(environment: SceneEnvironment(background: .color(Vector3(0, 0, 0), colorEncoding: .linear)))
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 5), lookAt: Vector3(0, 0, 0), fov: 45, far: 20)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        let mesh = Mesh(vertices: [
            Vertex(position: Vector3(0, 0, 0), color: Vector3(1, 1, 1), uv: Vector2(0, 0)),
            Vertex(position: Vector3(1, 0, 0), color: Vector3(1, 1, 1), uv: Vector2(1, 0)),
            Vertex(position: Vector3(0, 1, 0), color: Vector3(1, 1, 1), uv: Vector2(0, 1))
        ])

        for index in 0..<textureCount {
            let textureReference = TextureReference.file(
                URL(fileURLWithPath: "/tmp/atomic-preview-limited-texture-\(index).png"),
                colorEncoding: .sRGB
            )
            scene.addMesh(
                name: "Limited Textured \(index)",
                mesh: mesh,
                material: TextureMaterial(diffuse: textureReference)
            )
        }

        let acceleration = MetalPathTracerPass.packAccelerationStructure(
            from: SceneRenderSnapshot.make(scene: scene, camera: camera),
            materialTextureBindingLimit: textureLimit
        )

        XCTAssertEqual(acceleration.textureReferences.count, textureLimit)
        let diffuseSlots = acceleration.triangles.map { Int($0.textureSlots.x) }
        XCTAssertEqual(Array(diffuseSlots.prefix(textureLimit)), Array(0..<textureLimit))
        XCTAssertEqual(Array(diffuseSlots.dropFirst(textureLimit)), Array(repeating: -1, count: textureCount - textureLimit))
    }

    @MainActor
    func testPackAccelerationStructureAssignsDataTextureSlotsAndFactors() throws {
        let diffuse = TextureReference.file(URL(fileURLWithPath: "/tmp/rt-diffuse.png"), colorEncoding: .sRGB)
        let roughness = TextureReference.file(URL(fileURLWithPath: "/tmp/rt-roughness.png"), colorEncoding: .linear)
        let metallic = TextureReference.file(URL(fileURLWithPath: "/tmp/rt-metallic.png"), colorEncoding: .linear)
        let ambientOcclusion = TextureReference.file(URL(fileURLWithPath: "/tmp/rt-ao.png"), colorEncoding: .linear)
        let orm = TextureReference.file(URL(fileURLWithPath: "/tmp/rt-orm.png"), colorEncoding: .linear)
        let specular = TextureReference.file(URL(fileURLWithPath: "/tmp/rt-specular.png"), colorEncoding: .linear)
        let normal = TextureReference.file(URL(fileURLWithPath: "/tmp/rt-normal.png"), colorEncoding: .linear)
        let emission = TextureReference.file(URL(fileURLWithPath: "/tmp/rt-emission.png"), colorEncoding: .linear)
        let displacement = TextureReference.file(URL(fileURLWithPath: "/tmp/rt-height.png"), colorEncoding: .linear)
        let scene = Scene(environment: SceneEnvironment(background: .color(Vector3(0, 0, 0), colorEncoding: .linear)))
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 5), lookAt: Vector3(0, 0, 0), fov: 45, far: 20)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        let mesh = Mesh(vertices: [
            Vertex(position: Vector3(0, 0, 0), color: Vector3(1, 1, 1), uv: Vector2(0, 0)),
            Vertex(position: Vector3(1, 0, 0), color: Vector3(1, 1, 1), uv: Vector2(1, 0)),
            Vertex(position: Vector3(0, 1, 0), color: Vector3(1, 1, 1), uv: Vector2(0, 1))
        ])
        scene.addMesh(
            name: "Textured",
            mesh: mesh,
            material: TextureMaterial(
                diffuse: diffuse,
                specular: specular,
                normal: normal,
                roughnessTexture: roughness,
                metallicTexture: metallic,
                ambientOcclusionTexture: ambientOcclusion,
                occlusionRoughnessMetallicTexture: orm,
                emissionTexture: emission,
                displacementTexture: displacement,
                textureFactors: MaterialTextureFactors(
                    roughness: 0.7,
                    metallic: 0.6,
                    ambientOcclusionStrength: 0.5,
                    displacementScale: 0.04
                )
            )
        )

        let acceleration = MetalPathTracerPass.packAccelerationStructure(
            from: SceneRenderSnapshot.make(scene: scene, camera: camera)
        )

        XCTAssertEqual(acceleration.textureReferences, [
            diffuse,
            roughness,
            metallic,
            ambientOcclusion,
            orm,
            specular,
            normal,
            emission,
            displacement
        ])
        let triangle = try XCTUnwrap(acceleration.triangles.first)
        XCTAssertEqual(triangle.textureSlots, SIMD4<Float>(0, 1, 2, 3))
        XCTAssertEqual(triangle.textureSlots2.x, 4)
        XCTAssertEqual(triangle.textureSlots2.y, 5)
        XCTAssertEqual(triangle.textureSlots2.z, 6)
        XCTAssertEqual(triangle.textureSlots2.w, 8)
        XCTAssertEqual(triangle.textureSlots3, SIMD4<Float>(7, -1, -1, -1))
        XCTAssertEqual(triangle.textureFactors, SIMD4<Float>(0.7, 0.6, 0.5, 0.04))
    }

    @MainActor
    func testPackAccelerationStructureHandlesEmptyScenes() throws {
        let scene = Scene(environment: SceneEnvironment(background: .color(Vector3(0, 0, 0), colorEncoding: .linear)))
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 8), lookAt: Vector3(0, 0, 0), fov: 45, far: 20)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))

        let acceleration = MetalPathTracerPass.packAccelerationStructure(
            from: SceneRenderSnapshot.make(scene: scene, camera: camera)
        )

        XCTAssertTrue(acceleration.triangles.isEmpty)
        XCTAssertTrue(acceleration.nodes.isEmpty)
        XCTAssertNil(acceleration.rootNodeIndex)
    }

    @MainActor
    func testPackLightsClampsToShaderBudgetAndEncodesTypes() {
        let lights = [
            RenderLight(type: .directional, position: .zero, direction: Vector3(0, -1, 0), color: Vector3(1, 0.9, 0.8), intensity: 3, range: 10, castsShadows: true),
            RenderLight(type: .point, position: Vector3(1, 2, 3), direction: Vector3(0, -1, 0), color: Vector3(0.2, 0.3, 0.4), intensity: 5, range: 6, sourceRadius: 0.25),
            RenderLight(type: .spot, position: Vector3(4, 5, 6), direction: Vector3(0, 0, -1), color: Vector3(0.7, 0.8, 0.9), intensity: 2, range: 8, sourceRadius: 0.5, castsShadows: true, volumetricMultiplier: 0.4),
            RenderLight(type: .ambient, position: .zero, direction: Vector3(0, -1, 0), color: .zero, intensity: 0, range: 1),
            RenderLight(type: .point, position: .zero, direction: Vector3(0, -1, 0), color: .zero, intensity: 0, range: 1),
            RenderLight(type: .point, position: .zero, direction: Vector3(0, -1, 0), color: .zero, intensity: 0, range: 1),
            RenderLight(type: .point, position: .zero, direction: Vector3(0, -1, 0), color: .zero, intensity: 0, range: 1),
            RenderLight(type: .point, position: .zero, direction: Vector3(0, -1, 0), color: .zero, intensity: 0, range: 1),
            RenderLight(type: .spot, position: Vector3(9, 9, 9), direction: Vector3(1, 0, 0), color: Vector3(1, 1, 1), intensity: 9, range: 9)
        ]

        let packed = MetalPathTracerPass.packLights(lights)

        XCTAssertEqual(packed.count, MetalRenderer.maxPathTracerAnalyticLights)
        XCTAssertEqual(packed[0].positionAndType.w, 1)
        XCTAssertEqual(packed[0].shadowData.x, 1)
        XCTAssertEqual(packed[1].positionAndType, SIMD4<Float>(1, 2, 3, 0))
        XCTAssertEqual(packed[1].directionAndRange.w, 6)
        XCTAssertEqual(packed[1].shadowData.x, 0)
        XCTAssertEqual(packed[1].shadowData.y, 0.25, accuracy: 0.0001)
        XCTAssertEqual(packed[2].positionAndType, SIMD4<Float>(4, 5, 6, 2))
        XCTAssertEqual(packed[2].colorAndIntensity, SIMD4<Float>(0.7, 0.8, 0.9, 2))
        XCTAssertEqual(packed[2].volumetricData, SIMD4<Float>(1, 0.4, 0, 0))
        XCTAssertEqual(packed[2].shadowData.x, 1)
        XCTAssertEqual(packed[2].shadowData.y, 0.5, accuracy: 0.0001)
        XCTAssertEqual(packed[3].positionAndType.w, 3)
        XCTAssertNotEqual(packed[7].positionAndType, SIMD4<Float>(9, 9, 9, 2))
    }

    @MainActor
    func testMaximumDimensionCanBeUpdatedAndClamped() throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal device unavailable")
        }

        let pass = MetalPathTracerPass(device: device, maximumDimension: 720, frameSlotCount: 2)

        XCTAssertEqual(pass.configuredMaximumDimension, 720)
        pass.setMaximumDimension(1440)
        XCTAssertEqual(pass.configuredMaximumDimension, 1440)
        pass.setMaximumDimension(1)
        XCTAssertEqual(pass.configuredMaximumDimension, 32)
    }

    @MainActor
    func testGPUPathTracerStillImageRendererProducesRGBA8Image() async throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal device unavailable")
        }
        let queue = try XCTUnwrap(device.makeCommandQueue())
        let library = try makeAtomicBaseLibrary(device: device)
        let snapshot = try makePreviewParitySnapshot()
        let renderer = await RenderActor.shared.run {
            MetalPathTracerStillImageRenderer(device: device, queue: queue)
        }
        let __pt29 = await renderer.renderImage(
            snapshot: snapshot,
            backend: .compute,
            targetWidth: 12,
            targetHeight: 8,
            supersampleFactor: 2,
            exposure: 0,
            toneMappingMode: .none,
            qualitySettings: RendererPathTracerSettings(),
            library: library,
            resourceCache: MetalResourceCache(device: device)
        )
        let image = try XCTUnwrap(__pt29)

        XCTAssertEqual(image.width, 12)
        XCTAssertEqual(image.height, 8)
        XCTAssertEqual(image.rgba8Pixels.count, 12 * 8 * 4)
        let center = normalizedPixel(in: image, x: 6, y: 4)
        XCTAssertGreaterThan(center.x + center.y + center.z, 0.05)
        XCTAssertEqual(center.w, 1, accuracy: 0.001)
    }

    @MainActor
    func testGPUPathTracerStillImageRendererUsesMaterialTextureAtlas() async throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal device unavailable")
        }
        let queue = try XCTUnwrap(device.makeCommandQueue())
        let library = try makeAtomicBaseLibrary(device: device)
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("AtomicTextureAtlasStillTests", isDirectory: true)
            .appendingPathComponent(UUID().uuidString, isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let textureURL = directory.appendingPathComponent("red.png")
        try writeRGBA8PNG(
            to: textureURL,
            width: 2,
            height: 2,
            pixels: [
                255, 0, 0, 255, 255, 0, 0, 255,
                255, 0, 0, 255, 255, 0, 0, 255
            ]
        )

        let snapshot = try makeUnlitTexturedSnapshot(
            textureReference: TextureReference.file(textureURL, colorEncoding: .linear)
        )
        let renderer = await RenderActor.shared.run {
            MetalPathTracerStillImageRenderer(device: device, queue: queue)
        }
        let __pt30 = await renderer.renderImage(
            snapshot: snapshot,
            backend: .compute,
            targetWidth: 16,
            targetHeight: 16,
            supersampleFactor: 1,
            exposure: 0,
            toneMappingMode: .none,
            qualitySettings: RendererPathTracerSettings(),
            library: library,
            resourceCache: MetalResourceCache(device: device)
        )
        let image = try XCTUnwrap(__pt30)

        let center = normalizedPixel(in: image, x: 8, y: 8)
        XCTAssertGreaterThan(center.x, 0.75)
        XCTAssertLessThan(center.y, 0.08)
        XCTAssertLessThan(center.z, 0.08)
    }

    @MainActor
    func testGPUPathTracerSamplesMaterialTextureAtlas() throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal device unavailable")
        }
        let library = try makeAtomicBaseLibrary(device: device)
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("AtomicTextureAtlasTests", isDirectory: true)
            .appendingPathComponent(UUID().uuidString, isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let textureURL = directory.appendingPathComponent("red.png")
        try writeRGBA8PNG(
            to: textureURL,
            width: 2,
            height: 2,
            pixels: [
                255, 0, 0, 255, 255, 0, 0, 255,
                255, 0, 0, 255, 255, 0, 0, 255
            ]
        )

        let textureReference = TextureReference.file(textureURL, colorEncoding: .linear)
        let snapshot = try makeUnlitTexturedSnapshot(textureReference: textureReference)
        let pixels = try renderPreviewPixels(
            backend: .compute,
            snapshot: snapshot,
            width: 16,
            height: 16,
            device: device,
            library: library,
            waitForMaterialTextureAtlas: true
        )

        let center = pixels[8 + 8 * 16]
        XCTAssertGreaterThan(center.x, 0.75)
        XCTAssertLessThan(center.y, 0.08)
        XCTAssertLessThan(center.z, 0.08)
    }

    /// An 8-bit sRGB source is stored as authored bytes on the `.rgba8Unorm_srgb` page and decoded by the
    /// sampler, so the traced radiance must equal the sRGB EOTF of the byte — and the same bytes read as
    /// `.linear` must come back undecoded. Pins the page routing end to end through the kernel.
    @MainActor
    func testGPUPathTracerDecodesSRGBAtlasPageInHardware() throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal device unavailable")
        }
        let library = try makeAtomicBaseLibrary(device: device)
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("AtomicTextureAtlasSRGBPageTests", isDirectory: true)
            .appendingPathComponent(UUID().uuidString, isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let textureURL = directory.appendingPathComponent("gray.png")
        // sRGB 188 decodes to linear 0.503; read as linear data it is 0.737.
        try writeRGBA8PNG(
            to: textureURL,
            width: 2,
            height: 2,
            pixels: [
                188, 188, 188, 255, 188, 188, 188, 255,
                188, 188, 188, 255, 188, 188, 188, 255
            ]
        )

        for (encoding, expected) in [(ColorEncoding.sRGB, ColorEncoding.sRGB.decodeToLinear(188 / 255)), (.linear, 188 / 255)] {
            let snapshot = try makeUnlitTexturedSnapshot(
                textureReference: TextureReference.file(textureURL, colorEncoding: encoding))
            let pixels = try renderPreviewPixels(
                backend: .compute,
                snapshot: snapshot,
                width: 16,
                height: 16,
                device: device,
                library: library,
                waitForMaterialTextureAtlas: true
            )
            let center = pixels[8 + 8 * 16]
            XCTAssertEqual(center.x, expected, accuracy: 0.03, "\(encoding) red")
            XCTAssertEqual(center.y, expected, accuracy: 0.03, "\(encoding) green")
            XCTAssertEqual(center.z, expected, accuracy: 0.03, "\(encoding) blue")
        }
    }

    @MainActor
    func testGPUPathTracerSamplesEmissionTextureAtlas() throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal device unavailable")
        }
        let library = try makeAtomicBaseLibrary(device: device)
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("AtomicEmissionAtlasTests", isDirectory: true)
            .appendingPathComponent(UUID().uuidString, isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let textureURL = directory.appendingPathComponent("emission.png")
        try writeRGBA8PNG(
            to: textureURL,
            width: 2,
            height: 2,
            pixels: [
                255, 0, 0, 255, 255, 0, 0, 255,
                255, 0, 0, 255, 255, 0, 0, 255
            ]
        )

        let textureReference = TextureReference.file(textureURL, colorEncoding: .linear)
        let snapshot = try makeEmissionTexturedSnapshot(textureReference: textureReference)
        let pixels = try renderPreviewPixels(
            backend: .compute,
            snapshot: snapshot,
            width: 16,
            height: 16,
            device: device,
            library: library,
            waitForMaterialTextureAtlas: true
        )

        let center = pixels[8 + 8 * 16]
        XCTAssertGreaterThan(center.x, 0.75)
        XCTAssertLessThan(center.y, 0.08)
        XCTAssertLessThan(center.z, 0.08)
    }

    @MainActor
    func testGPUPreviewTransmissionRevealsBackground() throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal device unavailable")
        }
        let library = try makeAtomicBaseLibrary(device: device)

        let scene = Scene(environment: SceneEnvironment(
            background: .color(Vector3(1, 0, 0), colorEncoding: .linear),
            ambientLight: .none
        ))
        let cameraNode = scene.addCamera(position: Vector3(0, 3, 4), lookAt: .zero, fov: 45, far: 20)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        scene.addLight(type: .point, color: Vector3(1, 1, 1), intensity: 8, range: 20, position: Vector3(0, 3, -1))
        let glass = BasicMaterial(color: Vector3(0.5, 0.5, 0.5), colorEncoding: .linear, specularStrength: 0, roughness: 0.5)
        glass.transmission = 1
        glass.ior = 1.5
        scene.addMesh(name: "Glass", mesh: Primitives.plane(width: 4, depth: 4), material: glass)
        let snapshot = SceneRenderSnapshot.make(scene: scene, camera: camera)

        let pixels = try renderPreviewPixels(
            backend: .compute,
            snapshot: snapshot,
            width: 16,
            height: 16,
            device: device,
            library: library
        )

        // The red background refracts through the glass plane on the GPU path; the center pixel reads
        // red-dominant.
        let center = pixels[8 + 8 * 16]
        XCTAssertGreaterThan(center.x, center.y + 0.3)
        XCTAssertGreaterThan(center.x, center.z + 0.3)
        XCTAssertLessThan(center.y, 0.2)
    }

    @MainActor
    func testGPUPreviewSmoothMetalFurnaceConservesEnergy() throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal device unavailable")
        }
        let library = try makeAtomicBaseLibrary(device: device)

        // White-furnace test: a smooth white metal under a uniform environment must reflect that
        // radiance back with neither energy gain nor gross loss (F = 1 for a white metal, and
        // G2/G1 -> 1 at low roughness). Validates the P1 GGX VNDF specular weight F*G2/G1 — a bad
        // weight would amplify the uniform field (energy gain) or darken it (energy loss).
        let furnace: Float = 0.6
        let scene = Scene(environment: SceneEnvironment(
            background: .color(Vector3(furnace, furnace, furnace), colorEncoding: .linear),
            ambientLight: .none
        ))
        let cameraNode = scene.addCamera(position: Vector3(0, 3, 4), lookAt: .zero, fov: 45, far: 20)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        let metal = BasicMaterial(color: Vector3(1, 1, 1), colorEncoding: .linear)
        metal.metallic = 1
        metal.roughness = 0.04
        scene.addMesh(name: "Metal", mesh: Primitives.plane(width: 8, depth: 8), material: metal)
        let snapshot = SceneRenderSnapshot.make(scene: scene, camera: camera)

        let pixels = try renderPreviewPixels(
            backend: .compute,
            snapshot: snapshot,
            width: 16,
            height: 16,
            device: device,
            library: library
        )

        let center = pixels[8 + 8 * 16]
        XCTAssertLessThan(center.x, furnace * 1.08, "smooth white metal must not amplify the furnace radiance (energy gain)")
        XCTAssertGreaterThan(center.x, furnace * 0.75, "smooth white metal must reflect ~all of the furnace radiance (no gross energy loss)")
    }

    @MainActor
    func testGPUPreviewAmbientLightTintsSurfaces() throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal device unavailable")
        }
        let library = try makeAtomicBaseLibrary(device: device)

        // An ambient light is a uniform diffuse fill. With no other lights and a black background, a
        // white surface must take on the ambient's colour. Regression guard: the GPU path tracer used
        // to drop the ambient uniform entirely (ambient lights had no effect in RT, while raster and
        // the CPU path tracer applied them).
        let scene = Scene(environment: SceneEnvironment(
            background: .color(Vector3(0, 0, 0), colorEncoding: .linear),
            ambientLight: .none
        ))
        let cameraNode = scene.addCamera(position: Vector3(0, 3, 4), lookAt: .zero, fov: 45, far: 20)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        scene.addLight(type: .ambient, color: Vector3(0.8, 0, 0), intensity: 1, range: 1, position: .zero)
        scene.addMesh(
            name: "Surface",
            mesh: Primitives.plane(width: 8, depth: 8),
            material: BasicMaterial(color: Vector3(1, 1, 1), colorEncoding: .linear)
        )
        let snapshot = SceneRenderSnapshot.make(scene: scene, camera: camera)

        let pixels = try renderPreviewPixels(
            backend: .compute,
            snapshot: snapshot,
            width: 16,
            height: 16,
            device: device,
            library: library
        )

        let center = pixels[8 + 8 * 16]
        // Red ambient on a white surface -> red-dominant with near-zero green/blue.
        XCTAssertGreaterThan(center.x, 0.1, "ambient light must illuminate the surface in the GPU path tracer")
        XCTAssertGreaterThan(center.x, center.y + 0.1)
        XCTAssertGreaterThan(center.x, center.z + 0.1)
    }

    @MainActor
    func testDeferredDisplayResolvePreservesHDRBeforeExposureAndToneMapping() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let library = try makeAtomicBaseLibrary(device: device)
        let scene = Scene(environment: SceneEnvironment(
            background: .color(Vector3(4, 2, 1), colorEncoding: .linear), ambientLight: .none))
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 5), lookAt: .zero, far: 20)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        scene.addMesh(name: "Offscreen geometry", mesh: Primitives.cube(), material: BasicMaterial(),
                      position: Vector3(100, 0, 0))
        let snapshot = SceneRenderSnapshot.make(scene: scene, camera: camera)
        let backends: [PreviewParityBackend] = device.supportsRaytracing ? [.compute, .hardware] : [.compute]
        for backend in backends {
            let raw = try renderPreviewPixels(backend: backend, snapshot: snapshot, width: 16, height: 16,
                device: device, library: library, exposure: 2, toneMappingMode: .reinhard, defersDisplayTransform: true)
            let display = try renderPreviewPixels(backend: backend, snapshot: snapshot, width: 16, height: 16,
                device: device, library: library, exposure: 2, toneMappingMode: .reinhard)
            let center = raw[8 + 8 * 16]
            XCTAssertEqual(center.x, 4, accuracy: 0.001, "Reconstruction receives unexposed, unbloomed HDR")
            XCTAssertEqual(center.y, 2, accuracy: 0.001)
            XCTAssertEqual(center.z, 1, accuracy: 0.001)
            XCTAssertLessThan(display[8 + 8 * 16].x, 1, "Legacy resolve still applies Reinhard")
        }
    }

    @MainActor
    func testTemporalPreviewAppliesAuthoredExposureExactlyOnce() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let scene = Scene(environment: SceneEnvironment(
            background: .color(Vector3(0.25, 0.125, 0.0625), colorEncoding: .linear), ambientLight: .none))
        let camera = scene.addCamera(position: Vector3(0, 0, 5), lookAt: .zero, far: 20)
        scene.addMesh(name: "Offscreen geometry", mesh: Primitives.cube(), material: BasicMaterial(),
                      position: Vector3(100, 0, 0))
        var modes: [RendererUpscalerMode] = [.temporal]
        if MetalTemporalDenoisedUpscaler.supportsDevice(device) { modes.append(.temporalDenoised) }
        for mode in modes {
            let renderer = try MetalRenderer(configuration: RenderConfiguration(renderMode: .pathTracer,
                pathTracerBackend: .hardware, pathTracerMaximumDimension: 64,
                pathTracerSettings: RendererPathTracerSettings(denoiseStrength: 0, upscalerMode: mode,
                    pathTracerDisplayTransform: .reinhard)))
            defer { renderer.teardown() }
            for exposure: Float in [-2, 0, 2] {
                renderer.exposure = exposure
                var image: RenderedImage?
                for _ in 0..<12 {
                    image = renderer.renderPathTracerPreviewImageForTesting(scene: scene, camera: camera,
                        size: CGSize(width: 128, height: 128), observeStats: { stats in
                            XCTAssertEqual(stats.pathTracerAppliedUpscaler, mode)
                        })
                    XCTAssertNotNil(image)
                }
                let pixels = try XCTUnwrap(image).rgba8Pixels
                for (channel, input) in [Float(0.25), 0.125, 0.0625].enumerated() {
                    let exposed = input * exp2(exposure)
                    let linear = exposed / (1 + exposed)
                    let srgb = linear <= 0.0031308 ? linear * 12.92 : 1.055 * pow(linear, 1 / 2.4) - 0.055
                    XCTAssertEqual(Float(pixels[(64 * 128 + 64) * 4 + channel]), srgb * 255, accuracy: 3,
                        "\(mode), EV \(exposure): flat reference must retain its authored display brightness")
                }
            }
        }
    }

    func testTemporalExposureHintsRemainImmutableForEarlierReaders() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let hints = MetalTemporalExposure(device: device)
        let first = try XCTUnwrap(hints.texture(exposureEV: 0))
        XCTAssertTrue(first === hints.texture(exposureEV: 0))
        let second = try XCTUnwrap(hints.texture(exposureEV: 2))
        XCTAssertFalse(first === second)
        func value(_ texture: MTLTexture) -> Float {
            var pixel = Float16(0)
            texture.getBytes(&pixel, bytesPerRow: 2, from: MTLRegionMake2D(0, 0, 1, 1), mipmapLevel: 0)
            return Float(pixel)
        }
        XCTAssertEqual(value(first), 1, "New exposure must not overwrite an earlier command's texture")
        XCTAssertEqual(value(second), 4)
        hints.reset()
        XCTAssertFalse(second === hints.texture(exposureEV: 2))
        XCTAssertEqual(value(first), 1)
    }

    @MainActor
    func testComputeAnalyticLightsBeyondEightIlluminateSurfaces() throws {
        try assertLastAdmittedLightMatchesFirst(backend: .compute, medium: false)
    }

    @MainActor
    func testHardwareAnalyticLightsBeyondEightIlluminateSurfaces() throws {
        try assertLastAdmittedLightMatchesFirst(backend: .hardware, medium: false)
    }

    @MainActor
    func testComputeAnalyticLightsBeyondEightIlluminateMedium() throws {
        try assertLastAdmittedLightMatchesFirst(backend: .compute, medium: true)
    }

    @MainActor
    func testHardwareAnalyticLightsBeyondEightIlluminateMedium() throws {
        try assertLastAdmittedLightMatchesFirst(backend: .hardware, medium: true)
    }

    /// Padding is inserted after collection so ranking cannot move the one illuminant back into the
    /// first eight slots. Compare the same red light at both the old boundary and the admitted limit.
    @MainActor
    private func assertLastAdmittedLightMatchesFirst(backend: PreviewParityBackend, medium: Bool) throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        if case .hardware = backend, !device.supportsRaytracing { throw XCTSkip("Metal RT unavailable") }
        let library = try makeAtomicBaseLibrary(device: device)
        let scene = Scene(environment: SceneEnvironment(
            background: .color(.zero, colorEncoding: .linear), ambientLight: .none))
        let cameraNode = scene.addCamera(position: Vector3(0, 3, 4), lookAt: .zero, fov: 45, far: 30)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        scene.addMesh(name: "Receiver", mesh: Primitives.plane(width: 8, depth: 8),
            material: BasicMaterial(color: Vector3(1, 1, 1), colorEncoding: .linear),
            position: medium ? Vector3(100, 0, 0) : .zero)
        var volume = RendererVolumetricSettings()
        volume.isEnabled = medium
        volume.scattering = 0.4
        volume.absorption = 0
        volume.anisotropy = 0
        volume.ambientIntensity = 0
        volume.maxDistance = 8
        volume.sampleCount = 16
        var submission = SceneRenderCollector().collect(scene: scene, camera: camera)
        let red = RenderLight(type: .directional, position: .zero, direction: Vector3(0, -1, 0),
                              color: Vector3(1, 0, 0), intensity: 1, range: 0, castsShadows: false)
        var dark = red
        dark.intensity = 0
        var reference: SIMD4<Float>?
        for slot in [0, 8, MetalRenderer.maxPathTracerAnalyticLights - 1] {
            submission.lights = Array(repeating: dark, count: slot) + [red]
            let snapshot = SceneRenderSnapshot(submission: submission, camera: camera, volumetric: volume)
            XCTAssertEqual(snapshot.lights.count, slot + 1)
            let pixels = try renderPreviewPixels(backend: backend, snapshot: snapshot, width: 16,
                height: 16, device: device, library: library)
            let center = pixels[8 + 8 * 16]
            XCTAssertGreaterThan(center.x, 0.01, "Red light at slot \(slot + 1) must illuminate the receiver")
            XCTAssertEqual(center.y, 0, accuracy: 0.0001)
            XCTAssertEqual(center.z, 0, accuracy: 0.0001)
            if let reference {
                XCTAssertEqual(center.x, reference.x, accuracy: 0.001,
                    "Moving the same light to slot \(slot + 1) must preserve radiance")
            } else {
                reference = center
            }
        }
    }

    @MainActor
    func testGPUPreviewNextEventEstimationLightsDiffuseFromEmitter() throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal device unavailable")
        }
        let library = try makeAtomicBaseLibrary(device: device)

        // A bright emitter hovering above a diffuse floor, rendered at a SINGLE sample. With next-event
        // estimation the floor is explicitly lit by the emitter in that one sample; without NEE a lone
        // diffuse bounce almost never hits the small emitter, so the floor would be ~black. Regression
        // guard for emissive NEE.
        let scene = Scene(environment: SceneEnvironment(
            background: .color(Vector3(0, 0, 0), colorEncoding: .linear),
            ambientLight: .none
        ))
        let cameraNode = scene.addCamera(position: Vector3(0, 2.5, 3.5), lookAt: Vector3(0, 0, 0), fov: 50, far: 30)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))

        let floor = BasicMaterial(color: Vector3(1, 1, 1), colorEncoding: .linear)
        scene.addMesh(name: "Floor", mesh: Primitives.plane(width: 10, depth: 10), material: floor)

        let emitter = BasicMaterial(color: Vector3(0, 0, 0), colorEncoding: .linear)
        emitter.surface.emissionColor = Vector3(1, 1, 1)
        emitter.surface.emissionStrength = 8
        let emitterMesh = Mesh(vertices: [
            Vertex(position: Vector3(-0.75, 2, -0.75), color: Vector3(1, 1, 1), uv: Vector2(0, 0)),
            Vertex(position: Vector3(0.75, 2, -0.75), color: Vector3(1, 1, 1), uv: Vector2(1, 0)),
            Vertex(position: Vector3(-0.75, 2, 0.75), color: Vector3(1, 1, 1), uv: Vector2(0, 1)),
            Vertex(position: Vector3(0.75, 2, -0.75), color: Vector3(1, 1, 1), uv: Vector2(1, 0)),
            Vertex(position: Vector3(0.75, 2, 0.75), color: Vector3(1, 1, 1), uv: Vector2(1, 1)),
            Vertex(position: Vector3(-0.75, 2, 0.75), color: Vector3(1, 1, 1), uv: Vector2(0, 1))
        ])
        scene.addMesh(name: "Emitter", mesh: emitterMesh, material: emitter)

        let snapshot = SceneRenderSnapshot.make(scene: scene, camera: camera)
        let pixels = try renderPreviewPixels(
            backend: .compute,
            snapshot: snapshot,
            width: 24,
            height: 24,
            device: device,
            library: library
        )

        let center = pixels[12 + 12 * 24]
        let luminance = center.x * 0.2126 + center.y * 0.7152 + center.z * 0.0722
        XCTAssertGreaterThan(luminance, 0.05, "NEE must light the diffuse floor from the emitter in a single sample")
    }

    @MainActor
    func testGPUPreviewVolumetricInScatterIsShadowedByGeometry() throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal device unavailable")
        }
        let library = try makeAtomicBaseLibrary(device: device)

        // A directional light shining straight down through a participating medium, with a wide roof
        // above the horizontal camera ray. Every march sample under the roof is occluded, so the
        // volumetric in-scatter there must vanish; sliding the same roof far to the side restores it.
        // Black background + zero volumetric ambient means the center pixel is pure per-light
        // in-scatter. Regression guard for path-traced light shafts (shadow rays from the medium march).
        @MainActor
        func inScatterLuminance(roofOffsetX: Float) throws -> Float {
            let scene = Scene(environment: SceneEnvironment(
                background: .color(Vector3(0, 0, 0), colorEncoding: .linear),
                ambientLight: .none
            ))
            let cameraNode = scene.addCamera(position: Vector3(0, 1, 0), lookAt: Vector3(0, 1, -10), fov: 50, far: 50)
            let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
            scene.addMesh(
                name: "Roof",
                mesh: Primitives.plane(width: 40, depth: 40),
                material: BasicMaterial(color: Vector3(1, 1, 1), colorEncoding: .linear),
                position: Vector3(roofOffsetX, 3, 0)
            )
            scene.addLight(
                type: .directional,
                color: Vector3(1, 1, 1),
                intensity: 4,
                castsShadows: true,
                rotation: Vector3(-.pi / 2, 0, 0)
            )
            var volumetric = RendererVolumetricSettings()
            volumetric.isEnabled = true
            volumetric.scattering = 0.4
            volumetric.absorption = 0
            volumetric.anisotropy = 0
            volumetric.ambientIntensity = 0
            volumetric.maxDistance = 8
            volumetric.sampleCount = 16
            let snapshot = SceneRenderSnapshot.make(scene: scene, camera: camera, volumetric: volumetric)
            let pixels = try renderPreviewPixels(
                backend: .compute,
                snapshot: snapshot,
                width: 16,
                height: 16,
                device: device,
                library: library
            )
            let center = pixels[8 + 8 * 16]
            return center.x * 0.2126 + center.y * 0.7152 + center.z * 0.0722
        }

        let occluded = try inScatterLuminance(roofOffsetX: 0)
        let open = try inScatterLuminance(roofOffsetX: 200)
        XCTAssertGreaterThan(open, 0.01, "the medium must in-scatter the unoccluded directional light")
        XCTAssertLessThan(occluded, open * 0.05, "geometry between the medium and the light must shadow the in-scatter")
    }

    @MainActor
    func testMaterialScalarChangesReusePathTracerTextureAtlas() throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal device unavailable")
        }
        let library = try makeAtomicBaseLibrary(device: device)
        let queue = try XCTUnwrap(device.makeCommandQueue())
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("AtomicTextureAtlasReuseTests", isDirectory: true)
            .appendingPathComponent(UUID().uuidString, isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let textureURL = directory.appendingPathComponent("material.png")
        try writeRGBA8PNG(
            to: textureURL,
            width: 2,
            height: 2,
            pixels: [
                255, 128, 32, 255, 255, 128, 32, 255,
                255, 128, 32, 255, 255, 128, 32, 255
            ]
        )

        let textureReference = TextureReference.file(textureURL, colorEncoding: .linear)
        let scene = Scene(environment: SceneEnvironment(background: .color(Vector3(0, 0, 0), colorEncoding: .linear)))
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 5), lookAt: Vector3(0, 0, 0), fov: 45, far: 20)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        let material = TextureMaterial(diffuse: textureReference, lightingEnabled: false, roughness: 0.2)
        let mesh = Mesh(vertices: [
            Vertex(position: Vector3(-1, -1, 0), color: Vector3(1, 1, 1), uv: Vector2(0, 0)),
            Vertex(position: Vector3(1, -1, 0), color: Vector3(1, 1, 1), uv: Vector2(1, 0)),
            Vertex(position: Vector3(0, 1, 0), color: Vector3(1, 1, 1), uv: Vector2(0.5, 1))
        ])
        scene.addMesh(name: "Textured", mesh: mesh, material: material)

        let pass = MetalPathTracerPass(device: device, maximumDimension: 16, frameSlotCount: 1)
        try pass.configure(library: library)
        let resourceCache = MetalResourceCache(device: device)
        let firstSnapshot = SceneRenderSnapshot.make(scene: scene, camera: camera)
        try renderPreviewFrame(
            pass: pass,
            snapshot: firstSnapshot,
            queue: queue,
            resourceCache: resourceCache
        )
        XCTAssertTrue(pass.hasPendingRenderResources)
        try waitForMaterialTextureAtlas(
            pass: pass,
            snapshot: firstSnapshot,
            queue: queue,
            resourceCache: resourceCache
        )
        XCTAssertEqual(pass.materialTextureAtlasRebuildCount, 1)

        material.roughness = 0.85
        let secondSnapshot = SceneRenderSnapshot.make(scene: scene, camera: camera)
        XCTAssertNotEqual(
            PathTracerAccelerationKey(snapshot: firstSnapshot),
            PathTracerAccelerationKey(snapshot: secondSnapshot)
        )
        XCTAssertEqual(
            MetalPathTracerPass.packAccelerationStructure(from: secondSnapshot).textureReferences,
            [textureReference]
        )

        try renderPreviewFrame(
            pass: pass,
            snapshot: secondSnapshot,
            queue: queue,
            resourceCache: resourceCache
        )
        XCTAssertEqual(pass.materialTextureAtlasRebuildCount, 1)
    }

    /// The live preview asks before it traces: a texture not in the atlas yet starts its build and keeps the
    /// raster picture up, and once it is in the path tracer may start. A scene without textures never waits.
    @MainActor
    func testPreparingMaterialTexturesWaitsForTheAtlas() throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal device unavailable")
        }
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("AtomicPrepareMaterialTexturesTests", isDirectory: true)
            .appendingPathComponent(UUID().uuidString, isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let textureURL = directory.appendingPathComponent("material.png")
        try writeRGBA8PNG(to: textureURL, width: 2, height: 2, pixels: Array(repeating: 200, count: 16))

        let scene = Scene(environment: SceneEnvironment(background: .color(Vector3(0, 0, 0), colorEncoding: .linear)))
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 5), lookAt: Vector3(0, 0, 0), fov: 45, far: 20)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        let mesh = Mesh(vertices: [
            Vertex(position: Vector3(-1, -1, 0), color: Vector3(1, 1, 1), uv: Vector2(0, 0)),
            Vertex(position: Vector3(1, -1, 0), color: Vector3(1, 1, 1), uv: Vector2(1, 0)),
            Vertex(position: Vector3(0, 1, 0), color: Vector3(1, 1, 1), uv: Vector2(0.5, 1))
        ])
        let node = scene.addMesh(name: "Plain", mesh: mesh, material: BasicMaterial(color: Vector3(1, 1, 1)))
        let pass = MetalPathTracerPass(device: device, maximumDimension: 16, frameSlotCount: 1)
        let resourceCache = MetalResourceCache(device: device)
        let settings = RendererQualityPreset.balanced.settings.pathTracerSettings

        XCTAssertTrue(pass.prepareMaterialTextures(
            for: SceneRenderSnapshot.make(scene: scene, camera: camera), settings: settings,
            resourceCache: resourceCache))

        node.getComponent(MeshComponent.self)?.material = TextureMaterial(
            diffuse: .file(textureURL, colorEncoding: .linear), lightingEnabled: false)
        let snapshot = SceneRenderSnapshot.make(scene: scene, camera: camera)
        XCTAssertFalse(pass.prepareMaterialTextures(for: snapshot, settings: settings, resourceCache: resourceCache))
        XCTAssertTrue(pass.hasPendingRenderResources)
        var isReady = false
        for _ in 0..<100 where !isReady {
            RunLoop.current.run(until: Date().addingTimeInterval(0.02))
            isReady = pass.prepareMaterialTextures(for: snapshot, settings: settings, resourceCache: resourceCache)
        }
        XCTAssertTrue(isReady)
        XCTAssertEqual(pass.materialTextureAtlasRebuildCount, 1)
    }

    @MainActor
    func testTextureAtlasClearsStaleAsyncBuildBeforeReschedulingSameReferences() throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal device unavailable")
        }
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("AtomicTextureAtlasStaleBuildTests", isDirectory: true)
            .appendingPathComponent(UUID().uuidString, isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let firstURL = directory.appendingPathComponent("first.png")
        let secondURL = directory.appendingPathComponent("second.png")
        try writeRGBA8PNG(
            to: firstURL,
            width: 2,
            height: 2,
            pixels: [
                255, 0, 0, 255, 255, 0, 0, 255,
                255, 0, 0, 255, 255, 0, 0, 255
            ]
        )
        try writeRGBA8PNG(
            to: secondURL,
            width: 2,
            height: 2,
            pixels: [
                0, 255, 0, 255, 0, 255, 0, 255,
                0, 255, 0, 255, 0, 255, 0, 255
            ]
        )

        let firstReference = TextureReference.file(firstURL, colorEncoding: .linear)
        let secondReference = TextureReference.file(secondURL, colorEncoding: .linear)
        let atlas = MetalPathTracerTextureAtlas(device: device)
        XCTAssertNotNil(atlas.frame(for: [secondReference], allowsSynchronousBuild: true))
        XCTAssertTrue(atlas.isReady(for: [secondReference]))

        XCTAssertNotNil(atlas.frame(for: [firstReference]))
        XCTAssertTrue(atlas.hasScheduledBuild)
        XCTAssertTrue(atlas.hasPendingBuild)
        XCTAssertNotNil(atlas.frame(for: [secondReference]))
        XCTAssertTrue(atlas.isReady(for: [secondReference]))
        XCTAssertFalse(atlas.hasPendingBuild)
        try waitForTextureAtlasScheduledBuildToDrain(atlas)
        XCTAssertFalse(atlas.isReady(for: [firstReference]))

        XCTAssertNotNil(atlas.frame(for: [firstReference]))
        XCTAssertTrue(atlas.hasPendingBuild)
        try waitForTextureAtlasReady(atlas, references: [firstReference])
        XCTAssertTrue(atlas.isReady(for: [firstReference]))
    }

    @MainActor
    func testTextureAtlasCoalescesDynamicRevisionBurstToActiveAndLatestBuild() throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal device unavailable")
        }
        let width = 64
        let height = 64
        let byteCount = width * height * 4
        let asset = DynamicTextureAsset(
            width: width,
            height: height,
            mipmapped: false,
            initialBytes: [UInt8](repeating: 0, count: byteCount))
        let liveReference = TextureReference.dynamic(asset, colorEncoding: .linear)
        let atlas = MetalPathTracerTextureAtlas(device: device)

        var latestReference = liveReference.pinDynamicTextureForRenderFrame()
        XCTAssertNotNil(atlas.frame(for: [latestReference]))
        for revision in 1...48 {
            XCTAssertTrue(asset.replaceSlice(
                [UInt8](repeating: UInt8(revision), count: byteCount)))
            latestReference = liveReference.pinDynamicTextureForRenderFrame()
            XCTAssertNotNil(atlas.frame(for: [latestReference]))
            XCTAssertLessThanOrEqual(
                atlas.retainedAsyncBuildRequestCount,
                2,
                "only the active build and one latest waiter may retain pinned pixels")
        }

        // Main-queue completions cannot run during the synchronous burst above. Exactly one build is
        // active and all 48 superseded requests have collapsed into the one latest waiter.
        XCTAssertEqual(atlas.rebuildCount, 1)
        XCTAssertEqual(atlas.retainedAsyncBuildRequestCount, 2)
        try waitForTextureAtlasReady(atlas, references: [latestReference])
        XCTAssertEqual(atlas.rebuildCount, 2)
        XCTAssertEqual(atlas.retainedAsyncBuildRequestCount, 0)
        XCTAssertTrue(atlas.isReady(for: [latestReference]))
    }

    func testTextureAtlasResetCannotBeOverwrittenByConcurrentAcceptedCompletion() throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal device unavailable")
        }
        let completionEntered = DispatchSemaphore(value: 0)
        let releaseCompletion = DispatchSemaphore(value: 0)
        let resetStarted = DispatchSemaphore(value: 0)
        let resetFinished = DispatchSemaphore(value: 0)
        let completionQueue = DispatchQueue(
            label: "AtomicTests.MetalPathTracerTextureAtlasCompletion")
        let atlas = MetalPathTracerTextureAtlas(
            device: device,
            completionQueue: completionQueue,
            testHooks: MetalPathTracerTextureAtlasTestHooks {
                completionEntered.signal()
                releaseCompletion.wait()
            })
        let reference = TextureReference.generated(
            .rgba8Unorm(
                width: 2,
                height: 2,
                bytes: [
                    255, 0, 0, 255, 0, 255, 0, 255,
                    0, 0, 255, 255, 255, 255, 255, 255,
                ]),
            colorEncoding: .linear)

        XCTAssertNotNil(atlas.frame(for: [reference]))
        XCTAssertEqual(completionEntered.wait(timeout: .now() + 5), .success)

        DispatchQueue.global(qos: .userInitiated).async {
            resetStarted.signal()
            atlas.reset()
            resetFinished.signal()
        }
        XCTAssertEqual(resetStarted.wait(timeout: .now() + 5), .success)
        XCTAssertEqual(
            resetFinished.wait(timeout: .now() + 0.1),
            .timedOut,
            "reset must serialize behind an accepted completion's state publication")

        releaseCompletion.signal()
        XCTAssertEqual(resetFinished.wait(timeout: .now() + 5), .success)
        XCTAssertFalse(atlas.isReady(for: [reference]))
        XCTAssertFalse(atlas.hasScheduledBuild)
        XCTAssertEqual(atlas.rebuildCount, 0)
    }

    @MainActor
    func testTextureAtlasReusesReadyPrefixWhileAppendingReferences() throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal device unavailable")
        }
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("AtomicTextureAtlasPrefixReuseTests", isDirectory: true)
            .appendingPathComponent(UUID().uuidString, isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let firstURL = directory.appendingPathComponent("first.png")
        let secondURL = directory.appendingPathComponent("second.png")
        try writeRGBA8PNG(
            to: firstURL,
            width: 2,
            height: 2,
            pixels: [
                255, 32, 16, 255, 255, 32, 16, 255,
                255, 32, 16, 255, 255, 32, 16, 255
            ]
        )
        try writeRGBA8PNG(
            to: secondURL,
            width: 2,
            height: 2,
            pixels: [
                16, 96, 255, 255, 16, 96, 255, 255,
                16, 96, 255, 255, 16, 96, 255, 255
            ]
        )

        let firstReference = TextureReference.file(firstURL, colorEncoding: .linear)
        let secondReference = TextureReference.file(secondURL, colorEncoding: .linear)
        let atlas = MetalPathTracerTextureAtlas(device: device)
        let firstFrame = try XCTUnwrap(atlas.frame(for: [firstReference], allowsSynchronousBuild: true))
        XCTAssertTrue(atlas.isReady(for: [firstReference]))

        let pendingFrame = try XCTUnwrap(atlas.frame(for: [firstReference, secondReference]))
        XCTAssertTrue(atlas.hasPendingBuild)
        XCTAssertFalse(atlas.isReady(for: [firstReference, secondReference]))
        XCTAssertEqual(pendingFrame.regionCount, 2)
        XCTAssertEqual(pendingFrame.contentRevision, firstFrame.contentRevision)
        let pendingRegions = atlasRegions(in: pendingFrame)
        XCTAssertEqual(
            ObjectIdentifier(pendingFrame.texture(for: pendingRegions[0]) as AnyObject),
            ObjectIdentifier(firstFrame.texture(for: pendingRegions[0]) as AnyObject),
            "the ready prefix is served from the resident page while the append is pending")
        XCTAssertTrue(isValidAtlasRegion(pendingRegions[0]))
        XCTAssertFalse(isValidAtlasRegion(pendingRegions[1]))

        try waitForTextureAtlasReady(atlas, references: [firstReference, secondReference])
        let completeFrame = try XCTUnwrap(atlas.frame(for: [firstReference, secondReference]))
        XCTAssertEqual(completeFrame.regionCount, 2)
        XCTAssertGreaterThan(completeFrame.contentRevision, firstFrame.contentRevision)
    }

    @MainActor
    func testTextureAtlasReusesMatchingReadySlotsWhileReplacingOrRemovingReferences() throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal device unavailable")
        }
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("AtomicTextureAtlasPartialReuseTests", isDirectory: true)
            .appendingPathComponent(UUID().uuidString, isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let firstURL = directory.appendingPathComponent("first.png")
        let secondURL = directory.appendingPathComponent("second.png")
        let thirdURL = directory.appendingPathComponent("third.png")
        try writeRGBA8PNG(
            to: firstURL,
            width: 2,
            height: 2,
            pixels: [
                255, 64, 32, 255, 255, 64, 32, 255,
                255, 64, 32, 255, 255, 64, 32, 255
            ]
        )
        try writeRGBA8PNG(
            to: secondURL,
            width: 2,
            height: 2,
            pixels: [
                32, 255, 64, 255, 32, 255, 64, 255,
                32, 255, 64, 255, 32, 255, 64, 255
            ]
        )
        try writeRGBA8PNG(
            to: thirdURL,
            width: 2,
            height: 2,
            pixels: [
                32, 64, 255, 255, 32, 64, 255, 255,
                32, 64, 255, 255, 32, 64, 255, 255
            ]
        )

        let firstReference = TextureReference.file(firstURL, colorEncoding: .linear)
        let secondReference = TextureReference.file(secondURL, colorEncoding: .linear)
        let thirdReference = TextureReference.file(thirdURL, colorEncoding: .linear)
        let atlas = MetalPathTracerTextureAtlas(device: device)
        let readyFrame = try XCTUnwrap(atlas.frame(
            for: [firstReference, secondReference],
            allowsSynchronousBuild: true
        ))
        XCTAssertTrue(atlas.isReady(for: [firstReference, secondReference]))

        let replacementFrame = try XCTUnwrap(atlas.frame(for: [firstReference, thirdReference]))
        XCTAssertTrue(atlas.hasPendingBuild)
        XCTAssertFalse(atlas.isReady(for: [firstReference, thirdReference]))
        XCTAssertEqual(replacementFrame.contentRevision, readyFrame.contentRevision)
        let replacementRegions = atlasRegions(in: replacementFrame)
        XCTAssertEqual(
            ObjectIdentifier(replacementFrame.texture(for: replacementRegions[0]) as AnyObject),
            ObjectIdentifier(readyFrame.texture(for: replacementRegions[0]) as AnyObject))
        XCTAssertTrue(isValidAtlasRegion(replacementRegions[0]))
        XCTAssertFalse(isValidAtlasRegion(replacementRegions[1]))

        let removalFrame = try XCTUnwrap(atlas.frame(for: [firstReference]))
        XCTAssertTrue(atlas.hasPendingBuild)
        XCTAssertFalse(atlas.isReady(for: [firstReference]))
        XCTAssertEqual(removalFrame.regionCount, 1)
        let removalRegions = atlasRegions(in: removalFrame)
        XCTAssertTrue(isValidAtlasRegion(removalRegions[0]))
        XCTAssertEqual(
            ObjectIdentifier(removalFrame.texture(for: removalRegions[0]) as AnyObject),
            ObjectIdentifier(readyFrame.texture(for: removalRegions[0]) as AnyObject))

        try waitForTextureAtlasReady(atlas, references: [firstReference])
        let completeFrame = try XCTUnwrap(atlas.frame(for: [firstReference]))
        XCTAssertEqual(completeFrame.regionCount, 1)
        XCTAssertGreaterThan(completeFrame.contentRevision, readyFrame.contentRevision)
    }

    @MainActor
    func testTextureAtlasBuildsManyReferencesForStressBaseline() throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal device unavailable")
        }
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("AtomicTextureAtlasStressTests", isDirectory: true)
            .appendingPathComponent(UUID().uuidString, isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let textureCount = 96
        var references: [TextureReference] = []
        references.reserveCapacity(textureCount)
        for index in 0..<textureCount {
            let url = directory.appendingPathComponent("texture-\(index).png")
            let red = UInt8((index * 29) % 255)
            let green = UInt8((index * 47 + 64) % 255)
            let blue = UInt8((index * 71 + 128) % 255)
            try writeRGBA8PNG(
                to: url,
                width: 2,
                height: 2,
                pixels: [
                    red, green, blue, 255, red, green, blue, 255,
                    red, green, blue, 255, red, green, blue, 255
                ]
            )
            references.append(TextureReference.file(url, colorEncoding: .linear))
        }

        let atlas = MetalPathTracerTextureAtlas(device: device)
        let frame = try XCTUnwrap(atlas.frame(for: references, allowsSynchronousBuild: true))

        XCTAssertTrue(atlas.isReady(for: references))
        XCTAssertEqual(frame.regionCount, textureCount)
        XCTAssertGreaterThan(atlas.memoryByteCount, textureCount * 4 * MemoryLayout<Float16>.stride)
        XCTAssertEqual(atlas.rebuildCount, 1)
    }

    @MainActor
    func testTextureAtlasBuildsGeneratedTextureReferences() throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal device unavailable")
        }
        let textureAsset = TextureAsset.rgba8Unorm(
            width: 2,
            height: 2,
            bytes: [
                255, 0, 0, 255, 0, 255, 0, 255,
                0, 0, 255, 255, 255, 255, 255, 255
            ]
        )
        let reference = TextureReference.generated(textureAsset, colorEncoding: .linear)
        let atlas = MetalPathTracerTextureAtlas(device: device)

        let frame = try XCTUnwrap(atlas.frame(for: [reference], allowsSynchronousBuild: true))

        XCTAssertTrue(atlas.isReady(for: [reference]))
        XCTAssertEqual(frame.regionCount, 1)
        XCTAssertTrue(isValidAtlasRegion(atlasRegions(in: frame)[0]))
        XCTAssertEqual(atlas.rebuildCount, 1)
    }

    @MainActor
    func testTextureAtlasBuildsGeneratedAndDynamicRGBA16FloatReferences() throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal device unavailable")
        }
        func bytes(_ values: [Float16]) -> [UInt8] {
            values.withUnsafeBytes { Array($0) }
        }

        let generatedAsset = TextureAsset(
            width: 1,
            height: 1,
            pixelFormat: .rgba16Float,
            bytes: bytes([2, 0.5, 0.25, 1]))
        let dynamicAsset = DynamicTextureAsset(
            width: 1,
            height: 1,
            pixelFormat: .rgba16Float,
            mipmapped: false,
            initialBytes: bytes([0.5, 1, 2, 0.75]))
        let references: [TextureReference] = [
            .generated(generatedAsset, colorEncoding: .linear),
            .dynamic(dynamicAsset, colorEncoding: .sRGB).pinDynamicTextureForRenderFrame(),
        ]
        let atlas = MetalPathTracerTextureAtlas(device: device)
        let frame = try XCTUnwrap(atlas.frame(
            for: references,
            allowsSynchronousBuild: true))

        let linearHDR = atlasPixel(in: frame, referenceIndex: 0)
        XCTAssertEqual(linearHDR.x, 2, accuracy: 0.001)
        XCTAssertEqual(linearHDR.y, 0.5, accuracy: 0.001)
        XCTAssertEqual(linearHDR.z, 0.25, accuracy: 0.001)
        XCTAssertEqual(linearHDR.w, 1, accuracy: 0.001)

        let decodedSRGB = atlasPixel(in: frame, referenceIndex: 1)
        XCTAssertEqual(decodedSRGB.x, ColorEncoding.sRGB.decodeToLinear(0.5), accuracy: 0.001)
        XCTAssertEqual(decodedSRGB.y, 1, accuracy: 0.001)
        XCTAssertEqual(decodedSRGB.z, 1, accuracy: 0.001)
        XCTAssertEqual(decodedSRGB.w, 0.75, accuracy: 0.001)

        XCTAssertTrue(dynamicAsset.replaceSlice(bytes([0.25, 0.5, 0.75, 0.125])))
        let updatedReference = TextureReference.dynamic(
            dynamicAsset,
            colorEncoding: .sRGB).pinDynamicTextureForRenderFrame()
        let updatedFrame = try XCTUnwrap(atlas.frame(
            for: [updatedReference],
            allowsSynchronousBuild: true))
        let updatedSRGB = atlasPixel(in: updatedFrame, referenceIndex: 0)
        XCTAssertEqual(updatedSRGB.x, ColorEncoding.sRGB.decodeToLinear(0.25), accuracy: 0.001)
        XCTAssertEqual(updatedSRGB.y, ColorEncoding.sRGB.decodeToLinear(0.5), accuracy: 0.001)
        XCTAssertEqual(updatedSRGB.z, ColorEncoding.sRGB.decodeToLinear(0.75), accuracy: 0.001)
        XCTAssertEqual(updatedSRGB.w, 0.125, accuracy: 0.001)
    }

    func testPathTracerShaderUsesTextureAtlasInsteadOfStaticTextureArray() throws {
        let source = try pathTracerShaderSource()

        XCTAssertTrue(source.contains("PathTracerTextureRegion"))
        XCTAssertFalse(source.contains("array<texture2d<float>"))
        XCTAssertFalse(source.contains("previewMaxMaterialTextures"))
    }

    func testRendererMaterialSamplersUseAnisotropicFiltering() throws {
        let metalSourcesURL = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent("Sources/Metal")
        let pipelineSource = try String(
            contentsOf: metalSourcesURL.appendingPathComponent("MetalPipelineFactory.swift"),
            encoding: .utf8
        )
        let pathTracerSource = try String(
            contentsOf: metalSourcesURL.appendingPathComponent("MetalPathTracerPass.swift"),
            encoding: .utf8
        )

        XCTAssertTrue(pipelineSource.contains("descriptor.maxAnisotropy = 8"))
        XCTAssertTrue(pathTracerSource.contains("descriptor.maxAnisotropy = 8"))
    }

    func testPathTracerShaderClampsFirefliesAndAddsSmallBloom() throws {
        let source = try pathTracerShaderSource()

        XCTAssertTrue(source.contains("preview_firefly_clamp"))
        // Both backends accumulate through the shared `preview_accumulate_pixel`, so the sample-path
        // firefly clamp appears once (it was duplicated per-kernel before the SceneQuery consolidation).
        // The cap is measured after the exposure (`viewOptions.x`).
        XCTAssertEqual(source.components(separatedBy: "color = preview_firefly_clamp(color, uniforms.viewOptions.x);").count - 1, 1)
        XCTAssertTrue(source.contains("preview_bloom_extract"))
        XCTAssertTrue(source.contains("resolvedColor += bloomColor"))
    }

    func testPathTracerShaderWritesMotionVectorAOV() throws {
        let source = try pathTracerShaderSource()

        // The shared sample path exports the motion-vector AOV (keystone for temporal/MetalFX). Both
        // kernels bind it at texture index 4, and the write appears once in `preview_accumulate_pixel`.
        XCTAssertTrue(source.contains("texture2d<float, access::write> motion [[texture(4)]]"))
        XCTAssertEqual(source.components(separatedBy: "motion.write(").count - 1, 1)
    }

    func testPathTracerShaderReadsRussianRouletteStartFromUniforms() throws {
        let source = try pathTracerShaderSource()

        // RR start is configured via RendererPathTracerSettings and packed into viewOptions.w; the shader
        // must read it from the uniform, not the old hardcoded constant.
        XCTAssertTrue(source.contains("uniforms.viewOptions.w"))
        XCTAssertFalse(source.contains("const uint russianRouletteStart = 2u"))
    }

    @MainActor
    func testEmissiveImportanceSamplingWeightsByPower() {
        func emitter(_ radiance: Float, area: Float) -> GPUPathTracerEmissiveLight {
            GPUPathTracerEmissiveLight(
                v0: .zero, v1: .zero, v2: .zero,
                emissionAndArea: SIMD4<Float>(radiance, radiance, radiance, area))
        }
        // A bright/large emitter and a dim/small one: selection should favour the brighter.
        var lights = [emitter(10, area: 2), emitter(1, area: 0.5)]
        MetalPathTracerPass.assignEmissiveImportanceSampling(to: &lights)

        let p0 = MetalPathTracerPass.relativeLuminance(10, 10, 10) * 2
        let p1 = MetalPathTracerPass.relativeLuminance(1, 1, 1) * 0.5
        let total = p0 + p1

        // Selection pdfs (v1.w) are power-proportional and sum to 1; the brighter emitter wins.
        XCTAssertEqual(lights[0].v1.w, p0 / total, accuracy: 1e-5)
        XCTAssertEqual(lights[1].v1.w, p1 / total, accuracy: 1e-5)
        XCTAssertEqual(lights[0].v1.w + lights[1].v1.w, 1, accuracy: 1e-5)
        XCTAssertGreaterThan(lights[0].v1.w, lights[1].v1.w)

        // CDF (v0.w) is monotonic and clamped to exactly 1 at the last bucket.
        XCTAssertEqual(lights[0].v0.w, p0 / total, accuracy: 1e-5)
        XCTAssertEqual(lights[1].v0.w, 1)
        XCTAssertLessThan(lights[0].v0.w, lights[1].v0.w)

        // Total power is broadcast so the BSDF-hit MIS weight can recompute any emitter's pdf.
        XCTAssertEqual(lights[0].v2.w, total, accuracy: 1e-4)
        XCTAssertEqual(lights[1].v2.w, total, accuracy: 1e-4)
    }

    /// The Walker alias table (aliasData) must reproduce the exact per-emitter selection pdfs (v1.w) when
    /// sampled with the same logic the GPU uses: bucket = floor(u0 * n); keep bucket if u1 < q, else alias.
    /// This is the O(1) drop-in for the O(n) CDF scan — variance-identical, so the marginal selection
    /// distribution must match to floating-point precision.
    @MainActor
    func testEmissiveAliasTableReproducesSelectionPdfs() {
        func emitter(_ radiance: Float, area: Float) -> GPUPathTracerEmissiveLight {
            GPUPathTracerEmissiveLight(
                v0: .zero, v1: .zero, v2: .zero,
                emissionAndArea: SIMD4<Float>(radiance, radiance, radiance, area))
        }
        // A skewed mix of emitter powers (the case an alias table must get exactly right).
        var lights = [
            emitter(20, area: 3), emitter(1, area: 0.2), emitter(5, area: 1),
            emitter(0.5, area: 2), emitter(8, area: 0.7)
        ]
        MetalPathTracerPass.assignEmissiveImportanceSampling(to: &lights)
        let n = lights.count

        // Analytically integrate the GPU alias-sample probability of picking each emitter j:
        //   P(j) = (1/n) * q_j  +  sum over buckets b whose alias is j of (1/n) * (1 - q_b).
        var probability = [Float](repeating: 0, count: n)
        for b in 0..<n {
            let q = lights[b].aliasData.y
            probability[b] += (1.0 / Float(n)) * q
            let aliasIndex = Int(lights[b].aliasData.x)
            probability[aliasIndex] += (1.0 / Float(n)) * (1 - q)
        }
        for j in 0..<n {
            XCTAssertEqual(probability[j], lights[j].v1.w, accuracy: 1e-5,
                "alias-table selection probability for emitter \(j) must equal its power-proportional pdf")
        }
        XCTAssertEqual(probability.reduce(0, +), 1, accuracy: 1e-5)
    }

    func testPathTracerShaderUsesPowerWeightedEmissiveSelection() throws {
        let source = try pathTracerShaderSource()

        // NEE must select emitters power-proportionally: the O(1) Walker alias table
        // (pt_sample_emitter_alias) and weight by the stored selection pdf (light.v1.w), not uniformly.
        XCTAssertTrue(source.contains("pt_sample_emitter_alias"))
        XCTAssertTrue(source.contains("light.v1.w"))
    }

    @MainActor
    func testGPUPathTracerRendersWithConfiguredRussianRouletteStart() throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal device unavailable")
        }
        let library = try makeAtomicBaseLibrary(device: device)
        let queue = try XCTUnwrap(device.makeCommandQueue())
        let resourceCache = MetalResourceCache(device: device)
        let snapshot = try makePreviewParitySnapshot()

        // Both an aggressive (early) and a deep RR start must drive the uniform path without error.
        for startBounce in [1, 8] {
            let pass = MetalPathTracerPass(
                device: device,
                maximumDimension: 16,
                frameSlotCount: 1,
                qualitySettings: RendererPathTracerSettings(maxBounces: 8, russianRouletteStartBounce: startBounce)
            )
            try pass.configure(library: library)
            let commandBuffer = try XCTUnwrap(queue.makeCommandBuffer())
            var stats = RendererStats()
            let frame = pass.render(
                snapshot: snapshot, requestedWidth: 16, requestedHeight: 16,
                exposure: 0, toneMappingMode: .none, frameSlot: 0,
                commandBuffer: commandBuffer, resourceCache: resourceCache, stats: &stats)
            XCTAssertNotNil(frame, "path tracer must render with russianRouletteStartBounce \(startBounce)")
            commandBuffer.commit()
            commandBuffer.waitUntilCompleted()
            XCTAssertEqual(commandBuffer.status, .completed)
            XCTAssertNil(commandBuffer.error)
        }
    }

    @MainActor
    func testPathTracerDepthPipelineCanEncodeDepthTexture() throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal device unavailable")
        }
        let queue = try XCTUnwrap(device.makeCommandQueue())
        let library = try makeAtomicBaseLibrary(device: device)
        let pipeline = try MetalPipelineFactory.makePathTracerDepthPipelineState(
            device: device,
            library: library,
            depthPixelFormat: .depth32Float
        )
        let depthState = try XCTUnwrap(MetalPipelineFactory.makeDepthAlwaysWriteState(device: device))

        let attributesDescriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .rgba32Float,
            width: 4,
            height: 4,
            mipmapped: false
        )
        attributesDescriptor.storageMode = .shared
        attributesDescriptor.usage = [.shaderRead]
        let attributes = try XCTUnwrap(device.makeTexture(descriptor: attributesDescriptor))
        let attributePixels = [Float](repeating: -1, count: 4 * 4 * 4)
        attributePixels.withUnsafeBytes { raw in
            attributes.replace(
                region: MTLRegionMake2D(0, 0, 4, 4),
                mipmapLevel: 0,
                withBytes: raw.baseAddress!,
                bytesPerRow: 4 * 4 * MemoryLayout<Float>.stride
            )
        }

        let depthDescriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .depth32Float,
            width: 8,
            height: 8,
            mipmapped: false
        )
        depthDescriptor.storageMode = .private
        depthDescriptor.usage = [.renderTarget]
        let depth = try XCTUnwrap(device.makeTexture(descriptor: depthDescriptor))

        var uniforms = GPUPathTracerUniforms(
            cameraPosition: SIMD4<Float>(0, 0, 0, 0),
            cameraForward: SIMD4<Float>(0, 0, -1, 0),
            cameraRight: SIMD4<Float>(1, 0, 0, 0),
            cameraUp: SIMD4<Float>(0, 1, 0, 0),
            viewport: SIMD4<Float>(4, 4, 1, 1),
            principalPointAndCounts: SIMD4<Float>(0, 0, 0, 0),
            ambient: .zero,
            backgroundZenith: .zero,
            backgroundHorizon: .zero,
            backgroundGround: .zero,
            viewOptions: .zero,
            acceleration: .zero,
            accumulation: .zero,
            viewProjection: matrix_identity_float4x4,
            volumetricParams: .zero,
            volumetricAmbient: .zero,
            volumetricOptions: .zero,
            previousViewProjection: matrix_identity_float4x4,
            samplingParams: .zero,
            restirReuse: .zero,
            cameraLens: .zero,
            environmentLighting: .zero
        )

        let descriptor = MTLRenderPassDescriptor()
        descriptor.depthAttachment.texture = depth
        descriptor.depthAttachment.loadAction = .clear
        descriptor.depthAttachment.storeAction = .store
        descriptor.depthAttachment.clearDepth = 1

        let commandBuffer = try XCTUnwrap(queue.makeCommandBuffer())
        let encoder = try XCTUnwrap(commandBuffer.makeRenderCommandEncoder(descriptor: descriptor))
        encoder.setRenderPipelineState(pipeline)
        encoder.setDepthStencilState(depthState)
        encoder.setFragmentTexture(attributes, index: 0)
        encoder.setFragmentBytes(&uniforms, length: MemoryLayout<GPUPathTracerUniforms>.stride, index: 0)
        encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
        encoder.endEncoding()
        commandBuffer.commit()
        commandBuffer.waitUntilCompleted()

        XCTAssertEqual(commandBuffer.status, .completed)
        XCTAssertNil(commandBuffer.error)
    }

    @MainActor
    func testGPUPathTracerExportsZeroedMotionVectorAOV() throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal device unavailable")
        }
        let library = try makeAtomicBaseLibrary(device: device)
        let queue = try XCTUnwrap(device.makeCommandQueue())
        let resourceCache = MetalResourceCache(device: device)
        let snapshot = try makePreviewParitySnapshot()
        let width = 8
        let height = 8

        let pass = MetalPathTracerPass(
            device: device,
            maximumDimension: max(width, height),
            frameSlotCount: 1,
            qualitySettings: RendererPathTracerSettings(upscalerMode: .temporalDenoised)
        )
        try pass.configure(library: library)

        // First render allocates and populates the motion-vector AOV.
        let firstBuffer = try XCTUnwrap(queue.makeCommandBuffer())
        var stats = RendererStats()
        let firstFrame = try XCTUnwrap(pass.render(
            snapshot: snapshot, requestedWidth: width, requestedHeight: height,
            exposure: 0, toneMappingMode: .none, frameSlot: 0,
            commandBuffer: firstBuffer, resourceCache: resourceCache, stats: &stats))
        let motion = try XCTUnwrap(firstFrame.motionTexture, "GPU path tracer must export a motion-vector AOV")
        XCTAssertEqual(motion.pixelFormat, .rg16Float)
        XCTAssertEqual(motion.width, width)
        XCTAssertEqual(motion.height, height)

        // Seed a non-zero sentinel into the same cached texture so a passing read-back proves the
        // megakernel actually wrote texture index 4 (catches a mis-bound AOV), not that it is zero-init.
        let componentCount = width * height * 2
        let bytesPerRow = width * 2 * MemoryLayout<Float16>.stride
        let sentinel = [Float16](repeating: Float16(987), count: componentCount)
        let sentinelBuffer = try XCTUnwrap(device.makeBuffer(
            bytes: sentinel,
            length: componentCount * MemoryLayout<Float16>.stride,
            options: .storageModeShared))
        let seedBlit = try XCTUnwrap(firstBuffer.makeBlitCommandEncoder())
        seedBlit.copy(
            from: sentinelBuffer,
            sourceOffset: 0,
            sourceBytesPerRow: bytesPerRow,
            sourceBytesPerImage: componentCount * MemoryLayout<Float16>.stride,
            sourceSize: MTLSize(width: width, height: height, depth: 1),
            to: motion,
            destinationSlice: 0,
            destinationLevel: 0,
            destinationOrigin: MTLOrigin(x: 0, y: 0, z: 0))
        seedBlit.endEncoding()
        firstBuffer.commit()
        firstBuffer.waitUntilCompleted()
        XCTAssertNil(firstBuffer.error)

        // Second render reuses the cached texture; the kernel must overwrite the sentinel with zero.
        let secondBuffer = try XCTUnwrap(queue.makeCommandBuffer())
        let secondFrame = try XCTUnwrap(pass.render(
            snapshot: snapshot, requestedWidth: width, requestedHeight: height,
            exposure: 0, toneMappingMode: .none, frameSlot: 0,
            commandBuffer: secondBuffer, resourceCache: resourceCache, stats: &stats))
        XCTAssertEqual(
            ObjectIdentifier(try XCTUnwrap(secondFrame.motionTexture) as AnyObject),
            ObjectIdentifier(motion as AnyObject))

        let readback = try XCTUnwrap(device.makeBuffer(
            length: componentCount * MemoryLayout<Float16>.stride,
            options: .storageModeShared))
        let readBlit = try XCTUnwrap(secondBuffer.makeBlitCommandEncoder())
        readBlit.copy(
            from: motion,
            sourceSlice: 0,
            sourceLevel: 0,
            sourceOrigin: MTLOrigin(x: 0, y: 0, z: 0),
            sourceSize: MTLSize(width: width, height: height, depth: 1),
            to: readback,
            destinationOffset: 0,
            destinationBytesPerRow: bytesPerRow,
            destinationBytesPerImage: componentCount * MemoryLayout<Float16>.stride)
        readBlit.endEncoding()
        secondBuffer.commit()
        secondBuffer.waitUntilCompleted()
        XCTAssertNil(secondBuffer.error)

        let components = readback.contents().bindMemory(to: Float16.self, capacity: componentCount)
        for index in 0..<componentCount {
            XCTAssertEqual(
                Float(components[index]), 0, accuracy: 1e-4,
                "static-camera motion vectors must be zero (kernel must overwrite the sentinel)")
        }
    }

    @MainActor
    func testMetalFXSpatialUpscalerEncodesUpscaledFrameOnDevice() throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal device unavailable")
        }
        #if canImport(MetalFX)
        guard MTLFXSpatialScalerDescriptor.supportsDevice(device) else {
            throw XCTSkip("MetalFX spatial scaler unsupported on this device")
        }
        // The keystone signal: with the kill switch lifted, MetalFX spatial must actually encode an
        // upscaled frame on this hardware — settling the old "needs a motion texture" claim on-device.
        XCTAssertTrue(MetalSpatialUpscaler.canEncodeCurrentPreviewSpatialUpscale)

        let queue = try XCTUnwrap(device.makeCommandQueue())
        let upscaler = MetalSpatialUpscaler(device: device)
        let sourceWidth = 32
        let sourceHeight = 18
        let outputWidth = 64
        let outputHeight = 36

        // Non-black rgba16Float source (the format the resolve pass already produces).
        let sourceDescriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .rgba16Float, width: sourceWidth, height: sourceHeight, mipmapped: false)
        sourceDescriptor.storageMode = .private
        sourceDescriptor.usage = [.shaderRead, .shaderWrite]
        let source = try XCTUnwrap(device.makeTexture(descriptor: sourceDescriptor))

        let sourceComponentCount = sourceWidth * sourceHeight * 4
        let sourcePixels = [Float16](repeating: Float16(0.5), count: sourceComponentCount)
        let sourceStaging = try XCTUnwrap(device.makeBuffer(
            bytes: sourcePixels,
            length: sourceComponentCount * MemoryLayout<Float16>.stride,
            options: .storageModeShared))

        let commandBuffer = try XCTUnwrap(queue.makeCommandBuffer())
        let seedBlit = try XCTUnwrap(commandBuffer.makeBlitCommandEncoder())
        seedBlit.copy(
            from: sourceStaging,
            sourceOffset: 0,
            sourceBytesPerRow: sourceWidth * 4 * MemoryLayout<Float16>.stride,
            sourceBytesPerImage: sourceComponentCount * MemoryLayout<Float16>.stride,
            sourceSize: MTLSize(width: sourceWidth, height: sourceHeight, depth: 1),
            to: source,
            destinationSlice: 0,
            destinationLevel: 0,
            destinationOrigin: MTLOrigin(x: 0, y: 0, z: 0))
        seedBlit.endEncoding()

        let upscaled = try XCTUnwrap(
            upscaler.encodeSpatialUpscale(
                sourceTexture: source,
                sourceWidth: sourceWidth,
                sourceHeight: sourceHeight,
                outputWidth: outputWidth,
                outputHeight: outputHeight,
                mode: .spatial,
                commandBuffer: commandBuffer),
            "MetalFX spatial must encode now that the kill switch is lifted")
        XCTAssertEqual(upscaled.width, outputWidth)
        XCTAssertEqual(upscaled.height, outputHeight)
        XCTAssertEqual(upscaled.texture.width, outputWidth)
        XCTAssertEqual(upscaled.texture.height, outputHeight)

        let readback = try makeReadbackBuffer(for: upscaled.texture, device: device)
        encodeReadback(from: upscaled.texture, into: readback, commandBuffer: commandBuffer)
        commandBuffer.commit()
        commandBuffer.waitUntilCompleted()
        XCTAssertEqual(commandBuffer.status, .completed)
        XCTAssertNil(commandBuffer.error)

        let pixels = unpackRGBA16FloatPixels(from: readback, width: outputWidth, height: outputHeight)
        let center = pixels[outputWidth / 2 + (outputHeight / 2) * outputWidth]
        XCTAssertGreaterThan(center.x, 0.1, "MetalFX must upscale the non-black source into a non-black output")
        #else
        throw XCTSkip("MetalFX unavailable in this build")
        #endif
    }

    func testPathTracerShaderReprojectsMotionAndDepthFromPreviousViewProjection() throws {
        let source = try pathTracerShaderSource()

        // Motion vectors must be reprojected through the previous frame's matrix (real, not the zero
        // stub), and the device-depth AOV must be written — both inputs to the MetalFX temporal scaler.
        XCTAssertTrue(source.contains("uniforms.previousViewProjection"))
        XCTAssertTrue(source.contains("preview_motion_and_depth("))
        XCTAssertTrue(source.contains("depth.write("))
    }

    @MainActor
    func testMetalFXPlainTemporalUpscalerEncodesOnDevice() throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal device unavailable")
        }
        guard MetalTemporalUpscaler.supportsDevice(device) else {
            throw XCTSkip("MetalFX plain temporal scaler unsupported on this device")
        }

        let queue = try XCTUnwrap(device.makeCommandQueue())
        let upscaler = MetalTemporalUpscaler(device: device)
        // Request a >3x ratio (the real Retina case: low-res render → large drawable). MetalFX temporal
        // asserts beyond 3x per dimension, so the wrapper must clamp the scaler output to 3x (96x54).
        let sourceWidth = 32, sourceHeight = 18, outputWidth = 160, outputHeight = 90

        func makeAOV(_ format: MTLPixelFormat) throws -> MTLTexture {
            let descriptor = MTLTextureDescriptor.texture2DDescriptor(
                pixelFormat: format, width: sourceWidth, height: sourceHeight, mipmapped: false)
            descriptor.storageMode = .private
            descriptor.usage = [.shaderRead, .shaderWrite]
            return try XCTUnwrap(device.makeTexture(descriptor: descriptor))
        }
        let color = try makeAOV(.rgba16Float)   // resolved HDR, the format the resolve pass produces
        let depth = try makeAOV(.r32Float)       // device-depth AOV
        let motion = try makeAOV(.rg16Float)     // screen-space motion AOV

        let commandBuffer = try XCTUnwrap(queue.makeCommandBuffer())
        let upscaled = try XCTUnwrap(
            upscaler.encode(
                colorTexture: color,
                depthTexture: depth,
                motionTexture: motion,
                sourceWidth: sourceWidth,
                sourceHeight: sourceHeight,
                outputWidth: outputWidth,
                outputHeight: outputHeight,
                jitterOffset: .zero,
                motionVectorScale: SIMD2<Float>(1, 1),
                resetHistory: true,
                depthReversed: false,
                mode: .temporal,
                commandBuffer: commandBuffer),
            "MetalFX plain temporal must encode color+depth+motion on this hardware")
        // Output is clamped to 3x the input so the >3x request does not trip the runtime assertion.
        XCTAssertEqual(upscaled.texture.width, sourceWidth * 3)
        XCTAssertEqual(upscaled.texture.height, sourceHeight * 3)
        XCTAssertEqual(upscaled.width, sourceWidth * 3)
        XCTAssertEqual(upscaled.height, sourceHeight * 3)

        commandBuffer.commit()
        commandBuffer.waitUntilCompleted()
        XCTAssertEqual(commandBuffer.status, .completed)
        XCTAssertNil(commandBuffer.error)
    }

    @MainActor
    func testTemporalDenoisedUpscalerEncodesRealRenderedFramesOnDevice() throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal device unavailable")
        }
        guard MetalTemporalDenoisedUpscaler.supportsDevice(device) else {
            throw XCTSkip("MetalFX denoised temporal scaler unsupported on this device")
        }
        let library = try makeAtomicBaseLibrary(device: device)
        let queue = try XCTUnwrap(device.makeCommandQueue())
        let resourceCache = MetalResourceCache(device: device)
        let width = 720, height = 536 // match the live path-tracer render size (the app's failing case)
        // A camera that translates each frame so the motion-vector AOV is non-zero — the failing kernel is
        // `flow_splat`, which only exercises the real-motion path (a static snapshot never triggered it).
        // Keep one scene and one mesh identity across all frames. Rebuilding them per iteration changes
        // PathTracerFrameKey.accelerationKey and forces resetHistory=true forever, which would skip the
        // exact temporal-history flow/reprojection path this regression test exists to exercise.
        let scene = Scene(environment: SceneEnvironment(
            background: .color(Vector3(0, 0, 0), colorEncoding: .linear), ambientLight: .none))
        let cameraNode = scene.addCamera(
            position: Vector3(0, 0, 5), lookAt: Vector3(0, 0, 0), fov: 42, far: 20)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        scene.addMesh(
            name: "Cube",
            mesh: Primitives.cube(size: 1.4),
            material: BasicMaterial(color: Vector3(1, 0.3, 0.1))
        )
        func movingSnapshot(cameraX: Float) -> SceneRenderSnapshot {
            cameraNode.position = Vector3(cameraX, 0, 5)
            cameraNode.lookAt(target: Vector3(0, 0, 0))
            return SceneRenderSnapshot.make(scene: scene, camera: camera)
        }

        let pass = MetalPathTracerPass(device: device, maximumDimension: max(width, height), frameSlotCount: 1)
        try pass.configure(library: library)

        // Render a real frame so every G-buffer AOV is populated by the megakernel (this is what the live
        // renderer feeds the denoiser — synthetic textures did not catch the real-pipeline binding error).
        // Run several frames, each rendering AND denoising on ONE command buffer (exactly like the live
        // renderer). The first frame resets history; from the second on the denoiser runs its temporal
        // flow/reprojection passes — which is where the app failed. A single frame did not reproduce it.
        let upscaler = MetalTemporalDenoisedUpscaler(device: device)
        var stats = RendererStats()
        for frameIndex in 0..<3 {
            let commandBuffer = try XCTUnwrap(queue.makeCommandBuffer())
            commandBuffer.addCompletedHandler { _ in } // mirror the renderer's frame command buffer
            let frameSnapshot = movingSnapshot(cameraX: Float(frameIndex) * 0.4)
            let frame = try XCTUnwrap(pass.render(
                snapshot: frameSnapshot, requestedWidth: width, requestedHeight: height,
                exposure: 0, toneMappingMode: .none, frameSlot: 0,
                commandBuffer: commandBuffer, resourceCache: resourceCache, stats: &stats, defersDisplayTransform: true))
            if frameIndex > 0 {
                XCTAssertFalse(
                    frame.resetHistory,
                    "camera-only motion must preserve neural temporal history on frame \(frameIndex)")
            }
            let upscaled = try XCTUnwrap(upscaler.encode(
                colorTexture: frame.texture,
                depthTexture: try XCTUnwrap(frame.depthTexture),
                motionTexture: try XCTUnwrap(frame.motionTexture),
                normalTexture: frame.attributesTexture,
                diffuseAlbedoTexture: try XCTUnwrap(frame.diffuseAlbedoTexture),
                specularAlbedoTexture: try XCTUnwrap(frame.specularAlbedoTexture),
                roughnessTexture: try XCTUnwrap(frame.roughnessTexture),
                sourceWidth: frame.width,
                sourceHeight: frame.height,
                outputWidth: frame.width * 4,
                outputHeight: frame.height * 4,
                jitterOffset: MetalPathTracerPreviewDriver.jitterOffset(sampleIndex: Int(frame.jitterIndex)),
                motionVectorScale: SIMD2<Float>(1, 1),
                resetHistory: frame.resetHistory,
                depthReversed: false,
                worldToViewMatrix: frameSnapshot.camera.viewMatrix.metalSIMD,
                viewToClipMatrix: frameSnapshot.camera.projectionMatrix.metalSIMD,
                mode: .temporalDenoised,
                commandBuffer: commandBuffer),
                "Denoised temporal must encode real frame \(frameIndex) on this hardware")
            commandBuffer.commit()
            commandBuffer.waitUntilCompleted()
            XCTAssertEqual(commandBuffer.status, .completed, "frame \(frameIndex)")
            XCTAssertNil(commandBuffer.error, "frame \(frameIndex)")
            XCTAssertEqual(upscaled.texture.width, frame.width * 3) // clamped to MetalFX's 3x limit
        }
    }

    @MainActor
    func testMetalRTPreviewMatchesGPUComputeSmoke() throws {
        let snapshot = try makePreviewParitySnapshot()
        let size = 32
        let gpuPixels = try assertMetalRTMatchesGPUCompute(
            snapshot: snapshot,
            size: size
        ).gpuPixels

        let centerIndex = (size / 2) + (size / 2) * size
        let gpuCenter = gpuPixels[centerIndex]
        XCTAssertGreaterThan(gpuCenter.x + gpuCenter.y + gpuCenter.z, 0.05)
        XCTAssertGreaterThan(gpuCenter.x, gpuCenter.y)
        XCTAssertGreaterThan(gpuCenter.y, gpuCenter.z)
    }

    @MainActor
    func testMetalRTPreviewMatchesGPUComputeForMultiObjectBaseline() throws {
        let result = try assertMetalRTMatchesGPUCompute(
            snapshot: try makeMultiObjectMetalRTBaselineSnapshot(),
            size: 40,
            meanTolerance: 0.035,
            maximumTolerance: 0.24
        )

        XCTAssertGreaterThan(maximumLuminance(result.gpuPixels), 0.08)
        XCTAssertGreaterThan(backgroundCoverage(in: result.gpuPixels), 0.10)
    }

    @MainActor
    func testMetalRTPreviewMatchesGPUComputeForSpotLightBaseline() throws {
        let result = try assertMetalRTMatchesGPUCompute(
            snapshot: try makeSpotLightMetalRTBaselineSnapshot(),
            size: 36,
            meanTolerance: 0.04,
            maximumTolerance: 0.28
        )

        XCTAssertGreaterThan(maximumLuminance(result.gpuPixels), 0.06)
        XCTAssertGreaterThan(backgroundCoverage(in: result.gpuPixels), 0.20)
    }

    @MainActor
    func testGeometryKeyIgnoresMaterialTextureChanges() throws {
        let firstTexture = TextureReference.file(URL(fileURLWithPath: "/tmp/rt-frame-0.png"), colorEncoding: .sRGB)
        let secondTexture = TextureReference.file(URL(fileURLWithPath: "/tmp/rt-frame-1.png"), colorEncoding: .sRGB)
        let scene = Scene(environment: SceneEnvironment(background: .color(Vector3(0, 0, 0), colorEncoding: .linear)))
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 5), lookAt: Vector3(0, 0, 0), fov: 45, far: 20)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        let material = TextureMaterial(diffuse: firstTexture)
        let mesh = Mesh(vertices: [
            Vertex(position: Vector3(0, 0, 0), color: Vector3(1, 1, 1), uv: Vector2(0, 0)),
            Vertex(position: Vector3(1, 0, 0), color: Vector3(1, 1, 1), uv: Vector2(1, 0)),
            Vertex(position: Vector3(0, 1, 0), color: Vector3(1, 1, 1), uv: Vector2(0, 1))
        ])
        scene.addMesh(name: "Animated texture", mesh: mesh, material: material)

        let firstSnapshot = SceneRenderSnapshot.make(scene: scene, camera: camera)
        material.diffuseTexture = secondTexture
        let secondSnapshot = SceneRenderSnapshot.make(scene: scene, camera: camera)

        XCTAssertEqual(
            PathTracerGeometryKey(snapshot: firstSnapshot),
            PathTracerGeometryKey(snapshot: secondSnapshot)
        )
        XCTAssertNotEqual(
            PathTracerAccelerationKey(snapshot: firstSnapshot),
            PathTracerAccelerationKey(snapshot: secondSnapshot)
        )
    }

    @MainActor
    func testSharedBLASGenerationsPreserveInstanceTransformsAndMaterialsInBothBackends() throws {
        let scene = Scene(environment: SceneEnvironment(background: .color(.zero), ambientLight: .none))
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 5), lookAt: .zero, fov: 45)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        let original = Primitives.cube(size: 0.7)
        var deformed = original
        deformed.mutateVertices { vertices in
            for index in vertices.indices { vertices[index].position.y *= 1.25 }
        }
        let colors = [Vector3(1, 0, 0), Vector3(0, 1, 0), Vector3(0, 0, 1), Vector3(1, 1, 0)]
        for index in 0..<4 {
            let material = BasicMaterial(color: .zero, colorEncoding: .linear)
            material.emissionColor = colors[index]
            material.emissionStrength = 1
            scene.addMesh(name: "Shared generation \(index)", mesh: index.isMultiple(of: 2) ? original : deformed,
                material: material, position: Vector3(index % 2 == 0 ? -0.8 : 0.8, index < 2 ? -0.8 : 0.8, 0),
                rotation: Vector3(0, 0, Float(index) * 0.1))
        }
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        try XCTSkipUnless(device.supportsRaytracing, "Hardware ray tracing unavailable")
        let library = try makeAtomicBaseLibrary(device: device)
        let shared = SceneRenderSnapshot.make(scene: scene, camera: camera)
        let hardware = try renderPreviewPixels(backend: .hardware, snapshot: shared, width: 64, height: 64,
                                              device: device, library: library)
        let compute = try renderPreviewPixels(backend: .compute, snapshot: shared, width: 64, height: 64,
                                             device: device, library: library)
        // The unshared reference forces one distinct BLAS allocation per instance.
        // Same authored geometry/material/transform and pixel seeds must produce identical HW pixels.
        for node in scene.root.children {
            guard let component = node.getComponent(MeshComponent.self) else { continue }
            component.mesh = Mesh(vertices: component.mesh.vertices, indices: component.mesh.indices)
        }
        let unshared = try renderPreviewPixels(backend: .hardware,
            snapshot: SceneRenderSnapshot.make(scene: scene, camera: camera), width: 64, height: 64,
            device: device, library: library)
        XCTAssertEqual(hardware, unshared)
        // Different traversal backends can disagree at individual silhouette pixels. Keep an image
        // mean comparison separate from the exact shared/unshared hardware regression above.
        let meanDifference = zip(compute, hardware).reduce(Float(0)) { sum, pair in
            sum + abs(pair.0.x - pair.1.x) + abs(pair.0.y - pair.1.y) + abs(pair.0.z - pair.1.z)
        } / Float(hardware.count)
        XCTAssertLessThan(meanDifference, 0.025)
        // Parity alone could pass if both paths were blank: each distinct instance material must appear.
        for color in colors {
            let expected = SIMD3<Float>(color.x, color.y, color.z)
            for image in [compute, hardware] {
                let matches = image.filter { simd_length(SIMD3<Float>($0.x, $0.y, $0.z) - expected) < 0.1 }.count
                XCTAssertGreaterThan(matches, 8, "Each placed instance must contribute its emissive color")
            }
        }
    }

    private enum PreviewParityBackend {
        case compute
        case hardware
    }

    @MainActor
    private func assertMetalRTMatchesGPUCompute(
        snapshot: SceneRenderSnapshot,
        size: Int,
        meanTolerance: Float = 0.025,
        maximumTolerance: Float = 0.20,
        file: StaticString = #filePath,
        line: UInt = #line
    ) throws -> (gpuPixels: [SIMD4<Float>], metalRTPixels: [SIMD4<Float>]) {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal device unavailable")
        }
        try XCTSkipIf(!device.supportsRaytracing, "Metal ray tracing is unavailable on this device")

        let library = try makeAtomicBaseLibrary(device: device)
        let gpuPixels = try renderPreviewPixels(
            backend: .compute,
            snapshot: snapshot,
            width: size,
            height: size,
            device: device,
            library: library
        )
        let metalRTPixels = try renderPreviewPixels(
            backend: .hardware,
            snapshot: snapshot,
            width: size,
            height: size,
            device: device,
            library: library
        )

        XCTAssertEqual(gpuPixels.count, metalRTPixels.count, file: file, line: line)
        var totalDifference: Float = 0
        var maximumDifference: Float = 0
        for (gpuPixel, metalRTPixel) in zip(gpuPixels, metalRTPixels) {
            let difference = abs(gpuPixel.x - metalRTPixel.x)
                + abs(gpuPixel.y - metalRTPixel.y)
                + abs(gpuPixel.z - metalRTPixel.z)
            totalDifference += difference
            maximumDifference = max(maximumDifference, difference)
        }
        let meanDifference = totalDifference / Float(max(gpuPixels.count, 1))
        XCTAssertLessThan(meanDifference, meanTolerance, file: file, line: line)
        XCTAssertLessThan(maximumDifference, maximumTolerance, file: file, line: line)

        return (gpuPixels, metalRTPixels)
    }

    // MARK: - Quality / convergence harness (Tier 1 foundation)

    /// Bench/quality harness: render a fixture at increasing sample counts and check that error vs a
    /// converged reference falls. This is the measurable foundation every later RT/PT (and raster GI)
    /// feature is evaluated against — it keeps "did this help?" a number, not a guess.
    @MainActor
    func testQualityHarnessMeasuresConvergence() throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal device unavailable")
        }
        let library = try makeAtomicBaseLibrary(device: device)
        let snapshot = try makeConvergenceFixtureSnapshot()
        let width = 24, height = 24

        let reference = try renderAccumulatedPixels(
            backend: .compute, snapshot: snapshot, width: width, height: height, samples: 128,
            device: device, library: library)
        let low = try renderAccumulatedPixels(
            backend: .compute, snapshot: snapshot, width: width, height: height, samples: 2,
            device: device, library: library)
        let high = try renderAccumulatedPixels(
            backend: .compute, snapshot: snapshot, width: width, height: height, samples: 32,
            device: device, library: library)

        let errLow = convergenceError(low, vs: reference)
        let errHigh = convergenceError(high, vs: reference)

        // The fixture has real Monte Carlo noise (interreflection), and accumulating samples must move
        // the image toward the reference. Deterministic seeds make this stable, not flaky.
        XCTAssertGreaterThan(errLow, 0.0, "fixture must carry Monte Carlo noise to measure")
        XCTAssertLessThan(errHigh, errLow, "more samples must reduce error vs the converged reference")
    }

    @MainActor
    func testTemporalModeKeepsConvergingPastSixteenSamples() throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal device unavailable")
        }
        let library = try makeAtomicBaseLibrary(device: device)
        let snapshot = try makeConvergenceFixtureSnapshot()
        let width = 24, height = 24

        let reference = try renderAccumulatedPixels(
            backend: .compute, snapshot: snapshot, width: width, height: height, samples: 160,
            device: device, library: library)
        // Temporal mode drives jitter + RNG seed off the free-running counter (1 spp/frame to isolate it).
        let temporal = RendererPathTracerSettings(upscalerMode: .temporal, temporalSamplesPerFrame: 1)
        let err16 = convergenceError(try renderAccumulatedPixels(
            backend: .compute, snapshot: snapshot, width: width, height: height, samples: 16,
            device: device, library: library, settings: temporal), vs: reference)
        let err96 = convergenceError(try renderAccumulatedPixels(
            backend: .compute, snapshot: snapshot, width: width, height: height, samples: 96,
            device: device, library: library, settings: temporal), vs: reference)

        // Convergence must continue well past 16 samples. A bug that cycled the seed (e.g. %16) would cap
        // the noise floor near 16 distinct realizations, making err96 ≈ err16 — this catches that.
        XCTAssertLessThan(err96, err16 * 0.7, "temporal jitter/seed index must stay free-running (unbounded)")
    }

    /// A diffuse floor + a saturated cube under a point light: color-bleed interreflection gives a clear
    /// convergence signal (direct light is clean via NEE; the indirect bounce is what converges).
    @MainActor
    private func makeConvergenceFixtureSnapshot() throws -> SceneRenderSnapshot {
        let scene = Scene(environment: SceneEnvironment(
            background: .color(Vector3(0, 0, 0), colorEncoding: .linear),
            ambientLight: .none))
        let cameraNode = scene.addCamera(position: Vector3(3, 2.5, 3), lookAt: Vector3(0, 0.5, 0), fov: 45, far: 50)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        scene.addMesh(
            name: "Floor", mesh: Primitives.plane(width: 8, depth: 8),
            material: BasicMaterial(color: Vector3(0.8, 0.8, 0.8), colorEncoding: .linear))
        scene.addMesh(
            name: "Cube", mesh: Primitives.cube(size: 1),
            material: BasicMaterial(color: Vector3(0.9, 0.1, 0.1), colorEncoding: .linear),
            position: Vector3(0, 0.5, 0))
        scene.addLight(type: .point, color: Vector3(1, 1, 1), intensity: 30, range: 40, position: Vector3(2.5, 4, 2.5))
        return SceneRenderSnapshot.make(scene: scene, camera: camera)
    }

    /// A bright emissive area light hovering over a diffuse floor — the direct lighting RIS improves
    /// (it resamples the emitter sample point ∝ contribution instead of sampling the area uniformly).
    @MainActor
    private func makeEmissiveAreaLightSnapshot() throws -> SceneRenderSnapshot {
        let scene = Scene(environment: SceneEnvironment(
            background: .color(Vector3(0, 0, 0), colorEncoding: .linear), ambientLight: .none))
        let cameraNode = scene.addCamera(position: Vector3(0, 2.5, 3.5), lookAt: Vector3(0, 0, 0), fov: 50, far: 30)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        scene.addMesh(name: "Floor", mesh: Primitives.plane(width: 10, depth: 10),
                      material: BasicMaterial(color: Vector3(1, 1, 1), colorEncoding: .linear))
        let emitter = BasicMaterial(color: Vector3(0, 0, 0), colorEncoding: .linear)
        emitter.surface.emissionColor = Vector3(1, 1, 1)
        emitter.surface.emissionStrength = 8
        let emitterMesh = Mesh(vertices: [
            Vertex(position: Vector3(-0.75, 2, -0.75), color: Vector3(1, 1, 1), uv: Vector2(0, 0)),
            Vertex(position: Vector3(0.75, 2, -0.75), color: Vector3(1, 1, 1), uv: Vector2(1, 0)),
            Vertex(position: Vector3(-0.75, 2, 0.75), color: Vector3(1, 1, 1), uv: Vector2(0, 1)),
            Vertex(position: Vector3(0.75, 2, -0.75), color: Vector3(1, 1, 1), uv: Vector2(1, 0)),
            Vertex(position: Vector3(0.75, 2, 0.75), color: Vector3(1, 1, 1), uv: Vector2(1, 1)),
            Vertex(position: Vector3(-0.75, 2, 0.75), color: Vector3(1, 1, 1), uv: Vector2(0, 1))
        ])
        scene.addMesh(name: "Emitter", mesh: emitterMesh, material: emitter)
        return SceneRenderSnapshot.make(scene: scene, camera: camera)
    }

    @MainActor
    func testRestirReducesVarianceWithMoreCandidates() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal device unavailable") }
        let library = try makeAtomicBaseLibrary(device: device)
        let snapshot = try makeEmissiveAreaLightSnapshot()
        let width = 24, height = 24

        // Converged RIS reference (RIS is unbiased; its expectation does not depend on candidate count).
        // We compare RIS-vs-RIS rather than RIS-vs-NEE because the #6 balance-MIS NEE has a separate
        // emissive-energy bug (it converges ~lower than the textbook full-light-sampling value).
        let reference = try renderAccumulatedPixels(
            backend: .compute, snapshot: snapshot, width: width, height: height, samples: 256,
            device: device, library: library,
            settings: RendererPathTracerSettings(lightSampling: .restir, restirCandidateCount: 16))

        let err1 = convergenceError(try renderAccumulatedPixels(
            backend: .compute, snapshot: snapshot, width: width, height: height, samples: 4,
            device: device, library: library,
            settings: RendererPathTracerSettings(lightSampling: .restir, restirCandidateCount: 1)), vs: reference)
        let err16 = convergenceError(try renderAccumulatedPixels(
            backend: .compute, snapshot: snapshot, width: width, height: height, samples: 4,
            device: device, library: library,
            settings: RendererPathTracerSettings(lightSampling: .restir, restirCandidateCount: 16)), vs: reference)

        XCTAssertGreaterThan(err1, 0.0, "fixture must carry direct-lighting noise to measure")
        XCTAssertLessThan(err16, err1, "more RIS candidates must reduce direct-lighting variance at equal samples")
    }

    /// A large emitter close above the floor — subtends a big solid angle, so even BSDF sampling (no NEE)
    /// converges at feasible sample counts, giving an independent energy ground truth.
    @MainActor
    private func makeLargeEmitterSnapshot() throws -> SceneRenderSnapshot {
        let scene = Scene(environment: SceneEnvironment(
            background: .color(Vector3(0, 0, 0), colorEncoding: .linear), ambientLight: .none))
        let cameraNode = scene.addCamera(position: Vector3(2.4, 1.0, 2.4), lookAt: Vector3(0, 0, 0), fov: 55, far: 30)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        scene.addMesh(name: "Floor", mesh: Primitives.plane(width: 4, depth: 4),
                      material: BasicMaterial(color: Vector3(1, 1, 1), colorEncoding: .linear))
        let emitter = BasicMaterial(color: Vector3(0, 0, 0), colorEncoding: .linear)
        emitter.surface.emissionColor = Vector3(1, 1, 1)
        emitter.surface.emissionStrength = 1 // low, so no sample trips the firefly clamp (clean energy compare)
        let emitterMesh = Mesh(vertices: [
            Vertex(position: Vector3(-1.5, 1.5, -1.5), color: Vector3(1, 1, 1), uv: Vector2(0, 0)),
            Vertex(position: Vector3(1.5, 1.5, -1.5), color: Vector3(1, 1, 1), uv: Vector2(1, 0)),
            Vertex(position: Vector3(-1.5, 1.5, 1.5), color: Vector3(1, 1, 1), uv: Vector2(0, 1)),
            Vertex(position: Vector3(1.5, 1.5, -1.5), color: Vector3(1, 1, 1), uv: Vector2(1, 0)),
            Vertex(position: Vector3(1.5, 1.5, 1.5), color: Vector3(1, 1, 1), uv: Vector2(1, 1)),
            Vertex(position: Vector3(-1.5, 1.5, 1.5), color: Vector3(1, 1, 1), uv: Vector2(0, 1))
        ])
        scene.addMesh(name: "Emitter", mesh: emitterMesh, material: emitter)
        return SceneRenderSnapshot.make(scene: scene, camera: camera)
    }

    @MainActor
    func testRestirIsUnbiasedAcrossCandidateCounts() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal device unavailable") }
        let library = try makeAtomicBaseLibrary(device: device)
        let snapshot = try makeLargeEmitterSnapshot()
        let width = 24, height = 24

        func meanLuminance(_ pixels: [SIMD4<Float>]) -> Float {
            guard !pixels.isEmpty else { return 0 }
            var sum: Float = 0
            for p in pixels { sum += p.x * 0.2126 + p.y * 0.7152 + p.z * 0.0722 }
            return sum / Float(pixels.count)
        }

        // RIS is unbiased: its expected value does not depend on the candidate count, so the converged
        // M=1 and M=16 images must agree (only their variance differs). M=1 is algebraically the textbook
        // full-light-sampling estimator, so this also pins RIS to the correct energy. `.restir` uses
        // temporal reservoir reuse by default, so this also validates the temporal combine is unbiased
        // (the NEE≡RIS assertion below would fail on the old reprojection bug).
        let mean1 = meanLuminance(try renderAccumulatedPixels(
            backend: .compute, snapshot: snapshot, width: width, height: height, samples: 256,
            device: device, library: library,
            settings: RendererPathTracerSettings(lightSampling: .restir, restirCandidateCount: 1)))
        let mean16 = meanLuminance(try renderAccumulatedPixels(
            backend: .compute, snapshot: snapshot, width: width, height: height, samples: 256,
            device: device, library: library,
            settings: RendererPathTracerSettings(lightSampling: .restir, restirCandidateCount: 16)))
        // The default NEE (binary lobe-split) must agree on energy too: NEE, RIS, and full light sampling
        // are the same estimator's expectation. (This guards the #6 emissive-energy regression — an earlier
        // balance-heuristic MIS here converged ~20% dark.)
        let neeMean = meanLuminance(try renderAccumulatedPixels(
            backend: .compute, snapshot: snapshot, width: width, height: height, samples: 256,
            device: device, library: library, settings: RendererPathTracerSettings(lightSampling: .nee)))

        XCTAssertGreaterThan(mean1, 0.0)
        XCTAssertEqual(mean16, mean1, accuracy: mean1 * 0.04, "RIS must be unbiased across candidate counts")
        // NEE is compared with the 16-candidate reservoir: the one-candidate run converges about 3.6% below both
        // (as it did when NEE's balance weight at a path's last vertex lost light and hid it there).
        XCTAssertEqual(neeMean, mean16, accuracy: mean16 * 0.04, "NEE and RIS must converge to the same energy")
    }


    @MainActor
    func testRestirTemporalReuseIsUnbiasedPerRegion() throws {
        // Temporal reuse must match NEE energy *per region*, not just on the whole-image mean — the
        // reprojection bug (jittered ray + round() reading a neighbour's reservoir) under-lit the diffuse
        // FLOOR ~15% while leaving the bright emitter pixels untouched, so a whole-image mean alone hid it.
        // This guards the reprojection: floor and emitter regions must both agree with NEE.
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal device unavailable") }
        let library = try makeAtomicBaseLibrary(device: device)
        let snapshot = try makeLargeEmitterSnapshot()
        let w = 24, h = 24
        func lum(_ p: SIMD4<Float>) -> Float { p.x * 0.2126 + p.y * 0.7152 + p.z * 0.0722 }

        let nee = try renderAccumulatedPixels(
            backend: .compute, snapshot: snapshot, width: w, height: h, samples: 256,
            device: device, library: library, settings: RendererPathTracerSettings(lightSampling: .nee))
        let temporal = try renderAccumulatedPixels(
            backend: .compute, snapshot: snapshot, width: w, height: h, samples: 256,
            device: device, library: library,
            // Spatial reuse off: this test is a focused guard on the temporal reprojection (unbiased). The
            // biased-clamped spatial-reuse residual is bounded separately by the item-21 energy probe.
            settings: RendererPathTracerSettings(lightSampling: .restir, restirCandidateCount: 1,
                                                  restirTemporalReuse: true, restirSpatialReuse: false))

        var neeFloor: Float = 0, tmpFloor: Float = 0, floorCount = 0
        var neeBright: Float = 0, tmpBright: Float = 0, brightCount = 0
        for i in 0..<nee.count {
            XCTAssertTrue(temporal[i].x.isFinite && temporal[i].y.isFinite && temporal[i].z.isFinite)
            if lum(nee[i]) < 1.0 { neeFloor += lum(nee[i]); tmpFloor += lum(temporal[i]); floorCount += 1 }
            else { neeBright += lum(nee[i]); tmpBright += lum(temporal[i]); brightCount += 1 }
        }
        let fc = Float(max(1, floorCount)), bc = Float(max(1, brightCount))
        XCTAssertGreaterThan(neeFloor / fc, 0.0)
        XCTAssertEqual(tmpFloor / fc, neeFloor / fc, accuracy: neeFloor / fc * 0.05,
                       "temporal reuse must match NEE on the diffuse floor (guards the reprojection bug)")
        XCTAssertEqual(tmpBright / bc, neeBright / bc, accuracy: neeBright / bc * 0.05,
                       "temporal reuse must match NEE on emitter pixels")
    }

    /// Renders `samples` accumulation passes on a single pass instance (the accumulator integrates
    /// across frames with a stable key) and reads back the resolved result.
    @MainActor
    private func renderAccumulatedPixels(
        backend: PreviewParityBackend,
        snapshot: SceneRenderSnapshot,
        width: Int,
        height: Int,
        samples: Int,
        device: MTLDevice,
        library: MTLLibrary,
        settings: RendererPathTracerSettings = RendererPathTracerSettings()
    ) throws -> [SIMD4<Float>] {
        let queue = try XCTUnwrap(device.makeCommandQueue())
        let pass = MetalPathTracerPass(
            device: device, maximumDimension: max(width, height), frameSlotCount: 1, qualitySettings: settings)
        try pass.configure(library: library)
        let resourceCache = MetalResourceCache(device: device)
        let builder = MetalRTAccelerationStructureBuilder(device: device)
        var pixels: [SIMD4<Float>] = []
        let total = max(1, samples)
        for sampleIndex in 0..<total {
            let commandBuffer = try XCTUnwrap(queue.makeCommandBuffer())
            var stats = RendererStats()
            let frame: MetalPathTracerFrame?
            switch backend {
            case .compute:
                frame = pass.render(
                    snapshot: snapshot, requestedWidth: width, requestedHeight: height,
                    exposure: 0, toneMappingMode: .none, frameSlot: 0,
                    commandBuffer: commandBuffer, resourceCache: resourceCache, stats: &stats)
            case .hardware:
                let accel = try XCTUnwrap(builder.makeFrame(snapshot: snapshot, commandBuffer: commandBuffer))
                frame = pass.renderMetalRT(
                    snapshot: snapshot, requestedWidth: width, requestedHeight: height,
                    exposure: 0, toneMappingMode: .none, frameSlot: 0,
                    commandBuffer: commandBuffer, resourceCache: resourceCache,
                    accelerationFrame: accel, stats: &stats)
            }
            let resolved = try XCTUnwrap(frame)
            if sampleIndex == total - 1 {
                let readback = try makeReadbackBuffer(for: resolved.texture, device: device)
                encodeReadback(from: resolved.texture, into: readback, commandBuffer: commandBuffer)
                commandBuffer.commit()
                commandBuffer.waitUntilCompleted()
                pixels = unpackRGBA16FloatPixels(from: readback, width: resolved.width, height: resolved.height)
            } else {
                commandBuffer.commit()
                commandBuffer.waitUntilCompleted()
            }
        }
        return pixels
    }

    /// Convergence/noise metric: RMSE of `image` vs a converged `reference`, normalized by the mean
    /// reference luminance so it reads as a brightness-independent fraction (and does not blow up on the
    /// black background).
    private func convergenceError(_ image: [SIMD4<Float>], vs reference: [SIMD4<Float>]) -> Float {
        guard image.count == reference.count, !image.isEmpty else { return .infinity }
        var squaredSum: Float = 0
        var referenceSum: Float = 0
        var count: Float = 0
        for i in image.indices {
            for channel in 0..<3 {
                let r = reference[i][channel]
                let delta = image[i][channel] - r
                squaredSum += delta * delta
                referenceSum += r
                count += 1
            }
        }
        guard count > 0 else { return .infinity }
        let rmse = (squaredSum / count).squareRoot()
        let mean = referenceSum / count
        return rmse / max(mean, 1e-3)
    }

    @MainActor
    private func renderPreviewPixels(
        backend: PreviewParityBackend,
        snapshot: SceneRenderSnapshot,
        width: Int,
        height: Int,
        device: MTLDevice,
        library: MTLLibrary,
        waitForMaterialTextureAtlas: Bool = false,
        exposure: Float = 0,
        toneMappingMode: RendererToneMappingMode = .none,
        defersDisplayTransform: Bool = false
    ) throws -> [SIMD4<Float>] {
        let queue = try XCTUnwrap(device.makeCommandQueue())
        let pass = MetalPathTracerPass(device: device, maximumDimension: max(width, height), frameSlotCount: 1)
        try pass.configure(library: library)
        let resourceCache = MetalResourceCache(device: device)
        let builder = MetalRTAccelerationStructureBuilder(device: device)
        let maximumAttempts = waitForMaterialTextureAtlas ? 20 : 1
        var latestPixels: [SIMD4<Float>] = []

        for _ in 0..<maximumAttempts {
            let wasAtlasReadyBeforeRender = pass.isMaterialTextureAtlasReady
            let commandBuffer = try XCTUnwrap(queue.makeCommandBuffer())
            var stats = RendererStats()
            let frame: MetalPathTracerFrame?
            switch backend {
            case .compute:
                frame = pass.render(
                    snapshot: snapshot,
                    requestedWidth: width,
                    requestedHeight: height,
                    exposure: exposure,
                    toneMappingMode: toneMappingMode,
                    frameSlot: 0,
                    commandBuffer: commandBuffer,
                    resourceCache: resourceCache,
                    stats: &stats,
                    defersDisplayTransform: defersDisplayTransform
                )
            case .hardware:
                let accelerationFrame = try XCTUnwrap(
                    builder.makeFrame(snapshot: snapshot, commandBuffer: commandBuffer),
                    "Metal RT acceleration frame should build for the parity scene"
                )
                frame = pass.renderMetalRT(
                    snapshot: snapshot,
                    requestedWidth: width,
                    requestedHeight: height,
                    exposure: exposure,
                    toneMappingMode: toneMappingMode,
                    frameSlot: 0,
                    commandBuffer: commandBuffer,
                    resourceCache: resourceCache,
                    accelerationFrame: accelerationFrame,
                    stats: &stats,
                    defersDisplayTransform: defersDisplayTransform
                )
            }

            let resolvedFrame = try XCTUnwrap(frame)
            XCTAssertEqual(resolvedFrame.width, width)
            XCTAssertEqual(resolvedFrame.height, height)
            let readbackBuffer = try makeReadbackBuffer(for: resolvedFrame.texture, device: device)
            encodeReadback(from: resolvedFrame.texture, into: readbackBuffer, commandBuffer: commandBuffer)
            commandBuffer.commit()
            commandBuffer.waitUntilCompleted()
            XCTAssertEqual(commandBuffer.status, .completed)
            XCTAssertNil(commandBuffer.error)
            latestPixels = unpackRGBA16FloatPixels(
                from: readbackBuffer,
                width: resolvedFrame.width,
                height: resolvedFrame.height
            )

            if !waitForMaterialTextureAtlas || wasAtlasReadyBeforeRender {
                return latestPixels
            }
            RunLoop.current.run(until: Date().addingTimeInterval(0.02))
        }

        if waitForMaterialTextureAtlas {
            XCTAssertTrue(pass.isMaterialTextureAtlasReady, "Material texture atlas did not become ready")
        }
        return latestPixels
    }

    @MainActor
    private func renderPreviewFrame(
        pass: MetalPathTracerPass,
        snapshot: SceneRenderSnapshot,
        queue: MTLCommandQueue,
        resourceCache: MetalResourceCache,
        width: Int = 16,
        height: Int = 16
    ) throws {
        let commandBuffer = try XCTUnwrap(queue.makeCommandBuffer())
        var stats = RendererStats()
        let frame = pass.render(
            snapshot: snapshot,
            requestedWidth: width,
            requestedHeight: height,
            exposure: 0,
            toneMappingMode: .none,
            frameSlot: 0,
            commandBuffer: commandBuffer,
            resourceCache: resourceCache,
            stats: &stats
        )
        XCTAssertNotNil(frame)
        commandBuffer.commit()
        commandBuffer.waitUntilCompleted()
        XCTAssertEqual(commandBuffer.status, .completed)
        XCTAssertNil(commandBuffer.error)
    }

    @MainActor
    private func waitForMaterialTextureAtlas(
        pass: MetalPathTracerPass,
        snapshot: SceneRenderSnapshot,
        queue: MTLCommandQueue,
        resourceCache: MetalResourceCache,
        file: StaticString = #filePath,
        line: UInt = #line
    ) throws {
        for _ in 0..<20 {
            if pass.isMaterialTextureAtlasReady {
                return
            }
            RunLoop.current.run(until: Date().addingTimeInterval(0.02))
            try renderPreviewFrame(
                pass: pass,
                snapshot: snapshot,
                queue: queue,
                resourceCache: resourceCache
            )
        }
        XCTFail("Material texture atlas did not become ready", file: file, line: line)
    }

    @MainActor
    private func waitForTextureAtlasScheduledBuildToDrain(
        _ atlas: MetalPathTracerTextureAtlas,
        file: StaticString = #filePath,
        line: UInt = #line
    ) throws {
        for _ in 0..<20 {
            if !atlas.hasScheduledBuild {
                return
            }
            RunLoop.current.run(until: Date().addingTimeInterval(0.02))
        }
        XCTFail("Texture atlas stale scheduled build did not drain", file: file, line: line)
    }

    @MainActor
    private func waitForTextureAtlasReady(
        _ atlas: MetalPathTracerTextureAtlas,
        references: [TextureReference],
        file: StaticString = #filePath,
        line: UInt = #line
    ) throws {
        for _ in 0..<20 {
            if atlas.isReady(for: references) {
                return
            }
            RunLoop.current.run(until: Date().addingTimeInterval(0.02))
            _ = atlas.frame(for: references)
        }
        XCTFail("Texture atlas did not become ready", file: file, line: line)
    }

    private func pathTracerShaderSource() throws -> String {
        let metalSourcesURL = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent("Sources/Metal")
        var sourceURLs = try FileManager.default.contentsOfDirectory(
            at: metalSourcesURL, includingPropertiesForKeys: nil, options: [.skipsHiddenFiles])
            .filter { $0.pathExtension == "metal" && $0.lastPathComponent.hasPrefix("PathTracer") }
            .sorted { $0.lastPathComponent < $1.lastPathComponent }
        let splitDirectory = metalSourcesURL.appendingPathComponent("PathTracer", isDirectory: true)
        if FileManager.default.fileExists(atPath: splitDirectory.path) {
            let splitSources = try FileManager.default.contentsOfDirectory(
                at: splitDirectory, includingPropertiesForKeys: nil, options: [.skipsHiddenFiles])
                .filter { $0.pathExtension == "h" || $0.pathExtension == "metal" }
                .sorted { $0.lastPathComponent < $1.lastPathComponent }
            sourceURLs.append(contentsOf: splitSources)
        }
        return try sourceURLs
            .map { try String(contentsOf: $0, encoding: .utf8) }
            .joined(separator: "\n")
    }

    private func makeAtomicBaseLibrary(device: MTLDevice) throws -> MTLLibrary {
        let testBundle = Bundle(for: MetalPathTracerPassTests.self)
        let candidateBundles = [testBundle, Bundle.main]
        for bundle in candidateBundles {
            if let resourceURL = bundle.url(forResource: "Atomic_AtomicBase", withExtension: "bundle"),
               let resourceBundle = Bundle(url: resourceURL),
               let library = try? device.makeDefaultLibrary(bundle: resourceBundle) {
                return library
            }
            if let library = try? device.makeDefaultLibrary(bundle: bundle) {
                return library
            }
        }
        throw XCTSkip("AtomicBase Metal library unavailable")
    }

    /// Denoiser specular guides must follow the authored dielectric strength and viewing angle,
    /// including metallic color. Read the actual GPU AOV on both traversal backends.
    @MainActor
    func testSpecularGuideMatchesAuthoredReflectanceAndViewFresnel() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let library = try makeAtomicBaseLibrary(device: device)
        let queue = try XCTUnwrap(device.makeCommandQueue())
        let base = SIMD3<Float>(0.2, 0.4, 0.7)
        for hardware in device.supportsRaytracing ? [false, true] : [false] {
            for metallic: Float in [0, 1] {
                for strength: Float in [0, 0.25, 1] {
                    for angle: Float in [0, .pi / 3] {
                        let scene = Scene()
                        let cameraNode = scene.addCamera(
                            position: Vector3(sin(angle) * 6, 0, cos(angle) * 6),
                            lookAt: .zero, fov: 45, far: 50)
                        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
                        let material = BasicMaterial(color: Vector3(base.x, base.y, base.z),
                            colorEncoding: .linear, specularStrength: strength, roughness: 0.4)
                        material.metallic = metallic
                        let plane = scene.addMesh(name: "Surface", mesh: Primitives.plane(width: 8, depth: 8),
                                                  material: material)
                        // Turned to face the camera on +z: the camera sees only faces the raster draws.
                        plane.rotation = Vector3(Float.pi / 2, 0, 0)
                        let snapshot = SceneRenderSnapshot.make(scene: scene, camera: camera)
                        let pass = MetalPathTracerPass(device: device, maximumDimension: 33, frameSlotCount: 1)
                        try pass.configure(library: library)
                        let command = try XCTUnwrap(queue.makeCommandBuffer())
                        let cache = MetalResourceCache(device: device)
                        var stats = RendererStats()
                        let frame: MetalPathTracerFrame
                        if hardware {
                            let builder = MetalRTAccelerationStructureBuilder(device: device)
                            let acceleration = try XCTUnwrap(builder.makeFrame(snapshot: snapshot, commandBuffer: command))
                            frame = try XCTUnwrap(pass.renderMetalRT(snapshot: snapshot,
                                requestedWidth: 33, requestedHeight: 33,
                                exposure: 0, toneMappingMode: .none, frameSlot: 0,
                                commandBuffer: command, resourceCache: cache, accelerationFrame: acceleration, stats: &stats))
                        } else {
                            frame = try XCTUnwrap(pass.render(snapshot: snapshot, requestedWidth: 33, requestedHeight: 33,
                                exposure: 0, toneMappingMode: .none, frameSlot: 0,
                                commandBuffer: command, resourceCache: cache, stats: &stats))
                        }
                        let texture = try XCTUnwrap(frame.specularAlbedoTexture)
                        let readback = try makeReadbackBuffer(for: texture, device: device)
                        encodeReadback(from: texture, into: readback, commandBuffer: command)
                        command.commit()
                        command.waitUntilCompleted()
                        XCTAssertNil(command.error)
                        let value = unpackRGBA16FloatPixels(from: readback, width: 33, height: 33)[16 * 33 + 16]
                        let f0 = metallic == 1 ? base : SIMD3<Float>(repeating: 0.08 * strength)
                        // Grazing reflectance f90 = saturate(50 · mean F0): specularStrength 0 reflects nothing.
                        let f90 = min(50 * (f0.x + f0.y + f0.z) / 3, 1)
                        let expected = f0 + (SIMD3<Float>(repeating: f90) - f0) * pow(1 - cos(angle), 5)
                        for channel in 0..<3 {
                            XCTAssertEqual(value[channel], expected[channel], accuracy: 0.001,
                                "hardware=\(hardware), metallic=\(metallic), strength=\(strength), angle=\(angle)")
                        }
                    }
                }
            }
        }
    }

    private func makeReadbackBuffer(for texture: MTLTexture, device: MTLDevice) throws -> MTLBuffer {
        XCTAssertEqual(texture.pixelFormat, .rgba16Float)
        let bytesPerRow = texture.width * 4 * MemoryLayout<Float16>.stride
        return try XCTUnwrap(device.makeBuffer(length: bytesPerRow * texture.height, options: .storageModeShared))
    }

    private func encodeReadback(from texture: MTLTexture, into buffer: MTLBuffer, commandBuffer: MTLCommandBuffer) {
        let bytesPerRow = texture.width * 4 * MemoryLayout<Float16>.stride
        let blitEncoder = commandBuffer.makeBlitCommandEncoder()
        blitEncoder?.copy(
            from: texture,
            sourceSlice: 0,
            sourceLevel: 0,
            sourceOrigin: MTLOrigin(x: 0, y: 0, z: 0),
            sourceSize: MTLSize(width: texture.width, height: texture.height, depth: 1),
            to: buffer,
            destinationOffset: 0,
            destinationBytesPerRow: bytesPerRow,
            destinationBytesPerImage: bytesPerRow * texture.height
        )
        blitEncoder?.endEncoding()
    }

    private func unpackRGBA16FloatPixels(from buffer: MTLBuffer, width: Int, height: Int) -> [SIMD4<Float>] {
        let componentCount = width * height * 4
        let components = buffer.contents().bindMemory(to: Float16.self, capacity: componentCount)
        var pixels: [SIMD4<Float>] = []
        pixels.reserveCapacity(width * height)
        for index in 0..<(width * height) {
            let base = index * 4
            pixels.append(SIMD4<Float>(
                Float(components[base]),
                Float(components[base + 1]),
                Float(components[base + 2]),
                Float(components[base + 3])
            ))
        }
        return pixels
    }

    private func normalizedPixel(in image: RenderedImage, x: Int, y: Int) -> SIMD4<Float> {
        let index = (x + y * image.width) * 4
        return SIMD4<Float>(
            Float(image.rgba8Pixels[index]) / 255,
            Float(image.rgba8Pixels[index + 1]) / 255,
            Float(image.rgba8Pixels[index + 2]) / 255,
            Float(image.rgba8Pixels[index + 3]) / 255
        )
    }

    private func linearPixel(in image: RenderedImage, x: Int, y: Int) -> SIMD4<Float> {
        let encoded = normalizedPixel(in: image, x: x, y: y)
        return SIMD4<Float>(
            decodeSRGB(encoded.x),
            decodeSRGB(encoded.y),
            decodeSRGB(encoded.z),
            encoded.w
        )
    }

    private func linearPixels(in image: RenderedImage) -> [SIMD4<Float>] {
        var pixels: [SIMD4<Float>] = []
        pixels.reserveCapacity(image.width * image.height)
        for y in 0..<image.height {
            for x in 0..<image.width {
                pixels.append(linearPixel(in: image, x: x, y: y))
            }
        }
        return pixels
    }

    @MainActor
    private func atlasRegions(in frame: MetalPathTracerTextureAtlasFrame) -> [GPUPathTracerTextureRegion] {
        let regions = frame.regionsBuffer.contents().bindMemory(
            to: GPUPathTracerTextureRegion.self,
            capacity: max(frame.regionCount, 1)
        )
        return Array(UnsafeBufferPointer(start: regions, count: max(frame.regionCount, 1)))
    }

    /// The linear value the sampler returns at a reference's tile origin, whichever page holds it.
    @MainActor
    private func atlasPixel(
        in frame: MetalPathTracerTextureAtlasFrame,
        referenceIndex: Int
    ) -> SIMD4<Float> {
        frame.linearTexel(of: atlasRegions(in: frame)[referenceIndex])
    }

    private func decodeSRGB(_ value: Float) -> Float {
        value <= 0.04045 ? value / 12.92 : pow((value + 0.055) / 1.055, 2.4)
    }

    private func maximumLuminance(_ pixels: [SIMD4<Float>]) -> Float {
        pixels.reduce(0) { maximum, pixel in
            max(maximum, pixel.x + pixel.y + pixel.z)
        }
    }

    private func backgroundCoverage(in pixels: [SIMD4<Float>]) -> Float {
        let darkPixelCount = pixels.filter { pixel in
            pixel.x + pixel.y + pixel.z < 0.06
        }.count
        return Float(darkPixelCount) / Float(max(pixels.count, 1))
    }

    @MainActor
    private func makeUnlitTexturedSnapshot(textureReference: TextureReference) throws -> SceneRenderSnapshot {
        let scene = Scene(environment: SceneEnvironment(
            background: .color(Vector3(0, 0, 0), colorEncoding: .linear),
            ambientLight: .none
        ))
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 5), lookAt: Vector3(0, 0, 0), fov: 42, far: 20)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        let mesh = Mesh(vertices: [
            Vertex(position: Vector3(-1.1, -0.9, 0), color: Vector3(1, 1, 1), uv: Vector2(0, 0)),
            Vertex(position: Vector3(1.1, -0.9, 0), color: Vector3(1, 1, 1), uv: Vector2(1, 0)),
            Vertex(position: Vector3(-1.1, 0.9, 0), color: Vector3(1, 1, 1), uv: Vector2(0, 1)),
            Vertex(position: Vector3(1.1, -0.9, 0), color: Vector3(1, 1, 1), uv: Vector2(1, 0)),
            Vertex(position: Vector3(1.1, 0.9, 0), color: Vector3(1, 1, 1), uv: Vector2(1, 1)),
            Vertex(position: Vector3(-1.1, 0.9, 0), color: Vector3(1, 1, 1), uv: Vector2(0, 1))
        ])
        scene.addMesh(
            name: "Atlas Textured Surface",
            mesh: mesh,
            material: TextureMaterial(
                color: Vector3(1, 1, 1),
                colorEncoding: .linear,
                diffuse: textureReference,
                lightingEnabled: false
            )
        )
        return SceneRenderSnapshot.make(scene: scene, camera: camera)
    }

    @MainActor
    private func makeEmissionTexturedSnapshot(textureReference: TextureReference) throws -> SceneRenderSnapshot {
        let scene = Scene(environment: SceneEnvironment(
            background: .color(Vector3(0, 0, 0), colorEncoding: .linear),
            ambientLight: .none
        ))
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 5), lookAt: Vector3(0, 0, 0), fov: 42, far: 20)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        let mesh = Mesh(vertices: [
            Vertex(position: Vector3(-1.1, -0.9, 0), color: Vector3(1, 1, 1), uv: Vector2(0, 0)),
            Vertex(position: Vector3(1.1, -0.9, 0), color: Vector3(1, 1, 1), uv: Vector2(1, 0)),
            Vertex(position: Vector3(-1.1, 0.9, 0), color: Vector3(1, 1, 1), uv: Vector2(0, 1)),
            Vertex(position: Vector3(1.1, -0.9, 0), color: Vector3(1, 1, 1), uv: Vector2(1, 0)),
            Vertex(position: Vector3(1.1, 0.9, 0), color: Vector3(1, 1, 1), uv: Vector2(1, 1)),
            Vertex(position: Vector3(-1.1, 0.9, 0), color: Vector3(1, 1, 1), uv: Vector2(0, 1))
        ])
        scene.addMesh(
            name: "Emission Textured Surface",
            mesh: mesh,
            material: TextureMaterial(
                color: Vector3(0, 0, 0),
                colorEncoding: .linear,
                emissionTexture: textureReference,
                emissionColor: Vector3(1, 1, 1),
                emissionStrength: 1
            )
        )
        return SceneRenderSnapshot.make(scene: scene, camera: camera)
    }

    @MainActor
    private func makePreviewParitySnapshot() throws -> SceneRenderSnapshot {
        let scene = Scene(environment: SceneEnvironment(
            background: .color(Vector3(0.02, 0.025, 0.03), colorEncoding: .linear),
            ambientLight: .color(Vector3(0.03, 0.03, 0.03))
        ))
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 5), lookAt: Vector3(0, 0, 0), fov: 42, far: 20)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        let mesh = Mesh(vertices: [
            Vertex(position: Vector3(-1.1, -0.9, 0), color: Vector3(1, 1, 1), uv: Vector2(0, 0)),
            Vertex(position: Vector3(1.1, -0.9, 0), color: Vector3(1, 1, 1), uv: Vector2(1, 0)),
            Vertex(position: Vector3(-1.1, 0.9, 0), color: Vector3(1, 1, 1), uv: Vector2(0, 1)),
            Vertex(position: Vector3(1.1, -0.9, 0), color: Vector3(1, 1, 1), uv: Vector2(1, 0)),
            Vertex(position: Vector3(1.1, 0.9, 0), color: Vector3(1, 1, 1), uv: Vector2(1, 1)),
            Vertex(position: Vector3(-1.1, 0.9, 0), color: Vector3(1, 1, 1), uv: Vector2(0, 1))
        ])
        scene.addMesh(
            name: "Parity Surface",
            mesh: mesh,
            material: BasicMaterial(
                color: Vector3(0.65, 0.34, 0.18),
                colorEncoding: .linear,
                specularStrength: 0.25,
                roughness: 0.42,
                metallic: 0.05
            )
        )
        scene.addLight(
            name: "Parity Key",
            type: .point,
            color: Vector3(1.0, 0.92, 0.82),
            intensity: 3.5,
            range: 8,
            sourceRadius: 0.05,
            castsShadows: true,
            position: Vector3(0.15, 0.2, 3.0)
        )
        return SceneRenderSnapshot.make(scene: scene, camera: camera)
    }

    private func writeRGBA8PNG(to url: URL, width: Int, height: Int, pixels: [UInt8]) throws {
        XCTAssertEqual(pixels.count, width * height * 4)
        let colorSpace = try XCTUnwrap(CGColorSpace(name: CGColorSpace.sRGB))
        let data = Data(pixels)
        let provider = try XCTUnwrap(CGDataProvider(data: data as CFData))
        let bitmapInfo = CGBitmapInfo(rawValue: CGImageAlphaInfo.premultipliedLast.rawValue)
            .union(CGBitmapInfo(rawValue: CGImageByteOrderInfo.order32Big.rawValue))
        let image = try XCTUnwrap(CGImage(
            width: width,
            height: height,
            bitsPerComponent: 8,
            bitsPerPixel: 32,
            bytesPerRow: width * 4,
            space: colorSpace,
            bitmapInfo: bitmapInfo,
            provider: provider,
            decode: nil,
            shouldInterpolate: false,
            intent: .defaultIntent
        ))
        let destination = try XCTUnwrap(CGImageDestinationCreateWithURL(
            url as CFURL,
            "public.png" as CFString,
            1,
            nil
        ))
        CGImageDestinationAddImage(destination, image, nil)
        XCTAssertTrue(CGImageDestinationFinalize(destination))
    }

    @MainActor
    private func makeMultiObjectMetalRTBaselineSnapshot() throws -> SceneRenderSnapshot {
        let scene = Scene(environment: SceneEnvironment(
            background: .color(Vector3(0.015, 0.018, 0.022), colorEncoding: .linear),
            ambientLight: .color(Vector3(0.035, 0.035, 0.04))
        ))
        let cameraNode = scene.addCamera(
            position: Vector3(0.25, 1.6, 5.5),
            lookAt: Vector3(0.05, 0.25, 0),
            fov: 44,
            far: 30
        )
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))

        scene.addMesh(
            name: "Baseline Floor",
            mesh: Primitives.plane(width: 4.5, depth: 4.5, segmentsX: 2, segmentsZ: 2),
            material: BasicMaterial(
                color: Vector3(0.42, 0.46, 0.43),
                colorEncoding: .linear,
                specularStrength: 0.12,
                roughness: 0.72
            ),
            position: Vector3(0, -0.75, 0)
        )
        scene.addMesh(
            name: "Warm Cube",
            mesh: Primitives.cube(size: 0.9),
            material: BasicMaterial(
                color: Vector3(0.74, 0.28, 0.16),
                colorEncoding: .linear,
                specularStrength: 0.2,
                roughness: 0.48
            ),
            position: Vector3(-0.75, -0.25, 0.15),
            rotation: Vector3(0, 0.35, 0)
        )
        scene.addMesh(
            name: "Cool Cube",
            mesh: Primitives.cube(size: 0.65),
            material: BasicMaterial(
                color: Vector3(0.22, 0.34, 0.68),
                colorEncoding: .linear,
                specularStrength: 0.35,
                roughness: 0.32,
                metallic: 0.1
            ),
            position: Vector3(0.8, -0.42, -0.35),
            rotation: Vector3(0.1, -0.45, 0.05)
        )
        scene.addLight(
            type: .directional,
            color: Vector3(1.0, 0.94, 0.86),
            intensity: 1.8,
            sourceRadius: 0.04,
            castsShadows: true,
            rotation: Vector3(-0.7, -0.35, 0)
        )
        scene.addLight(
            name: "Baseline Fill",
            type: .point,
            color: Vector3(0.52, 0.62, 1.0),
            intensity: 1.4,
            range: 5,
            sourceRadius: 0.08,
            position: Vector3(1.4, 1.0, 2.0)
        )

        return SceneRenderSnapshot.make(scene: scene, camera: camera)
    }

    @MainActor
    private func makeSpotLightMetalRTBaselineSnapshot() throws -> SceneRenderSnapshot {
        let scene = Scene(environment: SceneEnvironment(
            background: .color(Vector3(0.01, 0.012, 0.018), colorEncoding: .linear),
            ambientLight: .color(Vector3(0.015, 0.018, 0.025))
        ))
        let cameraNode = scene.addCamera(
            position: Vector3(0, 0.4, 5.0),
            lookAt: Vector3(0.1, 0.1, 0),
            fov: 38,
            far: 25
        )
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))

        scene.addMesh(
            name: "Spot Target",
            mesh: Primitives.quad(size: 1.8),
            material: BasicMaterial(
                color: Vector3(0.18, 0.62, 0.36),
                colorEncoding: .linear,
                specularStrength: 0.28,
                roughness: 0.38
            ),
            position: Vector3(0, 0, 0)
        )
        scene.addMesh(
            name: "Occluder",
            mesh: Primitives.cube(size: 0.42),
            material: BasicMaterial(
                color: Vector3(0.68, 0.18, 0.16),
                colorEncoding: .linear,
                specularStrength: 0.18,
                roughness: 0.55
            ),
            position: Vector3(-0.25, -0.15, 1.1),
            rotation: Vector3(0.1, 0.5, -0.05)
        )
        scene.addLight(
            name: "Spot Key",
            type: .spot,
            color: Vector3(1.0, 0.86, 0.7),
            intensity: 5.0,
            range: 7,
            sourceRadius: 0.04,
            castsShadows: true,
            position: Vector3(0.0, 0.9, 3.0),
            rotation: Vector3(-0.25, 0, 0)
        )

        return SceneRenderSnapshot.make(scene: scene, camera: camera)
    }

    @MainActor
    private func makeMultiTriangleSnapshot() throws -> SceneRenderSnapshot {
        let scene = Scene(environment: SceneEnvironment(background: .color(Vector3(0, 0, 0), colorEncoding: .linear)))
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 12), lookAt: Vector3(0, 0, 0), fov: 45, far: 30)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        var vertices: [Vertex] = []
        for index in 0..<5 {
            let x = Float(index) * 2
            vertices.append(Vertex(position: Vector3(x, 0, 0), color: Vector3(1, 1, 1)))
            vertices.append(Vertex(position: Vector3(x + 1, 0, 0), color: Vector3(1, 1, 1)))
            vertices.append(Vertex(position: Vector3(x, 1, 0), color: Vector3(1, 1, 1)))
        }
        scene.addMesh(
            name: "Triangles",
            mesh: Mesh(vertices: vertices),
            material: BasicMaterial(color: Vector3(0.8, 0.8, 0.8), colorEncoding: .linear)
        )
        return SceneRenderSnapshot.make(scene: scene, camera: camera)
    }

    @MainActor
    private func makeSnapshot() throws -> SceneRenderSnapshot {
        let scene = Scene(environment: SceneEnvironment(background: .color(Vector3(0, 0, 0), colorEncoding: .linear)))
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 8), lookAt: Vector3(0, 0, 0), fov: 45, far: 20)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        let mesh = Mesh(vertices: [
            Vertex(position: Vector3(0, 0, 0), color: Vector3(1, 1, 1)),
            Vertex(position: Vector3(1, 0, 0), color: Vector3(1, 1, 1)),
            Vertex(position: Vector3(0, 1, 0), color: Vector3(1, 1, 1))
        ])
        scene.addMesh(
            name: "Triangle",
            mesh: mesh,
            material: BasicMaterial(
                color: Vector3(0.2, 0.3, 0.4),
                colorEncoding: .linear,
                lightingEnabled: false,
                specularStrength: 0.7,
                roughness: 0.25,
                metallic: 0.5,
                clearcoat: 0.6,
                clearcoatRoughness: 0.18,
                sheen: 0.35,
                sheenTint: Vector3(0.9, 0.7, 0.5),
                sheenRoughness: 0.42,
                anisotropy: 0.65,
                anisotropyRotation: 1.2
            ),
            position: Vector3(2, 3, 4)
        )
        return SceneRenderSnapshot.make(scene: scene, camera: camera)
    }
}

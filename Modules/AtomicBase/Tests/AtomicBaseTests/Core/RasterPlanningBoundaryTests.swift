import Foundation
import Metal
import XCTest
@testable import AtomicBase

final class RasterPlanningBoundaryTests: XCTestCase {
    func testGraphAndServicesCannotStoreRendererOrLiveSceneDependencies() throws {
        for url in try boundaryFiles() {
            let code = try codeOnly(url)
            for pattern in [#"\b(?:let|var)\s+\w+\s*:\s*(?:any\s+)?(?:MetalRenderer|Renderer)\b(?!\.)"#,
                            #"\[\s*(?:unowned\s+|weak\s+)?renderer\s*\]"#,
                            #"\b(?:SceneRenderSubmission|Node|Scene|Material)\b"#] {
                XCTAssertNil(code.range(of: pattern, options: .regularExpression),
                             "Mutable owner/live scene dependency in \(url.lastPathComponent): \(pattern)")
            }
        }
    }

    func testInjectedPassBundleHasNoCallbackEscapeHatch() throws {
        let code = try codeOnly(sources.appendingPathComponent("Renderer/RasterPassBundle.swift"))
        XCTAssertNil(code.range(of: #"\b(?:let|var)\s+\w+\s*:[^\n]*->"#, options: .regularExpression),
                     "Injected closures can hide a mutable renderer capture; inject owned collaborators instead")
    }

    func testWorkerDescriptorHelpersDoNotRecaptureHostConfiguration() throws {
        let source = try codeOnly(sources.appendingPathComponent("MetalRenderer.swift"))
        let start = try XCTUnwrap(source.range(of: "private func encodePathTracerParticleComposite("))
        let end = try XCTUnwrap(source.range(of: "private func renderPathTracerPreview(",
            range: start.upperBound..<source.endIndex))
        let helper = source[start.lowerBound..<end.lowerBound]
        XCTAssertFalse(helper.contains("rasterPasses"),
            "Worker helper must not recapture mutable host settings merely to form a descriptor")
    }

    @MainActor
    func testPlanFreezesSceneEnvironmentLightsAndForwardOptions() throws {
        let renderer = try makeRenderer()
        let scene = Scene(environment: .init(background: .color(Vector3(0.1, 0.2, 0.3))))
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 5), lookAt: .zero)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        let lightNode = scene.addLight(type: .point, color: Vector3(1, 0, 0), intensity: 3, range: 8)
        let light = try XCTUnwrap(lightNode.getComponent(LightComponent.self))
        light.shadowTechnique = .rayTraced
        light.castsShadows = true
        var settings = RenderFrameSettingsSnapshot()
        settings.exposure = 2
        let snapshot = RenderFrameSnapshot.make(scene: scene, camera: camera, settings: settings)
        let plan = RasterContentPlan(snapshot: snapshot, shadowFrame: .disabled,
            shadowStage: stage(settings.shadowSettings), supportsRayTracing: true,
            environment: renderer.forwardEnvironmentBindings())
        settings.exposure = -4
        scene.environment = .init(background: .color(Vector3(0.9, 0.8, 0.7)))
        light.intensity = 17
        light.shadowTechnique = .shadowMap
        cameraNode.position.x = 9
        XCTAssertEqual(plan.options.exposure, 2)
        XCTAssertEqual(plan.snapshot.camera.position, Vector3(0, 0, 5))
        XCTAssertEqual(plan.snapshot.environment, snapshot.environment)
        XCTAssertEqual(plan.snapshot.lights.first?.intensity, 3)
        XCTAssertEqual(plan.rayTracedShadows.layerForLightIndex, [0])
        XCTAssertEqual(plan.rayTracedShadows.lights.count, 1)
    }

    @MainActor
    func testInjectedServicesFreezeConfigurationWithoutRetainingRenderer() throws {
        var renderer: MetalRenderer? = try makeRenderer()
        weak let owner = renderer
        renderer?.screenSpaceReflection = .init(isEnabled: true, intensity: 0.25)
        let services = try XCTUnwrap(renderer).rasterPasses
        renderer?.screenSpaceReflection = .init(isEnabled: false, intensity: 1.5)
        XCTAssertTrue(services.screenSpaceReflection.isEnabled)
        XCTAssertEqual(services.screenSpaceReflection.intensity, 0.25)
        renderer = nil
        withExtendedLifetime(services) { XCTAssertNil(owner, "Owned passes must not capture their renderer") }
    }

    @MainActor
    func testSharedShadowStageReturnsCurrentSpotMatricesAndPreservesOlderBindings() throws {
        let renderer = try makeRenderer()
        _ = try XCTUnwrap(renderer.makeRenderViewSurface(size: CGSize(width: 16, height: 16)))
        let passes = renderer.rasterPasses
        let scene = Scene()
        let camera = try XCTUnwrap(scene.addCamera(position: Vector3(0, 0, 5), lookAt: .zero)
            .getComponent(CameraComponent.self))
        let snapshot = RenderFrameSnapshot.make(scene: scene, camera: camera)
        let queue = try XCTUnwrap(renderer.device.makeCommandQueue())
        func encode(x: Float) throws -> MetalForwardRenderPass.ShadowBindings {
            let light = MetalSpotShadowPass.Light(position: Vector3(x, 0, 0), direction: Vector3(0, 0, -1),
                range: 8, outerConeAngle: 0.5, slice: 0)
            let plan = RasterContentPlan(snapshot: snapshot, shadowFrame: .disabled,
                shadowStage: stage(snapshot.settings.shadowSettings, spots: [light]),
                supportsRayTracing: false, environment: renderer.forwardEnvironmentBindings())
            let command = try XCTUnwrap(queue.makeCommandBuffer())
            var stats = RendererStats()
            let output = passes.encodeShadows(plan: plan, frameSlot: 3, commandBuffer: command, stats: &stats)
            command.commit()
            command.waitUntilCompleted()
            XCTAssertEqual(command.status, .completed)
            XCTAssertEqual(stats.spotShadowRerenderCount, 1)
            return output
        }
        let first = try encode(x: -3)
        let second = try encode(x: 2)
        let f: Float = 1 / tan(0.5)
        XCTAssertEqual(try XCTUnwrap(first.spotShadowViewProjections.first)[0, 3], -3 * f, accuracy: 0.0001)
        XCTAssertEqual(try XCTUnwrap(second.spotShadowViewProjections.first)[0, 3], 2 * f, accuracy: 0.0001)
        XCTAssertEqual(second.spotShadowSlices, [0])
        XCTAssertTrue(second.spotShadowDepthArray === passes.spotShadowPass.depthArray)
    }

    @MainActor
    private func makeRenderer() throws -> MetalRenderer {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Metal unavailable") }
        return try MetalRenderer()
    }

    private func stage(_ settings: RendererShadowSettings, spots: [MetalSpotShadowPass.Light] = [])
        -> RasterShadowStagePlan {
        RasterShadowStagePlan(settings: settings, pointLights: [], spotLights: spots,
            pointShadowSlices: [], spotShadowSlices: spots.isEmpty ? [] : [0],
            spotShadowNormalOffset: 0, spotShadowAreaRadii: .zero,
            needsShadowMeshes: !spots.isEmpty, cacheStaticShadows: false)
    }

    private var sources: URL {
        URL(fileURLWithPath: #filePath).deletingLastPathComponent()
            .appendingPathComponent("../../../Sources/Metal").standardizedFileURL
    }

    private func boundaryFiles() throws -> [URL] {
        try [sources.appendingPathComponent("MetalFrameGraphBuilder.swift")]
            + FileManager.default.contentsOfDirectory(at: sources.appendingPathComponent("Renderer"),
                includingPropertiesForKeys: nil).filter { $0.pathExtension == "swift" }
    }

    private func codeOnly(_ url: URL) throws -> String {
        try String(contentsOf: url, encoding: .utf8).split(separator: "\n")
            .filter { !$0.trimmingCharacters(in: .whitespaces).hasPrefix("//") }.joined(separator: "\n")
    }
}

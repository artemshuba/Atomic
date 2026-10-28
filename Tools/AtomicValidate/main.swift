import AtomicBase
import Foundation

// atomic-validate: headless project/scene validation for hosts and scripts.
//
//   swift run atomic-validate <path.atomicproject | path.ascene> [--json] [--smoke]
//
// Loads the scene through the same asset loaders the engine uses, assembles it into a live
// `Scene`, and reports what a renderer would actually see: loader issues, camera/light/mesh
// stats, and misconfiguration warnings (e.g. more than one shadow-casting directional — only the
// strongest owns the cascaded map). `--smoke` additionally runs a small offscreen raster render
// to prove the package survives the full pipeline. `--json` prints one machine-readable object.
//
// Exit codes: 0 = valid (warnings allowed and listed), 1 = errors found, 2 = usage/load failure.

@MainActor
struct Validation {
    var errors: [String] = []
    var warnings: [String] = []
    var stats: [String: Int] = [:]
}

@main
@MainActor
enum AtomicValidateCLI {
    static func main() async {
        let args = Array(CommandLine.arguments.dropFirst())
        guard let pathArgument = args.first(where: { !$0.hasPrefix("--") }) else {
            FileHandle.standardError.write(Data(
                "usage: atomic-validate <path.atomicproject|path.ascene> [--json] [--smoke]\n".utf8))
            exit(2)
        }
        let wantsJSON = args.contains("--json")
        let wantsSmoke = args.contains("--smoke")
        let inputURL = URL(fileURLWithPath: pathArgument)

        var validation = Validation()

        // Resolve the scene file: a bare .ascene, or an .atomicproject package via Project.json.
        let sceneURL: URL
        if inputURL.pathExtension == "atomicproject" {
            let projectURL = inputURL.appendingPathComponent("Project.json")
            guard let projectData = try? Data(contentsOf: projectURL),
                  let project = try? JSONSerialization.jsonObject(with: projectData) as? [String: Any] else {
                report(fatal: "cannot read \(projectURL.path)", wantsJSON: wantsJSON)
            }
            guard let mainScenePath = project["mainScenePath"] as? String else {
                report(fatal: "Project.json has no mainScenePath", wantsJSON: wantsJSON)
            }
            sceneURL = inputURL.appendingPathComponent(mainScenePath)
        } else {
            sceneURL = inputURL
        }
        guard FileManager.default.fileExists(atPath: sceneURL.path) else {
            report(fatal: "scene file not found: \(sceneURL.path)", wantsJSON: wantsJSON)
        }

        // Texture references are checked at the JSON level (paths relative to the scene file), so a
        // package broken by a missing PNG fails validation even if a loader would soft-fallback.
        checkTextureReferences(sceneURL: sceneURL, validation: &validation)

        // Load through the engine's loaders, exactly like a host would.
        let registry = AssetRegistry(loaders: [
            AtomicMeshAssetLoader(),
            AtomicMaterialAssetLoader(),
            AtomicSceneAssetLoader()
        ])
        let context = AssetLoadingContext(registry: registry)
        let sceneAsset: SceneAsset
        do {
            let loaded = try await registry.load(
                AssetLoadRequest(url: sceneURL, requestedKind: .scene), context: context)
            guard case .scene(let asset) = loaded else {
                report(fatal: "loader returned a non-scene asset", wantsJSON: wantsJSON)
            }
            sceneAsset = asset
        } catch {
            report(fatal: "scene load failed: \(error)", wantsJSON: wantsJSON)
        }

        for issue in sceneAsset.issues {
            validation.errors.append("loader issue: \(issue)")
        }

        // Assemble into a live scene — the same view a renderer gets.
        let scene = Scene()
        scene.addSceneAsset(sceneAsset)
        inspect(scene: scene, validation: &validation)

        if wantsSmoke {
            let renderer: MetalRenderer
            do {
                renderer = try MetalRenderer()
            } catch {
                report(fatal: "MetalRenderer unavailable for smoke render: \(error)", wantsJSON: wantsJSON)
            }
            // Render with the scene-authored look (exposure/tonemap/post/volumetrics/shadows) —
            // the same application step the editor performs on load.
            renderer.applySceneRenderSettings(scene.renderSettings)
            let camera = scene.activeCamera
            if let camera {
                let image = await renderer.renderImage(
                    scene: scene, camera: camera,
                    size: CGSize(width: 192, height: 120),
                    options: RenderImageOptions(includesPostProcessing: sceneAsset.renderSettings.includesPostProcessing))
                if let image {
                    var maxLuma: UInt8 = 0
                    var index = 0
                    while index + 2 < image.rgba8Pixels.count {
                        maxLuma = max(maxLuma, image.rgba8Pixels[index])
                        index += 4
                    }
                    validation.stats["smokeMaxLuma"] = Int(maxLuma)
                    if maxLuma == 0 {
                        validation.warnings.append("smoke render is completely black — check lights/exposure")
                    }
                } else {
                    validation.errors.append("smoke render failed (renderImage returned nil)")
                }
            } else {
                validation.errors.append("smoke render skipped: no active camera")
            }
        }

        emit(validation, wantsJSON: wantsJSON)
        exit(validation.errors.isEmpty ? 0 : 1)
    }

    /// Live-scene checks: what the collector/renderer will actually see.
    private static func inspect(scene: Scene, validation: inout Validation) {
        var meshCount = 0, materialLessMeshes = 0
        var cameraCount = 0
        var lightsByType: [String: Int] = [:]
        var castingDirectionals = 0, castingPoints = 0, castingSpots = 0
        var totalLights = 0

        var stack: [Node] = [scene.root]
        var nodeCount = 0
        while let node = stack.popLast() {
            nodeCount += 1
            if let mesh = node.getComponent(MeshComponent.self) {
                meshCount += 1
                if mesh.material == nil { materialLessMeshes += 1 }
            }
            if node.getComponent(CameraComponent.self) != nil { cameraCount += 1 }
            if let light = node.getComponent(LightComponent.self) {
                totalLights += 1
                lightsByType["\(light.type)", default: 0] += 1
                if light.castsShadows {
                    switch light.type {
                    case .directional: castingDirectionals += 1
                    case .point: castingPoints += 1
                    case .spot, .area: castingSpots += 1
                    default: break
                    }
                }
            }
            stack.append(contentsOf: node.children)
        }

        validation.stats["nodes"] = nodeCount - 1  // exclude the root
        validation.stats["meshes"] = meshCount
        validation.stats["cameras"] = cameraCount
        validation.stats["lights"] = totalLights
        validation.stats["castingDirectionals"] = castingDirectionals

        if cameraCount == 0 {
            validation.errors.append("no camera in the scene")
        } else if scene.activeCamera == nil {
            validation.errors.append("no active camera (set \"active\": true on one camera)")
        }
        if totalLights == 0 {
            validation.warnings.append("no lights — only emissive/background will be visible")
        }
        if materialLessMeshes > 0 {
            validation.warnings.append("\(materialLessMeshes) mesh node(s) have no material (renderer default applies)")
        }
        if castingDirectionals > 1 {
            validation.warnings.append(
                "\(castingDirectionals) directional lights request shadows; only the strongest gets the cascaded map — disable castsShadows on fill directionals")
        }
        if castingPoints > RendererShadowSettings.maxPointShadowLights {
            validation.warnings.append(
                "\(castingPoints) shadow-casting point lights exceed the budget of \(RendererShadowSettings.maxPointShadowLights)")
        }
        if castingSpots > RendererShadowSettings.maxSpotShadowLights {
            validation.warnings.append(
                "\(castingSpots) shadow-casting spot/area lights exceed the budget of \(RendererShadowSettings.maxSpotShadowLights)")
        }
        if totalLights > RendererShadowSettings.maxAnalyticLights {
            validation.warnings.append(
                "\(totalLights) lights exceed the renderer's analytic-light budget of "
                    + "\(RendererShadowSettings.maxAnalyticLights) — the surplus is dropped by importance "
                    + "(see RendererStats.droppedLightCount). Emissive geometry is not capped.")
        }
    }

    /// JSON-level texture existence pass: any "...Texture" string value is a path relative to the
    /// file that references it. Follows `.amaterial`/`.ascene` asset references one level deep, so
    /// packages that factor materials into assets are checked end to end regardless of loader
    /// fallbacks.
    private static func checkTextureReferences(sceneURL: URL, validation: inout Validation) {
        var missing = Set<String>()
        var referenced = 0
        var scannedDocuments = Set<String>()

        func scan(documentURL: URL) {
            guard scannedDocuments.insert(documentURL.standardizedFileURL.path).inserted,
                  let data = try? Data(contentsOf: documentURL),
                  let root = try? JSONSerialization.jsonObject(with: data) else {
                return  // the loader will report the parse failure with a better path
            }
            let baseURL = documentURL.deletingLastPathComponent()

            func walk(_ value: Any) {
                if let object = value as? [String: Any] {
                    for (key, entry) in object {
                        if key.hasSuffix("Texture") || key == "diffuse" || key == "normal",
                           let path = entry as? String {
                            referenced += 1
                            if !FileManager.default.fileExists(atPath: baseURL.appendingPathComponent(path).path) {
                                missing.insert(path)
                            }
                        } else if key == "asset", let path = entry as? String,
                                  path.hasSuffix(".amaterial") || path.hasSuffix(".ascene") {
                            let assetURL = baseURL.appendingPathComponent(path)
                            if FileManager.default.fileExists(atPath: assetURL.path) {
                                scan(documentURL: assetURL)
                            } else {
                                missing.insert(path)
                            }
                        } else {
                            walk(entry)
                        }
                    }
                } else if let array = value as? [Any] {
                    for entry in array { walk(entry) }
                }
            }
            walk(root)
        }

        scan(documentURL: sceneURL)
        validation.stats["textureReferences"] = referenced
        for path in missing.sorted() {
            validation.errors.append("missing texture or asset file: \(path)")
        }
    }

    private static func emit(_ validation: Validation, wantsJSON: Bool) {
        if wantsJSON {
            let payload: [String: Any] = [
                "valid": validation.errors.isEmpty,
                "errors": validation.errors,
                "warnings": validation.warnings,
                "stats": validation.stats
            ]
            if let data = try? JSONSerialization.data(withJSONObject: payload, options: [.prettyPrinted, .sortedKeys]) {
                print(String(decoding: data, as: UTF8.self))
            }
            return
        }
        for error in validation.errors { print("ERROR: \(error)") }
        for warning in validation.warnings { print("WARNING: \(warning)") }
        let stats = validation.stats.sorted { $0.key < $1.key }
            .map { "\($0.key)=\($0.value)" }
            .joined(separator: " ")
        print("stats: \(stats)")
        print(validation.errors.isEmpty ? "VALID\(validation.warnings.isEmpty ? "" : " (with warnings)")" : "INVALID")
    }

    private static func report(fatal message: String, wantsJSON: Bool) -> Never {
        if wantsJSON {
            let payload: [String: Any] = ["valid": false, "errors": [message], "warnings": [], "stats": [:]]
            if let data = try? JSONSerialization.data(withJSONObject: payload, options: [.prettyPrinted, .sortedKeys]) {
                print(String(decoding: data, as: UTF8.self))
            }
        } else {
            FileHandle.standardError.write(Data("atomic-validate: \(message)\n".utf8))
        }
        exit(2)
    }
}

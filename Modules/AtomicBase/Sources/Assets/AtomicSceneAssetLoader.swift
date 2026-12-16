import Foundation

/// Errors thrown while parsing an `.ascene` document (path-aware, for diagnostics).
public enum AtomicSceneAssetLoaderError: Error, Equatable, Sendable {
    case unsupportedSceneVersion(path: String, version: Int)
    case unsupportedRecipeVersion(path: String, version: Int)
    case invalidVectorLength(path: String, expected: Int, actual: Int)
    case invalidMeshSource(path: String, name: String?)
    case unsupportedLightType(path: String, type: String, name: String?)
    case unsupportedLightIntensityUnit(path: String, unit: String, name: String?)
    case unsupportedLightDistanceFalloff(path: String, falloff: String, name: String?)
    case unsupportedLightShadowTechnique(path: String, technique: String, name: String?)
    /// A camera's `fovAxis` is not `vertical`, `horizontal` or `fit`.
    case unsupportedCameraFieldOfViewAxis(path: String, axis: String)
    case unsupportedBackgroundType(path: String, type: String)
    case unsupportedColorEncoding(path: String, encoding: String)
    case unsupportedSkyNoiseBlendMode(path: String, mode: String)
    case unsupportedRenderSetting(path: String, value: String)
    case unsupportedMaterialType(path: String, type: String, name: String?)
    case unsupportedMaterialCullMode(path: String, mode: String, name: String?)
    case unsupportedMaterialBlendMode(path: String, mode: String, name: String?)
    case unsupportedProceduralType(path: String, type: String, name: String?)
    case loadedUnexpectedAssetKind(path: String, url: URL)
    case referenceOutsideContainmentRoot(path: String, reference: String)
}

/// Loads `.ascene` (and legacy `.hscene`) JSON scene documents into a ``SceneAsset``, resolving
/// referenced meshes/materials/textures through the registry and degrading gracefully on bad
/// references (recording ``SceneAssetIssue``s rather than failing the whole load).
/// Inline basic/textured materials accept `colorEncoding` (`sRGB` by default, or `linear`) for
/// their base color; unsupported encodings produce a path-aware error. Texture encodings remain
/// slot-defined: sRGB diffuse, linear data/emission/lightmap maps.
public final class AtomicSceneAssetLoader: AssetLoader {
    /// Lowercased scene document extensions accepted by this loader.
    public let supportedFileExtensions: Set<String>
    private let proceduralMeshes: ProceduralMeshGeneratorRegistry

    // `hscene` is the pre-rename extension; the format is identical, so load it too for
    // backward compatibility with projects authored before the .ascene rename.
    /// Creates a JSON scene loader with optional extension and procedural mesh generator overrides.
    public init(
        supportedFileExtensions: Set<String> = ["ascene", "hscene"],
        proceduralMeshes: ProceduralMeshGeneratorRegistry = .builtIn()
    ) {
        self.supportedFileExtensions = supportedFileExtensions
        self.proceduralMeshes = proceduralMeshes
    }

    /// Loads one `.ascene`/`.hscene` document into immutable scene asset data. References inherit
    /// the effective request/parent root and follow symlinks before containment checks. External
    /// material/mesh violations retain the existing issue/fallback behavior; inline violations throw.
    /// Native I/O and JSON decoding use a shared serial background preparation queue. Custom legacy
    /// generators/loaders keep main-actor isolation; traversal yields every 64 entries. Cancellation
    /// throws at preparation/traversal boundaries instead of becoming a missing-resource issue.
    /// ``NativeSceneDecodingLimits`` bounds JSON nesting and expanded hierarchy depth; exceeding
    /// either throws ``NativeSceneDecodingError`` before publishing an asset, including nested recipes.
    public func load(_ request: AssetLoadRequest, context: AssetLoadingContext) async throws -> LoadedAsset {
        try await SceneAssetReferenceContainment.$rootURL.withValue(try SceneAssetReferenceContainment.effectiveRoot(request.referenceContainmentRootURL)) {
            try await loadContained(request, context: context)
        }
    }

    private func loadContained(_ request: AssetLoadRequest, context: AssetLoadingContext) async throws -> LoadedAsset {
        let file = try await NativeAssetPreparation.shared.run {
            try NativeSceneJSON.decode(SceneAssetFile.self, from: Data(contentsOf: request.url))
        }
        try file.validateVersion()
        let baseURL = request.url.deletingLastPathComponent()
        let environment = try file.environment.makeEnvironment(path: "environment", baseURL: baseURL)
        let renderSettings = try file.renderSettings.makeRenderSettings(path: "renderSettings")
        let issues = SceneAssetIssueCollector()

        let cameras = try file.cameras.enumerated().map { index, camera in
            try camera.makeCamera(path: "cameras[\(index)]")
        }
        let lights = try file.lights.enumerated().map { index, light in
            try light.makeLight(path: "lights[\(index)]")
        }
        var meshes: [SceneMeshAsset] = []
        var proceduralCache: [ProceduralMeshSource: MeshAsset] = [:]
        meshes.reserveCapacity(file.meshes.count)
        for (index, entry) in file.meshes.enumerated() {
            if let mesh = try await entry.makeMesh(
                path: "meshes[\(index)]",
                baseURL: baseURL,
                context: context,
                proceduralMeshes: proceduralMeshes,
                proceduralCache: &proceduralCache,
                issues: issues
            ) {
                meshes.append(mesh)
            }
        }
        var nodes: [SceneNodeAsset] = []
        nodes.reserveCapacity(file.nodes.count)
        for (index, entry) in file.nodes.enumerated() {
            let node = try await entry.makeNode(
                path: "nodes[\(index)]",
                baseURL: baseURL,
                context: context,
                proceduralMeshes: proceduralMeshes,
                proceduralCache: &proceduralCache,
                issues: issues,
                seed: RecipeSeedContext(rootSeed: 0).child(entry.seedComponent(index: index))
            )
            nodes.append(node)
        }

        return .scene(SceneAsset(
            environment: environment,
            renderSettings: renderSettings,
            cameras: cameras,
            lights: lights,
            meshes: meshes,
            nodes: nodes,
            issues: issues.issues
        ))
    }
}

/// Background-safe loader for self-contained `.ascene` / `.hscene` scene documents.
///
/// This loader is intentionally value-first: it decodes inline scene descriptors and built-in
/// procedural primitive meshes into ``SceneBuildProduct`` without touching ``AssetRegistry``,
/// ``Renderer``, or live scene graph state. Scene files that depend on external mesh/material assets
/// should continue using ``AtomicSceneAssetLoader`` until those dependencies have value-first loaders.
public final class AtomicSceneBuildProductLoader: SceneBuildProductLoader, @unchecked Sendable {
    /// Lowercased scene document extensions accepted by this loader.
    public let supportedFileExtensions: Set<String>

    /// Creates a value-first scene product loader.
    public init(supportedFileExtensions: Set<String> = ["ascene", "hscene"]) {
        self.supportedFileExtensions = supportedFileExtensions
    }

    /// Loads one self-contained scene document into a background-safe scene-build product. Inline
    /// and recipe references inherit the effective root and use the same canonical filesystem
    /// boundary as legacy scene loading; unsupported external mesh/material products remain excluded.
    /// JSON nesting above ``NativeSceneDecodingLimits/maximumContainerDepth`` throws
    /// ``NativeSceneDecodingError`` before recursive decoding.
    public func loadSceneBuildProduct(
        _ request: SceneBuildProductLoadRequest,
        reporter: SceneBuildProgressReporter
    ) async throws -> SceneBuildProduct {
        try await SceneAssetReferenceContainment.$rootURL.withValue(try SceneAssetReferenceContainment.effectiveRoot(request.referenceContainmentRootURL)) {
            try await NativeAssetPreparation.shared.run {
                try self.loadContainedSceneBuildProduct(request, reporter: reporter)
            }
        }
    }

    private func loadContainedSceneBuildProduct(
        _ request: SceneBuildProductLoadRequest,
        reporter: SceneBuildProgressReporter
    ) throws -> SceneBuildProduct {
        reporter.report(SceneBuildProgress(phase: .reading, message: request.url.lastPathComponent))
        let data = try Data(contentsOf: request.url)
        reporter.report(SceneBuildProgress(phase: .decoding, message: request.url.lastPathComponent))
        let file = try NativeSceneJSON.decode(SceneAssetFile.self, from: data)
        try Task.checkCancellation()
        try file.validateVersion()
        let baseURL = request.url.deletingLastPathComponent()
        let sceneAsset = try file.makeSelfContainedSceneAsset(baseURL: baseURL)
        reporter.report(SceneBuildProgress(
            phase: .readyToCommit,
            completedUnitCount: sceneAsset.buildUnitCount,
            totalUnitCount: sceneAsset.buildUnitCount,
            message: "Scene build product ready"
        ))
        return SceneBuildProduct(sceneAsset: sceneAsset, sourceURL: request.url)
    }
}

/// Reference-type accumulator so nested async builders can record non-fatal
/// load issues without threading `inout` state across `await` boundaries.
@MainActor
final class SceneAssetIssueCollector {
    private(set) var issues: [SceneAssetIssue] = []
    private var preparationUnits = 0
    private var activeNodeDepth = 0

    func enterNode() throws {
        guard activeNodeDepth < NativeSceneDecodingLimits.maximumExpandedNodeDepth else {
            throw NativeSceneDecodingError.expandedHierarchyLimitExceeded(
                maximumDepth: NativeSceneDecodingLimits.maximumExpandedNodeDepth)
        }
        activeNodeDepth += 1
    }

    func leaveNode() { activeNodeDepth -= 1 }

    func checkpoint() async throws {
        try Task.checkCancellation()
        preparationUnits += 1
        if preparationUnits % 64 == 0 { await Task.yield() }
        try Task.checkCancellation()
    }

    func record(_ issue: SceneAssetIssue) {
        issues.append(issue)
    }
}

private struct SceneAssetFile: Decodable, Sendable {
    static let currentVersion = 1

    var version: Int
    var environment: SceneEnvironmentFile
    var renderSettings: SceneRenderSettingsFile
    var cameras: [SceneCameraFile]
    var lights: [SceneLightFile]
    var meshes: [SceneMeshFile]
    var nodes: [SceneNodeFile]

    private enum CodingKeys: String, CodingKey {
        case version
        case environment
        case renderSettings
        case cameras
        case lights
        case meshes
        case nodes
    }

    init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        version = try container.decodeIfPresent(Int.self, forKey: .version) ?? Self.currentVersion
        environment = try container.decodeIfPresent(SceneEnvironmentFile.self, forKey: .environment) ?? SceneEnvironmentFile()
        renderSettings = try container.decodeIfPresent(SceneRenderSettingsFile.self, forKey: .renderSettings)
            ?? SceneRenderSettingsFile()
        cameras = try container.decodeIfPresent([SceneCameraFile].self, forKey: .cameras) ?? []
        lights = try container.decodeIfPresent([SceneLightFile].self, forKey: .lights) ?? []
        meshes = try container.decodeIfPresent([SceneMeshFile].self, forKey: .meshes) ?? []
        nodes = try container.decodeIfPresent([SceneNodeFile].self, forKey: .nodes) ?? []
    }

    func validateVersion() throws {
        guard version == Self.currentVersion else {
            throw AtomicSceneAssetLoaderError.unsupportedSceneVersion(path: "version", version: version)
        }
    }

    func makeSelfContainedSceneAsset(baseURL: URL) throws -> SceneAsset {
        let environment = try environment.makeEnvironment(path: "environment", baseURL: baseURL)
        let renderSettings = try renderSettings.makeRenderSettings(path: "renderSettings")
        let cameras = try cameras.enumerated().map { index, camera in
            try camera.makeCamera(path: "cameras[\(index)]")
        }
        let lights = try lights.enumerated().map { index, light in
            try light.makeLight(path: "lights[\(index)]")
        }
        var issues: [SceneAssetIssue] = []
        var proceduralCache: [ProceduralMeshSource: MeshAsset] = [:]

        var sceneMeshes: [SceneMeshAsset] = []
        sceneMeshes.reserveCapacity(meshes.count)
        for (index, entry) in meshes.enumerated() {
            if let mesh = try entry.makeSelfContainedMesh(
                path: "meshes[\(index)]",
                baseURL: baseURL,
                proceduralCache: &proceduralCache,
                issues: &issues
            ) {
                sceneMeshes.append(mesh)
            }
        }

        var sceneNodes: [SceneNodeAsset] = []
        sceneNodes.reserveCapacity(nodes.count)
        for (index, entry) in nodes.enumerated() {
            let node = try entry.makeSelfContainedNode(
                path: "nodes[\(index)]",
                baseURL: baseURL,
                proceduralCache: &proceduralCache,
                issues: &issues,
                seed: RecipeSeedContext(rootSeed: 0).child(entry.seedComponent(index: index))
            )
            sceneNodes.append(node)
        }

        return SceneAsset(
            environment: environment,
            renderSettings: renderSettings,
            cameras: cameras,
            lights: lights,
            meshes: sceneMeshes,
            nodes: sceneNodes,
            issues: issues
        )
    }
}

private struct SceneRenderSettingsFile: Decodable, Sendable {
    var includesPostProcessing: Bool?
    var exposure: Float?
    var toneMapping: String?
    var bloom: RendererBloomSettingsFile?
    var colorGrading: RendererColorGradeSettingsFile?
    var ambientOcclusion: RendererAmbientOcclusionSettingsFile?
    var globalIllumination: RendererGlobalIlluminationSettingsFile?
    var screenSpaceReflection: RendererScreenSpaceReflectionSettingsFile?
    var volumetric: RendererVolumetricSettingsFile?
    var fog: RendererFogSettingsFile?
    var shadow: RendererShadowSettingsFile?
    /// Authored anti-aliasing; absent = the renderer keeps whatever the host configured.
    var antiAliasing: RendererAntiAliasingSettingsFile?

    func makeRenderSettings(path: String) throws -> SceneRenderSettings {
        let defaults = SceneRenderSettings()
        let bloomSettings: RendererBloomSettings
        if let bloom {
            bloomSettings = try bloom.makeBloom(path: "\(path).bloom", defaults: defaults.bloom)
        } else {
            bloomSettings = defaults.bloom
        }

        let colorGradingSettings: RendererColorGradeSettings
        if let colorGrading {
            colorGradingSettings = try colorGrading.makeColorGrading(
                path: "\(path).colorGrading",
                defaults: defaults.colorGrading
            )
        } else {
            colorGradingSettings = defaults.colorGrading
        }

        let ambientOcclusionSettings: RendererAmbientOcclusionSettings
        if let ambientOcclusion {
            ambientOcclusionSettings = try ambientOcclusion.makeAmbientOcclusion(
                path: "\(path).ambientOcclusion",
                defaults: defaults.ambientOcclusion
            )
        } else {
            ambientOcclusionSettings = defaults.ambientOcclusion
        }

        let volumetricSettings: RendererVolumetricSettings
        if let volumetric {
            volumetricSettings = try volumetric.makeVolumetric(
                path: "\(path).volumetric",
                defaults: defaults.volumetric
            )
        } else {
            volumetricSettings = defaults.volumetric
        }

        let fogSettings: RendererFogSettings
        if let fog {
            fogSettings = try fog.makeFog(path: "\(path).fog", defaults: defaults.fog)
        } else {
            fogSettings = defaults.fog
        }

        let shadowSettings = try shadow?.makeShadow(path: "\(path).shadow", defaults: defaults.shadow) ?? defaults.shadow
        let antiAliasingSettings = try antiAliasing?.makeAntiAliasing(path: "\(path).antiAliasing")

        let globalIlluminationSettings = globalIllumination?.makeGlobalIllumination(
            defaults: defaults.globalIllumination
        ) ?? defaults.globalIllumination
        let screenSpaceReflectionSettings = screenSpaceReflection?.makeScreenSpaceReflection(
            defaults: defaults.screenSpaceReflection
        ) ?? defaults.screenSpaceReflection

        return try SceneRenderSettings(
            includesPostProcessing: includesPostProcessing ?? defaults.includesPostProcessing,
            exposure: exposure ?? defaults.exposure,
            toneMappingMode: makeToneMapping(path: "\(path).toneMapping"),
            bloom: bloomSettings,
            colorGrading: colorGradingSettings,
            ambientOcclusion: ambientOcclusionSettings,
            globalIllumination: globalIlluminationSettings,
            screenSpaceReflection: screenSpaceReflectionSettings,
            volumetric: volumetricSettings,
            fog: fogSettings,
            shadow: shadowSettings,
            antiAliasing: antiAliasingSettings
        )
    }

    private func makeToneMapping(path: String) throws -> RendererToneMappingMode {
        switch toneMapping {
        case nil, "none":
            return .none
        case "reinhard":
            return .reinhard
        case "aces", "acesApproximation", "aces_approximation":
            return .acesApproximation
        case "acesApproximationNormalized", "aces_approximation_normalized", "aces_normalized":
            return .acesApproximationNormalized
        case "highlightRolloff", "highlight_rolloff":
            return .highlightRolloff
        case let value?:
            throw AtomicSceneAssetLoaderError.unsupportedRenderSetting(path: path, value: value)
        }
    }
}

private struct RendererScreenSpaceReflectionSettingsFile: Decodable, Sendable {
    var isEnabled: Bool?
    var intensity: Float?
    var maxRayDistance: Float?
    var thickness: Float?
    var maxRoughness: Float?
    var edgeFade: Float?
    var stepCount: Int?
    var coneBlurStrength: Float?
    var isTemporalStabilizationEnabled: Bool?
    var isRayTracedFallbackEnabled: Bool?
    var replacesEnvironment: Bool?

    func makeScreenSpaceReflection(
        defaults: RendererScreenSpaceReflectionSettings
    ) -> RendererScreenSpaceReflectionSettings {
        RendererScreenSpaceReflectionSettings(
            isEnabled: isEnabled ?? defaults.isEnabled,
            intensity: intensity ?? defaults.intensity,
            maxRayDistance: maxRayDistance ?? defaults.maxRayDistance,
            thickness: thickness ?? defaults.thickness,
            maxRoughness: maxRoughness ?? defaults.maxRoughness,
            edgeFade: edgeFade ?? defaults.edgeFade,
            stepCount: stepCount ?? defaults.stepCount,
            coneBlurStrength: coneBlurStrength ?? defaults.coneBlurStrength,
            isTemporalStabilizationEnabled: isTemporalStabilizationEnabled
                ?? defaults.isTemporalStabilizationEnabled,
            isRayTracedFallbackEnabled: isRayTracedFallbackEnabled
                ?? defaults.isRayTracedFallbackEnabled,
            replacesEnvironment: replacesEnvironment ?? defaults.replacesEnvironment
        )
    }
}

private struct RendererGlobalIlluminationSettingsFile: Decodable, Sendable {
    var screenSpaceGI: RendererScreenSpaceGISettingsFile?

    func makeGlobalIllumination(
        defaults: RendererGlobalIlluminationSettings
    ) -> RendererGlobalIlluminationSettings {
        RendererGlobalIlluminationSettings(
            screenSpaceGI: screenSpaceGI?.makeScreenSpaceGI(defaults: defaults.screenSpaceGI)
                ?? defaults.screenSpaceGI
        )
    }
}

private struct RendererScreenSpaceGISettingsFile: Decodable, Sendable {
    var isEnabled: Bool?
    var intensity: Float?
    var radius: Float?
    var quality: String?

    func makeScreenSpaceGI(defaults: RendererScreenSpaceGISettings) -> RendererScreenSpaceGISettings {
        RendererScreenSpaceGISettings(
            isEnabled: isEnabled ?? defaults.isEnabled,
            intensity: intensity ?? defaults.intensity,
            radius: radius ?? defaults.radius,
            quality: makeQuality(defaultValue: defaults.quality)
        )
    }

    // Lenient like the other optional world-look blocks: an unknown tier falls back to the default
    // rather than failing the load.
    private func makeQuality(defaultValue: RendererScreenSpaceGIQuality) -> RendererScreenSpaceGIQuality {
        switch quality {
        case "balanced": return .balanced
        case "high": return .high
        default: return defaultValue
        }
    }
}

private struct RendererVolumetricSettingsFile: Decodable, Sendable {
    var isEnabled: Bool?
    var scattering: Float?
    var absorption: Float?
    var anisotropy: Float?
    var ambientColor: Vector3Value?
    var ambientIntensity: Float?
    var maxDistance: Float?
    var sampleCount: Int?
    var heightFalloff: Float?
    var height: Float?
    var resolutionScale: Float?
    var jitterStrength: Float?
    var upsampleFilter: String?

    func makeVolumetric(path: String, defaults: RendererVolumetricSettings) throws -> RendererVolumetricSettings {
        RendererVolumetricSettings(
            isEnabled: isEnabled ?? defaults.isEnabled,
            scattering: scattering ?? defaults.scattering,
            absorption: absorption ?? defaults.absorption,
            anisotropy: anisotropy ?? defaults.anisotropy,
            ambientColor: try ambientColor.map { try $0.makeVector(path: "\(path).ambientColor") } ?? defaults.ambientColor,
            ambientIntensity: ambientIntensity ?? defaults.ambientIntensity,
            maxDistance: maxDistance ?? defaults.maxDistance,
            sampleCount: sampleCount ?? defaults.sampleCount,
            heightFalloff: heightFalloff ?? defaults.heightFalloff,
            height: height ?? defaults.height,
            resolutionScale: resolutionScale ?? defaults.resolutionScale,
            jitterStrength: jitterStrength ?? defaults.jitterStrength,
            upsampleFilter: try makeRendererUpsampleFilter(
                upsampleFilter,
                path: "\(path).upsampleFilter",
                defaultValue: defaults.upsampleFilter
            )
        )
    }
}

/// Shared spelling of ``RendererUpsampleFilter`` in `.ascene`, used by every reduced-resolution
/// effect that composites a side target back to full resolution.
private func makeRendererUpsampleFilter(
    _ value: String?,
    path: String,
    defaultValue: RendererUpsampleFilter
) throws -> RendererUpsampleFilter {
    switch value {
    case nil:
        return defaultValue
    case "bilinear":
        return .bilinear
    case "depthAware", "depth_aware":
        return .depthAware
    case let value?:
        throw AtomicSceneAssetLoaderError.unsupportedRenderSetting(path: path, value: value)
    }
}

private struct RendererFogSettingsFile: Decodable, Sendable {
    var isEnabled: Bool?
    var color: Vector3Value?
    var density: Float?
    var startDistance: Float?
    var maxOpacity: Float?

    func makeFog(path: String, defaults: RendererFogSettings) throws -> RendererFogSettings {
        RendererFogSettings(
            isEnabled: isEnabled ?? defaults.isEnabled,
            color: try color.map { try $0.makeVector(path: "\(path).color") } ?? defaults.color,
            density: density ?? defaults.density,
            startDistance: startDistance ?? defaults.startDistance,
            maxOpacity: maxOpacity ?? defaults.maxOpacity
        )
    }
}

private struct RendererAntiAliasingSettingsFile: Decodable, Sendable {
    /// `"msaa"` or `"temporal"`.
    var mode: String?
    /// MSAA sample count (1, 2 or 4); ignored for temporal.
    var samples: Int?
    var temporalFeedback: Float?
    var temporalCameraTeleportDistance: Float?

    func makeAntiAliasing(path: String) throws -> RendererAntiAliasingSettings {
        let defaults = RendererAntiAliasingSettings()
        let resolvedMode: RendererAntiAliasingMode
        switch (mode ?? "msaa").trimmingCharacters(in: .whitespacesAndNewlines).lowercased() {
        case "msaa":
            resolvedMode = .msaa(samples ?? 4)
        case "temporal", "taa":
            resolvedMode = .temporal
        case let other:
            throw AtomicSceneAssetLoaderError.unsupportedRenderSetting(path: "\(path).mode", value: other)
        }
        return RendererAntiAliasingSettings(
            mode: resolvedMode,
            temporalFeedback: temporalFeedback ?? defaults.temporalFeedback,
            temporalCameraTeleportDistance: temporalCameraTeleportDistance ?? defaults.temporalCameraTeleportDistance
        )
    }
}

private struct RendererShadowSettingsFile: Decodable, Sendable {
    var isEnabled: Bool?
    var mapSize: Int?
    /// Texel-measured depth biases. The older normalized-depth keys `bias`/`slopeBias` do not
    /// convert and are ignored, so such a document gets the default biases.
    var depthBias: Float?
    var slopeDepthBias: Float?
    var strength: Float?
    var softness: Float?
    var cascadeCount: Int?
    var normalBias: Float?
    var spotShadowMapSize: Int?
    var allowsRayTracedShadows: Bool?
    var rayTracedShadowSamplesPerLight: Int?
    var rayTracedShadowDenoise: Bool?
    /// Scene-wide shadow technique (`"shadowMap"` / `"rayTraced"`); absent = the defaults'.
    var technique: String?

    func makeShadow(path: String, defaults: RendererShadowSettings) throws -> RendererShadowSettings {
        // The point/spot slice budgets are deliberately absent: they are init-time renderer
        // allocations chosen through RenderConfiguration, not scene-authored look.
        let sceneTechnique: LightShadowTechnique
        if let technique {
            guard let parsed = LightShadowTechnique(sceneName: technique.trimmingCharacters(in: .whitespacesAndNewlines)),
                  parsed != .inherit else {
                throw AtomicSceneAssetLoaderError.unsupportedLightShadowTechnique(
                    path: "\(path).technique", technique: technique, name: nil)
            }
            sceneTechnique = parsed
        } else {
            sceneTechnique = defaults.technique
        }
        return RendererShadowSettings(
            isEnabled: isEnabled ?? defaults.isEnabled,
            technique: sceneTechnique,
            mapSize: mapSize ?? defaults.mapSize,
            depthBias: depthBias ?? defaults.depthBias,
            slopeDepthBias: slopeDepthBias ?? defaults.slopeDepthBias,
            strength: strength ?? defaults.strength,
            softness: softness ?? defaults.softness,
            cascadeCount: cascadeCount ?? defaults.cascadeCount,
            normalBias: normalBias ?? defaults.normalBias,
            spotShadowMapSize: spotShadowMapSize ?? defaults.spotShadowMapSize,
            allowsRayTracedShadows: allowsRayTracedShadows ?? defaults.allowsRayTracedShadows,
            rayTracedShadowSamplesPerLight: rayTracedShadowSamplesPerLight
                ?? defaults.rayTracedShadowSamplesPerLight,
            rayTracedShadowDenoise: rayTracedShadowDenoise ?? defaults.rayTracedShadowDenoise
        )
    }
}

private struct RendererBloomSettingsFile: Decodable, Sendable {
    var isEnabled: Bool?
    var threshold: Float?
    var intensity: Float?
    var radius: Float?
    var softKnee: Float?
    var quality: String?

    func makeBloom(path: String, defaults: RendererBloomSettings) throws -> RendererBloomSettings {
        try RendererBloomSettings(
            isEnabled: isEnabled ?? defaults.isEnabled,
            threshold: threshold ?? defaults.threshold,
            intensity: intensity ?? defaults.intensity,
            radius: radius ?? defaults.radius,
            softKnee: softKnee ?? defaults.softKnee,
            quality: makeQuality(path: "\(path).quality", defaultValue: defaults.quality)
        )
    }

    private func makeQuality(path: String, defaultValue: BloomQuality) throws -> BloomQuality {
        switch quality {
        case nil:
            return defaultValue
        case "fixedKernel", "fixed_kernel":
            return .fixedKernel
        case "mipChain", "mip_chain":
            return .mipChain
        case let value?:
            throw AtomicSceneAssetLoaderError.unsupportedRenderSetting(path: path, value: value)
        }
    }
}

private struct RendererColorGradeSettingsFile: Decodable, Sendable {
    var isEnabled: Bool?
    var tint: Vector3Value?
    var saturation: Float?
    var contrast: Float?
    var lift: Float?
    var vignetteIntensity: Float?
    var vignetteRadius: Float?
    var vignetteSoftness: Float?

    func makeColorGrading(
        path: String,
        defaults: RendererColorGradeSettings
    ) throws -> RendererColorGradeSettings {
        try RendererColorGradeSettings(
            isEnabled: isEnabled ?? defaults.isEnabled,
            tint: tint?.makeVector(path: "\(path).tint") ?? defaults.tint,
            saturation: saturation ?? defaults.saturation,
            contrast: contrast ?? defaults.contrast,
            lift: lift ?? defaults.lift,
            vignetteIntensity: vignetteIntensity ?? defaults.vignetteIntensity,
            vignetteRadius: vignetteRadius ?? defaults.vignetteRadius,
            vignetteSoftness: vignetteSoftness ?? defaults.vignetteSoftness
        )
    }
}

private struct RendererAmbientOcclusionSettingsFile: Decodable, Sendable {
    var isEnabled: Bool?
    var intensity: Float?
    var radius: Float?
    var bias: Float?
    var radiusMode: String?
    var worldRadius: Float?
    var resolutionScale: Float?
    var upsampleFilter: String?
    var denoise: Float?
    var technique: String?
    var quality: String?

    func makeAmbientOcclusion(
        path: String,
        defaults: RendererAmbientOcclusionSettings
    ) throws -> RendererAmbientOcclusionSettings {
        try RendererAmbientOcclusionSettings(
            isEnabled: isEnabled ?? defaults.isEnabled,
            intensity: intensity ?? defaults.intensity,
            radius: radius ?? defaults.radius,
            bias: bias ?? defaults.bias,
            radiusMode: makeRadiusMode(path: "\(path).radiusMode", defaultValue: defaults.radiusMode),
            worldRadius: worldRadius ?? defaults.worldRadius,
            resolutionScale: resolutionScale ?? defaults.resolutionScale,
            upsampleFilter: makeRendererUpsampleFilter(
                upsampleFilter,
                path: "\(path).upsampleFilter",
                defaultValue: defaults.upsampleFilter
            ),
            denoiseStrength: denoise ?? defaults.denoiseStrength,
            technique: makeTechnique(path: "\(path).technique", defaultValue: defaults.technique),
            quality: makeQuality(path: "\(path).quality", defaultValue: defaults.quality)
        )
    }

    private func makeRadiusMode(
        path: String,
        defaultValue: RendererAmbientOcclusionRadiusMode
    ) throws -> RendererAmbientOcclusionRadiusMode {
        switch radiusMode {
        case nil:
            return defaultValue
        case "pixels":
            return .pixels
        case "world":
            return .world
        case let value?:
            throw AtomicSceneAssetLoaderError.unsupportedRenderSetting(path: path, value: value)
        }
    }

    private func makeTechnique(
        path: String,
        defaultValue: RendererAmbientOcclusionTechnique
    ) throws -> RendererAmbientOcclusionTechnique {
        switch technique {
        case nil:
            return defaultValue
        case "ssao":
            return .ssao
        case "gtao":
            return .gtao
        case let value?:
            throw AtomicSceneAssetLoaderError.unsupportedRenderSetting(path: path, value: value)
        }
    }

    private func makeQuality(
        path: String,
        defaultValue: RendererAmbientOcclusionQuality
    ) throws -> RendererAmbientOcclusionQuality {
        switch quality {
        case nil:
            return defaultValue
        case "balanced":
            return .balanced
        case "high":
            return .high
        case let value?:
            throw AtomicSceneAssetLoaderError.unsupportedRenderSetting(path: path, value: value)
        }
    }
}

private struct SceneEnvironmentFile: Decodable, Sendable {
    var background: SceneBackgroundFile?
    var ambient: Vector3Value?
    var lighting: SceneEnvironmentLightingFile?
    var imageBasedLighting: SceneImageBasedLightingFile?

    func makeEnvironment(path: String, baseURL: URL) throws -> SceneEnvironment {
        try SceneEnvironment(
            background: background?.makeBackground(path: "\(path).background", baseURL: baseURL) ?? .rendererDefault,
            ambientLight: ambient.map { SceneAmbientLight.color(try $0.makeVector(path: "\(path).ambient")) } ?? .rendererDefault,
            lighting: lighting?.makeLighting(path: "\(path).lighting"),
            imageBasedLighting: imageBasedLighting?.makeImageBasedLighting(path: "\(path).imageBasedLighting")
        )
    }
}

private struct SceneEnvironmentLightingFile: Decodable, Sendable {
    var color: Vector3Value?
    var colorEncoding: String?
    var intensity: Float?

    func makeLighting(path: String) throws -> SceneEnvironmentLighting {
        try SceneEnvironmentLighting(
            color: color?.makeVector(path: "\(path).color") ?? Vector3(1, 1, 1),
            colorEncoding: makeColorEncoding(path: "\(path).colorEncoding"),
            intensity: intensity ?? 0
        )
    }

    private func makeColorEncoding(path: String) throws -> ColorEncoding {
        switch colorEncoding {
        case nil:
            return .sRGB
        case "sRGB", "srgb":
            return .sRGB
        case "linear":
            return .linear
        case let value?:
            throw AtomicSceneAssetLoaderError.unsupportedColorEncoding(path: path, encoding: value)
        }
    }
}

private struct SceneImageBasedLightingFile: Decodable, Sendable {
    var diffuseColor: Vector3Value?
    var specularColor: Vector3Value?
    var colorEncoding: String?
    var diffuseIntensity: Float?
    var specularIntensity: Float?

    func makeImageBasedLighting(path: String) throws -> SceneImageBasedLighting {
        try SceneImageBasedLighting(
            diffuseColor: diffuseColor?.makeVector(path: "\(path).diffuseColor") ?? Vector3(1, 1, 1),
            specularColor: specularColor?.makeVector(path: "\(path).specularColor") ?? Vector3(1, 1, 1),
            colorEncoding: makeColorEncoding(path: "\(path).colorEncoding"),
            diffuseIntensity: diffuseIntensity ?? 0,
            specularIntensity: specularIntensity ?? 0
        )
    }

    private func makeColorEncoding(path: String) throws -> ColorEncoding {
        switch colorEncoding {
        case nil:
            return .sRGB
        case "sRGB", "srgb":
            return .sRGB
        case "linear":
            return .linear
        case let value?:
            throw AtomicSceneAssetLoaderError.unsupportedColorEncoding(path: path, encoding: value)
        }
    }
}

private struct SceneBackgroundFile: Decodable, Sendable {
    var type: String?
    var color: Vector3Value?
    var colorEncoding: String?
    /// Cubemap file path (relative to the scene document), for `type == "cubemap"`.
    var file: String?
    var zenithColor: Vector3Value?
    var horizonColor: Vector3Value?
    var groundColor: Vector3Value?
    var sunDirection: Vector3Value?
    var sunColor: Vector3Value?
    var sunIntensity: Float?
    var sunGlowExponent: Float?
    var noiseLayers: [ProceduralSkyNoiseLayerFile]?
    var stars: ProceduralSkyStarsFile?

    func makeBackground(path: String, baseURL: URL) throws -> SceneBackground {
        switch type ?? "color" {
        case "rendererDefault":
            return .rendererDefault
        case "color":
            return try .color(
                color?.makeVector(path: "\(path).color") ?? Vector3(0, 0, 0),
                colorEncoding: makeColorEncoding(path: "\(path).colorEncoding")
            )
        case "proceduralSky":
            // Missing fields fall back to ProceduralSky's authored defaults so a sparse
            // background block still produces a sensible sky.
            let defaults = ProceduralSky()
            return try .proceduralSky(
                ProceduralSky(
                    zenithColor: zenithColor?.makeVector(path: "\(path).zenithColor") ?? defaults.zenithColor,
                    horizonColor: horizonColor?.makeVector(path: "\(path).horizonColor") ?? defaults.horizonColor,
                    groundColor: groundColor?.makeVector(path: "\(path).groundColor") ?? defaults.groundColor,
                    colorEncoding: makeColorEncoding(path: "\(path).colorEncoding"),
                    sunDirection: sunDirection?.makeVector(path: "\(path).sunDirection") ?? defaults.sunDirection,
                    sunColor: sunColor?.makeVector(path: "\(path).sunColor") ?? defaults.sunColor,
                    sunIntensity: sunIntensity ?? defaults.sunIntensity,
                    sunGlowExponent: sunGlowExponent ?? defaults.sunGlowExponent,
                    noiseLayers: try makeNoiseLayers(path: "\(path).noiseLayers"),
                    stars: try stars?.makeStars(path: "\(path).stars") ?? defaults.stars
                )
            )
        case "cubemap":
            guard let file, !file.isEmpty else {
                throw AtomicSceneAssetLoaderError.unsupportedBackgroundType(
                    path: "\(path).file", type: "cubemap requires a file path")
            }
            return try .cubemap(
                url: SceneAssetReferenceContainment.resolveURL(
                    reference: file,
                    baseURL: baseURL,
                    path: "\(path).file"
                ),
                colorEncoding: makeColorEncoding(path: "\(path).colorEncoding"))
        case let value:
            throw AtomicSceneAssetLoaderError.unsupportedBackgroundType(path: "\(path).type", type: value)
        }
    }

    private func makeColorEncoding(path: String) throws -> ColorEncoding {
        switch colorEncoding {
        case nil:
            return .sRGB
        case "sRGB", "srgb":
            return .sRGB
        case "linear":
            return .linear
        case let value?:
            throw AtomicSceneAssetLoaderError.unsupportedColorEncoding(path: path, encoding: value)
        }
    }

    private func makeNoiseLayers(path: String) throws -> [ProceduralSkyNoiseLayer] {
        guard let noiseLayers else { return ProceduralSky().noiseLayers }
        return try noiseLayers.enumerated().map { index, layer in
            try layer.makeLayer(path: "\(path)[\(index)]")
        }
    }
}

private struct ProceduralSkyNoiseLayerFile: Decodable, Sendable {
    var isEnabled: Bool?
    var seed: UInt32?
    var color: Vector3Value?
    var opacity: Float?
    var scale: Float?
    var coverage: Float?
    var softness: Float?
    var drift: Vector2Value?
    var blendMode: String?

    func makeLayer(path: String) throws -> ProceduralSkyNoiseLayer {
        let defaults = ProceduralSkyNoiseLayer()
        return try ProceduralSkyNoiseLayer(
            isEnabled: isEnabled ?? ((opacity ?? defaults.opacity) > 0),
            seed: seed ?? defaults.seed,
            color: color?.makeVector(path: "\(path).color") ?? defaults.color,
            opacity: opacity ?? defaults.opacity,
            scale: scale ?? defaults.scale,
            coverage: coverage ?? defaults.coverage,
            softness: softness ?? defaults.softness,
            drift: drift?.makeVector(path: "\(path).drift") ?? defaults.drift,
            blendMode: makeBlendMode(path: "\(path).blendMode")
        )
    }

    private func makeBlendMode(path: String) throws -> ProceduralSkyNoiseLayerBlendMode {
        switch blendMode {
        case nil, "alpha":
            return .alpha
        case "additive":
            return .additive
        case "multiply":
            return .multiply
        case let value?:
            throw AtomicSceneAssetLoaderError.unsupportedSkyNoiseBlendMode(path: path, mode: value)
        }
    }
}

private struct ProceduralSkyStarsFile: Decodable, Sendable {
    var isEnabled: Bool?
    var seed: UInt32?
    var density: Float?
    var brightness: Float?
    var size: Float?
    var color: Vector3Value?

    func makeStars(path: String) throws -> ProceduralSkyStars {
        let defaults = ProceduralSkyStars()
        return try ProceduralSkyStars(
            isEnabled: isEnabled ?? ((density ?? defaults.density) > 0),
            seed: seed ?? defaults.seed,
            density: density ?? defaults.density,
            brightness: brightness ?? defaults.brightness,
            size: size ?? defaults.size,
            color: color?.makeVector(path: "\(path).color") ?? defaults.color
        )
    }
}

private struct SceneCameraFile: Decodable, Sendable {
    var name: String?
    var position: Vector3Value
    var rotation: Vector3Value?
    var lookAt: Vector3Value?
    var fov: Float?
    var fovAxis: String?
    var near: Float?
    var far: Float?
    var aperture: Float?
    var focusDistance: Float?
    var active: Bool?

    func makeCamera(path: String) throws -> SceneCameraAsset {
        try SceneCameraAsset(
            name: name ?? "Camera",
            position: position.makeVector(path: "\(path).position"),
            rotation: rotation?.makeVector(path: "\(path).rotation") ?? .zero,
            lookAt: lookAt?.makeVector(path: "\(path).lookAt"),
            fov: fov ?? 65,
            fovAxis: makeCameraFieldOfViewAxis(fovAxis, path: "\(path).fovAxis"),
            near: near ?? 0.1,
            far: far ?? 1000,
            aperture: aperture ?? CameraComponent.defaultAperture,
            focusDistance: focusDistance ?? CameraComponent.defaultFocusDistance,
            isActive: active ?? false
        )
    }
}

private struct SceneLightFile: Decodable, Sendable {
    var name: String?
    var type: String?
    var color: Vector3Value?
    var intensity: Float?
    var intensityUnit: String?
    var intensityMultiplier: Float?
    var range: Float?
    var luxAtDistance: Float?
    var sourceRadius: Float?
    var castsShadows: Bool?
    /// Spot cone half-angles in degrees (ignored by other light types).
    var innerConeAngle: Float?
    var outerConeAngle: Float?
    var position: Vector3Value?
    var rotation: Vector3Value?
    /// Area rect extent in meters (only meaningful for `"area"`; optional v1 additions).
    var areaWidth: Float?
    var areaHeight: Float?
    var isTwoSided: Bool?
    var volumetricMultiplier: Float?
    /// Optional additions. Absent decodes to the defaults these archives already behaved as
    /// (`"smooth"` / `"shadowMap"` / `0`), so archives written before the fields existed are unchanged.
    var distanceFalloff: String?
    var shadowTechnique: String?
    var angularRadius: Float?

    func makeLight(path: String) throws -> SceneLightAsset {
        try SceneLightAsset(
            name: name ?? "Light",
            type: makeLightType(type, path: "\(path).type", name: name),
            color: color?.makeVector(path: "\(path).color") ?? Vector3(1, 1, 1),
            intensity: intensity ?? 1,
            intensityUnit: try makeLightIntensityUnit(intensityUnit, path: "\(path).intensityUnit", name: name),
            intensityMultiplier: max(0, intensityMultiplier ?? 1),
            range: range ?? 10,
            luxAtDistance: sanitizedLuxAtDistance(luxAtDistance),
            sourceRadius: max(0, sourceRadius ?? LightComponent.defaultSourceRadius),
            castsShadows: castsShadows ?? false,
            innerConeAngle: makeConeRadians(innerConeAngle, fallback: LightComponent.defaultInnerConeAngle),
            outerConeAngle: makeConeRadians(outerConeAngle, fallback: LightComponent.defaultOuterConeAngle),
            position: position?.makeVector(path: "\(path).position") ?? .zero,
            rotation: rotation?.makeVector(path: "\(path).rotation") ?? .zero,
            areaWidth: max(0, areaWidth ?? LightComponent.defaultAreaExtent),
            areaHeight: max(0, areaHeight ?? LightComponent.defaultAreaExtent),
            isTwoSided: isTwoSided ?? false,
            volumetricMultiplier: max(0, volumetricMultiplier ?? 1),
            distanceFalloff: try makeLightDistanceFalloff(
                distanceFalloff, path: "\(path).distanceFalloff", name: name),
            shadowTechnique: try makeLightShadowTechnique(
                shadowTechnique, path: "\(path).shadowTechnique", name: name),
            angularRadius: max(0, angularRadius ?? 0)
        )
    }
}

/// `.ascene` stores spot cone half-angles in degrees (human-friendly); the engine works in radians.
private func makeConeRadians(_ degrees: Float?, fallback: Float) -> Float {
    guard let degrees else { return fallback }
    return degrees * .pi / 180
}

private struct SceneMeshFile: Decodable, Sendable {
    var name: String?
    var mesh: String?
    var primitive: ProceduralMeshSource?
    var procedural: ProceduralMeshSource?
    var material: SceneMaterialFile?
    var position: Vector3Value?
    var rotation: Vector3Value?
    var scale: Vector3Value?

    @MainActor
    func makeMesh(
        path: String,
        baseURL: URL,
        context: AssetLoadingContext,
        proceduralMeshes: ProceduralMeshGeneratorRegistry,
        proceduralCache: inout [ProceduralMeshSource: MeshAsset],
        issues: SceneAssetIssueCollector
    ) async throws -> SceneMeshAsset? {
        try await issues.checkpoint()
        guard let meshAsset = try await makeMeshAsset(
            path: path,
            baseURL: baseURL,
            context: context,
            proceduralMeshes: proceduralMeshes,
            proceduralCache: &proceduralCache,
            issues: issues
        ) else {
            return nil
        }
        let materialAsset = try await material?.makeMaterial(
            baseURL: baseURL,
            context: context,
            path: "\(path).material",
            ownerName: name,
            issues: issues
        )

        return try SceneMeshAsset(
            name: name ?? defaultName,
            mesh: meshAsset,
            material: materialAsset,
            materialAssetReference: material?.asset,
            position: position?.makeVector(path: "\(path).position") ?? .zero,
            rotation: rotation?.makeVector(path: "\(path).rotation") ?? .zero,
            scale: scale?.makeVector(path: "\(path).scale") ?? Vector3(1, 1, 1),
            proceduralSource: proceduralSource?.source
        )
    }

    private var defaultName: String {
        if let mesh {
            return URL(fileURLWithPath: mesh).deletingPathExtension().lastPathComponent
        }
        return proceduralSource?.source.type ?? "Procedural Mesh"
    }

    private var proceduralSource: (field: String, source: ProceduralMeshSource)? {
        if let procedural {
            return ("procedural", procedural)
        }
        if let primitive {
            return ("primitive", primitive)
        }
        return nil
    }

    @MainActor
    private func makeMeshAsset(
        path: String,
        baseURL: URL,
        context: AssetLoadingContext,
        proceduralMeshes: ProceduralMeshGeneratorRegistry,
        proceduralCache: inout [ProceduralMeshSource: MeshAsset],
        issues: SceneAssetIssueCollector
    ) async throws -> MeshAsset? {
        guard primitive == nil || procedural == nil else {
            throw AtomicSceneAssetLoaderError.invalidMeshSource(path: path, name: name)
        }

        switch (mesh, proceduralSource) {
        case (.some(let mesh), .none):
            do {
                let meshURL = try SceneAssetReferenceContainment.resolveURL(
                    reference: mesh,
                    baseURL: baseURL,
                    path: "\(path).mesh"
                )
                let asset = try await context.registry.load(
                    AssetLoadRequest(url: meshURL, requestedKind: .mesh),
                    context: context
                )

                guard case .mesh(let meshAsset) = asset else {
                    throw AtomicSceneAssetLoaderError.loadedUnexpectedAssetKind(path: "\(path).mesh", url: meshURL)
                }

                return meshAsset
            } catch is CancellationError {
                throw CancellationError()
            } catch {
                // Legacy flat mesh entries degrade by skipping the entry (containment
                // violations included); the issue keeps the bad reference visible to the host.
                issues.record(SceneAssetIssue(
                    kind: .missingMeshFile,
                    path: "\(path).mesh",
                    ownerName: name,
                    referencedPath: mesh,
                    underlyingErrorDescription: String(describing: error)
                ))
                return nil
            }
        case (.none, .some(let procedural)):
            let source = procedural.source
            if let cached = proceduralCache[source] {
                return cached
            }
            let meshAsset: MeshAsset
            do {
                meshAsset = try proceduralMeshes.makeMeshAsset(from: source)
            } catch ProceduralMeshGeneratorError.unsupportedType(let type) {
                throw AtomicSceneAssetLoaderError.unsupportedProceduralType(
                    path: "\(path).\(procedural.field).type",
                    type: type,
                    name: name
                )
            }
            proceduralCache[source] = meshAsset
            return meshAsset
        case (.some, .some), (.none, .none):
            throw AtomicSceneAssetLoaderError.invalidMeshSource(path: path, name: name)
        }
    }

    func makeSelfContainedMesh(
        path: String,
        baseURL: URL,
        proceduralCache: inout [ProceduralMeshSource: MeshAsset],
        issues: inout [SceneAssetIssue]
    ) throws -> SceneMeshAsset? {
        try Task.checkCancellation()
        guard let meshAsset = try makeSelfContainedMeshAsset(
            path: path,
            proceduralCache: &proceduralCache,
            issues: &issues
        ) else {
            return nil
        }
        let materialAsset = try material?.makeInlineMaterial(
            baseURL: baseURL,
            path: "\(path).material",
            ownerName: name,
            issues: &issues
        )

        return try SceneMeshAsset(
            name: name ?? defaultName,
            mesh: meshAsset,
            material: materialAsset,
            materialAssetReference: material?.asset,
            position: position?.makeVector(path: "\(path).position") ?? .zero,
            rotation: rotation?.makeVector(path: "\(path).rotation") ?? .zero,
            scale: scale?.makeVector(path: "\(path).scale") ?? Vector3(1, 1, 1),
            proceduralSource: proceduralSource?.source
        )
    }

    private func makeSelfContainedMeshAsset(
        path: String,
        proceduralCache: inout [ProceduralMeshSource: MeshAsset],
        issues: inout [SceneAssetIssue]
    ) throws -> MeshAsset? {
        guard primitive == nil || procedural == nil else {
            throw AtomicSceneAssetLoaderError.invalidMeshSource(path: path, name: name)
        }

        switch (mesh, proceduralSource) {
        case (.some(let mesh), .none):
            issues.append(SceneAssetIssue(
                kind: .missingMeshFile,
                path: "\(path).mesh",
                ownerName: name,
                referencedPath: mesh,
                underlyingErrorDescription: "External mesh references require AssetRegistry-backed loading"
            ))
            return nil
        case (.none, .some(let procedural)):
            let source = procedural.source
            if let cached = proceduralCache[source] {
                return cached
            }
            do {
                let meshAsset = try makeBuiltInSelfContainedMeshAsset(from: source)
                proceduralCache[source] = meshAsset
                return meshAsset
            } catch ProceduralMeshGeneratorError.unsupportedType(let type) {
                throw AtomicSceneAssetLoaderError.unsupportedProceduralType(
                    path: "\(path).\(procedural.field).type",
                    type: type,
                    name: name
                )
            }
        case (.some, .some), (.none, .none):
            throw AtomicSceneAssetLoaderError.invalidMeshSource(path: path, name: name)
        }
    }
}

/// A `CodingKey` for the arbitrary namespace strings inside a node's opaque `components` bag.
private struct DynamicComponentKey: CodingKey {
    var stringValue: String
    var intValue: Int? { nil }

    init(stringValue: String) {
        self.stringValue = stringValue
    }

    init?(intValue: Int) {
        nil
    }
}

/// One node descriptor in an `.ascene` or `.arecipe` document. Internal rather than file-private so
/// the procedural-asset recipe loader (`AssetRecipe.swift`) decodes the *same* node grammar — a
/// recipe is a scene with parameters and a seed, so there must
/// be exactly one node parser, not a second one that drifts.
struct SceneNodeFile: Decodable, Sendable {
    private var name: String?
    private var visible: Bool?
    private var selectable: Bool?
    private var mesh: String?
    private var primitive: ProceduralMeshSource?
    private var procedural: ProceduralMeshSource?
    private var recipe: SceneRecipeReferenceFile?
    private var repeatSource: SceneRepeatFile?
    private var choice: SceneChoiceFile?
    private var scatter: SceneScatterFile?
    private var material: SceneMaterialFile?
    private var camera: SceneNodeCameraFile?
    private var light: SceneNodeLightFile?
    private var particles: SceneParticleEmitterAsset?
    private var lightAnimation: SceneLightAnimationAsset?
    private var position: Vector3Value?
    private var rotation: Vector3Value?
    private var scale: Vector3Value?
    /// Opaque, namespaced host component payloads. Absent field decodes to an empty bag.
    private var components: SceneNodeComponentBag = SceneNodeComponentBag()
    private var children: [SceneNodeFile]?

    private enum CodingKeys: String, CodingKey {
        case name, visible, selectable, mesh, primitive, procedural, recipe, material
        case camera, light, position, rotation, scale, components, children, particles, lightAnimation
        case choice, scatter
        case repeatSource = "repeat"
    }

    init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        name = try container.decodeIfPresent(String.self, forKey: .name)
        visible = try container.decodeIfPresent(Bool.self, forKey: .visible)
        selectable = try container.decodeIfPresent(Bool.self, forKey: .selectable)
        mesh = try container.decodeIfPresent(String.self, forKey: .mesh)
        primitive = try container.decodeIfPresent(ProceduralMeshSource.self, forKey: .primitive)
        procedural = try container.decodeIfPresent(ProceduralMeshSource.self, forKey: .procedural)
        recipe = try container.decodeIfPresent(SceneRecipeReferenceFile.self, forKey: .recipe)
        repeatSource = try container.decodeIfPresent(SceneRepeatFile.self, forKey: .repeatSource)
        choice = try container.decodeIfPresent(SceneChoiceFile.self, forKey: .choice)
        scatter = try container.decodeIfPresent(SceneScatterFile.self, forKey: .scatter)
        material = try container.decodeIfPresent(SceneMaterialFile.self, forKey: .material)
        camera = try container.decodeIfPresent(SceneNodeCameraFile.self, forKey: .camera)
        light = try container.decodeIfPresent(SceneNodeLightFile.self, forKey: .light)
        particles = try container.decodeIfPresent(SceneParticleEmitterAsset.self, forKey: .particles)
        lightAnimation = try container.decodeIfPresent(SceneLightAnimationAsset.self, forKey: .lightAnimation)
        try particles?.validate()
        try lightAnimation?.validate()
        if lightAnimation != nil && light == nil { throw EffectAssetError.invalid }
        position = try container.decodeIfPresent(Vector3Value.self, forKey: .position)
        rotation = try container.decodeIfPresent(Vector3Value.self, forKey: .rotation)
        scale = try container.decodeIfPresent(Vector3Value.self, forKey: .scale)
        components = Self.decodeComponentBag(from: container, name: name)
        children = try container.decodeIfPresent([SceneNodeFile].self, forKey: .children)
    }

    /// Decodes the opaque `components` bag, failing soft per entry: a namespace whose payload is not
    /// a decodable JSON value is skipped and logged, never failing the whole scene load. An absent
    /// or non-object `components` field yields an empty bag.
    private static func decodeComponentBag(
        from container: KeyedDecodingContainer<CodingKeys>,
        name: String?
    ) -> SceneNodeComponentBag {
        guard container.contains(.components) else {
            return SceneNodeComponentBag()
        }
        guard
            let nested = try? container.nestedContainer(
                keyedBy: DynamicComponentKey.self,
                forKey: .components
            )
        else {
            AtomicLog.logger("SceneAsset").warning(
                "Ignoring malformed `components` bag on node \(name ?? "<unnamed>"): expected an object."
            )
            return SceneNodeComponentBag()
        }

        var entries: [String: JSONValue] = [:]
        for key in nested.allKeys {
            do {
                entries[key.stringValue] = try nested.decode(JSONValue.self, forKey: key)
            } catch {
                AtomicLog.logger("SceneAsset").warning(
                    """
                    Skipping malformed component payload for namespace \
                    \(key.stringValue) on node \(name ?? "<unnamed>"): \
                    \(String(describing: error))
                    """
                )
            }
        }
        return SceneNodeComponentBag(entries: entries)
    }

    @MainActor
    func makeNode(
        path: String,
        baseURL: URL,
        context: AssetLoadingContext,
        proceduralMeshes: ProceduralMeshGeneratorRegistry,
        proceduralCache: inout [ProceduralMeshSource: MeshAsset],
        issues: SceneAssetIssueCollector,
        bindings: RecipeParameterBindings = .empty,
        seed: RecipeSeedContext = RecipeSeedContext(rootSeed: 0)
    ) async throws -> SceneNodeAsset {
        try issues.enterNode()
        defer { issues.leaveNode() }
        try await issues.checkpoint()
        let meshAsset = try await makeOptionalMeshAsset(
            path: path,
            baseURL: baseURL,
            context: context,
            proceduralMeshes: proceduralMeshes,
            proceduralCache: &proceduralCache,
            issues: issues,
            bindings: bindings
        )

        // A choice resolves before the authored children for the same reason a recipe expansion
        // does: what the seed placed is the base, and anything authored on the node reads as an
        // addition on top of it.
        var childNodes: [SceneNodeAsset] = []
        if let choice, let option = choice.pick(seed: seed) {
            for (index, node) in option.nodes.enumerated() {
                var picked = try await node.makeNode(
                    path: "\(path).choice[\(index)]",
                    baseURL: baseURL,
                    context: context,
                    proceduralMeshes: proceduralMeshes,
                    proceduralCache: &proceduralCache,
                    issues: issues,
                    bindings: bindings,
                    seed: seed.child("choice").child(node.seedComponent(index: index))
                )
                picked.isGeneratedContent = true
                childNodes.append(picked)
            }
        }
        if let recipe {
            childNodes = try await recipe.expand(
                path: "\(path).recipe",
                ownerName: name,
                baseURL: baseURL,
                context: context,
                proceduralMeshes: proceduralMeshes,
                proceduralCache: &proceduralCache,
                issues: issues
            )
        }
        // A repeat lays its authored children out `count` times, and a scatter spreads them over a
        // region. Both keep instance 0 AS the authored subtree, so what the document declares stays
        // editable and serializable; the rest are generated beside it.
        let plan = repeatSource?.makeDescriptor(bindings: bindings).plan()
        let scatterPlacements = scatter?.makeDescriptor(bindings: bindings).placements(seed: seed.child("scatter")) ?? []
        let copies = max(plan?.count ?? 1, scatterPlacements.count + 1)
        childNodes.reserveCapacity(childNodes.count + (children?.count ?? 0) * copies)
        for copy in 0..<copies {
            let copyBindings = repeatBindings(bindings, copy: copy, count: copies)
            for (index, child) in (children ?? []).enumerated() {
                var node = try await child.makeNode(
                    path: copies > 1 ? "\(path).children[\(index)]#\(copy)" : "\(path).children[\(index)]",
                    baseURL: baseURL,
                    context: context,
                    proceduralMeshes: proceduralMeshes,
                    proceduralCache: &proceduralCache,
                    issues: issues,
                    bindings: copyBindings,
                    // Each copy gets its own seed branch, so a scatter or a choice *inside* a
                    // repeated subtree varies per copy instead of resolving identically N times.
                    seed: copies > 1
                        ? seed.child(child.seedComponent(index: index)).child("#\(copy)")
                        : seed.child(child.seedComponent(index: index))
                )
                if copy > 0 {
                    if let plan, copy < plan.count {
                        node.position = node.position + plan.step * Float(copy)
                    }
                    if copy - 1 < scatterPlacements.count {
                        let placement = scatterPlacements[copy - 1]
                        node.position = node.position + placement.position
                        node.rotation = Vector3(node.rotation.x, node.rotation.y + placement.yaw, node.rotation.z)
                        node.scale = node.scale * placement.scale
                    }
                    node.isGeneratedContent = true
                }
                childNodes.append(node)
            }
        }
        let materialAsset: MaterialAsset?
        if meshAsset != nil {
            materialAsset = try await material?.makeMaterial(
                baseURL: baseURL,
                context: context,
                path: "\(path).material",
                ownerName: name,
                issues: issues
            )
        } else {
            materialAsset = nil
        }

        return try SceneNodeAsset(
            name: name ?? defaultName,
            isVisible: visible ?? true,
            isSelectable: selectable ?? true,
            position: position?.makeVector(path: "\(path).position", bindings: bindings) ?? .zero,
            rotation: rotation?.makeVector(path: "\(path).rotation", bindings: bindings) ?? .zero,
            scale: scale?.makeVector(path: "\(path).scale", bindings: bindings) ?? Vector3(1, 1, 1),
            mesh: meshAsset,
            material: materialAsset,
            materialAssetReference: meshAsset == nil ? nil : material?.asset,
            recipeAssetReference: recipe?.asset,
            recipeParameterOverrides: recipe?.parameters ?? [:],
            recipeSeed: recipe?.seed ?? 0,
            camera: camera?.makeCamera(path: "\(path).camera"),
            light: light?.makeLight(path: "\(path).light", name: name),
            particles: particles,
            lightAnimation: lightAnimation,
            components: components,
            children: childNodes,
            // Unresolved on purpose: inside a recipe the payload may hold `{ param: … }` references,
            // and writing the placement's resolved numbers back would destroy the binding on the
            // next save.
            proceduralSource: meshAsset == nil ? nil : proceduralSource?.source,
            repeatSource: repeatSource?.raw,
            choiceSource: choice?.raw,
            scatterSource: scatter?.raw
        )
    }

    /// This node's stable identity for seeding: its name when it has one, its index otherwise.
    ///
    /// A name survives inserting a sibling above the node, so naming the parts of an asset is also
    /// what pins their variation.
    func seedComponent(index: Int) -> String {
        name.map { $0.isEmpty ? "[\(index)]" : $0 } ?? "[\(index)]"
    }

    /// Bindings for one copy of a run: the enclosing ones plus `$index`/`$total`/`$seed`/`$fraction`.
    /// Outside a repeat this returns the enclosing bindings untouched, so an ordinary node pays
    /// nothing.
    private func repeatBindings(
        _ bindings: RecipeParameterBindings,
        copy: Int,
        count: Int
    ) -> RecipeParameterBindings {
        guard let repeatSource, count > 0 else { return bindings }
        return bindings.adding(RepeatBindingKeys.values(
            index: copy,
            total: count,
            seed: repeatSource.makeDescriptor(bindings: bindings).seed
        ))
    }

    private var defaultName: String {
        if let mesh {
            return URL(fileURLWithPath: mesh).deletingPathExtension().lastPathComponent
        }
        if let proceduralSource {
            return proceduralSource.source.type
        }
        if let recipe {
            return URL(fileURLWithPath: recipe.asset).deletingPathExtension().lastPathComponent
        }
        return "Node"
    }

    private var proceduralSource: (field: String, source: ProceduralMeshSource)? {
        if let procedural {
            return ("procedural", procedural)
        }
        if let primitive {
            return ("primitive", primitive)
        }
        return nil
    }

    @MainActor
    private func makeOptionalMeshAsset(
        path: String,
        baseURL: URL,
        context: AssetLoadingContext,
        proceduralMeshes: ProceduralMeshGeneratorRegistry,
        proceduralCache: inout [ProceduralMeshSource: MeshAsset],
        issues: SceneAssetIssueCollector,
        bindings: RecipeParameterBindings = .empty
    ) async throws -> MeshAsset? {
        guard primitive == nil || procedural == nil else {
            throw AtomicSceneAssetLoaderError.invalidMeshSource(path: path, name: name)
        }

        switch (mesh, proceduralSource) {
        case (.some(let mesh), .none):
            do {
                let meshURL = try SceneAssetReferenceContainment.resolveURL(
                    reference: mesh,
                    baseURL: baseURL,
                    path: "\(path).mesh"
                )
                let asset = try await context.registry.load(
                    AssetLoadRequest(url: meshURL, requestedKind: .mesh),
                    context: context
                )

                guard case .mesh(let meshAsset) = asset else {
                    throw AtomicSceneAssetLoaderError.loadedUnexpectedAssetKind(path: "\(path).mesh", url: meshURL)
                }

                return meshAsset
            } catch is CancellationError {
                throw CancellationError()
            } catch {
                // An unresolvable mesh-file reference (containment violations included)
                // must not fail the whole scene: the node keeps its transform/children
                // without a mesh and the issue is reported. Procedural/authoring errors
                // below stay strict because they are scene-file mistakes.
                issues.record(SceneAssetIssue(
                    kind: .missingMeshFile,
                    path: "\(path).mesh",
                    ownerName: name,
                    referencedPath: mesh,
                    underlyingErrorDescription: String(describing: error)
                ))
                return nil
            }
        case (.none, .some(let procedural)):
            let source = procedural.source.resolvingRecipeReferences(bindings: bindings)
            if let cached = proceduralCache[source] {
                return cached
            }
            let meshAsset: MeshAsset
            do {
                meshAsset = try proceduralMeshes.makeMeshAsset(from: source)
            } catch ProceduralMeshGeneratorError.unsupportedType(let type) {
                throw AtomicSceneAssetLoaderError.unsupportedProceduralType(
                    path: "\(path).\(procedural.field).type",
                    type: type,
                    name: name
                )
            }
            proceduralCache[source] = meshAsset
            return meshAsset
        case (.some, .some):
            throw AtomicSceneAssetLoaderError.invalidMeshSource(path: path, name: name)
        case (.none, .none):
            return nil
        }
    }

    /// Explicit frames keep value preparation off the limited worker call stack. Child requests are
    /// produced lazily, preserving depth-first issue/cache order without eagerly expanding repeats.
    private final class SelfContainedFrame {
        let source: SceneNodeFile
        let path: String
        let seed: RecipeSeedContext
        let generated: Bool
        let repeatOffset: Vector3?
        let scatterPlacement: AssetScatterDescriptor.Placement?
        var meshAsset: MeshAsset?
        var prepared = false
        var builtChildren: [SceneNodeAsset] = []
        private let choices: [SceneNodeFile]
        private let plan: AssetRepeatDescriptor.Plan?
        private let placements: [AssetScatterDescriptor.Placement]
        private let copies: Int
        private var choiceIndex = 0
        private var copyIndex = 0
        private var childIndex = 0

        init(source: SceneNodeFile, path: String, seed: RecipeSeedContext,
             generated: Bool = false, repeatOffset: Vector3? = nil,
             scatterPlacement: AssetScatterDescriptor.Placement? = nil) {
            self.source = source
            self.path = path
            self.seed = seed
            self.generated = generated
            self.repeatOffset = repeatOffset
            self.scatterPlacement = scatterPlacement
            choices = source.choice?.pick(seed: seed)?.nodes ?? []
            plan = source.repeatSource?.makeDescriptor(bindings: .empty).plan()
            placements = source.scatter?.makeDescriptor(bindings: .empty).placements(seed: seed.child("scatter")) ?? []
            copies = max(plan?.count ?? 1, placements.count + 1)
        }

        func nextChild() -> SelfContainedFrame? {
            if choiceIndex < choices.count {
                let index = choiceIndex
                choiceIndex += 1
                let child = choices[index]
                return SelfContainedFrame(source: child, path: "\(path).choice[\(index)]",
                    seed: seed.child("choice").child(child.seedComponent(index: index)), generated: true)
            }
            let children = source.children ?? []
            guard !children.isEmpty, copyIndex < copies else { return nil }
            let index = childIndex
            let copy = copyIndex
            childIndex += 1
            if childIndex == children.count { childIndex = 0; copyIndex += 1 }
            let child = children[index]
            return SelfContainedFrame(source: child,
                path: copies > 1 ? "\(path).children[\(index)]#\(copy)" : "\(path).children[\(index)]",
                seed: copies > 1 ? seed.child(child.seedComponent(index: index)).child("#\(copy)")
                    : seed.child(child.seedComponent(index: index)),
                generated: copy > 0,
                repeatOffset: plan.flatMap { copy > 0 && copy < $0.count ? $0.step * Float(copy) : nil },
                scatterPlacement: copy > 0 && copy - 1 < placements.count ? placements[copy - 1] : nil)
        }
    }

    func makeSelfContainedNode(
        path: String,
        baseURL: URL,
        proceduralCache: inout [ProceduralMeshSource: MeshAsset],
        issues: inout [SceneAssetIssue],
        seed: RecipeSeedContext = RecipeSeedContext(rootSeed: 0)
    ) throws -> SceneNodeAsset {
        var stack = [SelfContainedFrame(source: self, path: path, seed: seed)]
        while let frame = stack.last {
            try Task.checkCancellation()
            if !frame.prepared {
                frame.meshAsset = try frame.source.makeSelfContainedOptionalMeshAsset(
                    path: frame.path, proceduralCache: &proceduralCache, issues: &issues)
                if let recipe = frame.source.recipe {
                    issues.append(SceneAssetIssue(kind: .missingRecipeFile,
                        path: "\(frame.path).recipe.asset", ownerName: frame.source.name,
                        referencedPath: recipe.asset,
                        underlyingErrorDescription: "Recipe references require AssetRegistry-backed loading"))
                }
                frame.prepared = true
            }
            if let child = frame.nextChild() {
                stack.append(child)
                continue
            }
            var node = try frame.source.finishSelfContainedNode(path: frame.path, baseURL: baseURL,
                meshAsset: frame.meshAsset, childNodes: frame.builtChildren, issues: &issues)
            if let offset = frame.repeatOffset { node.position = node.position + offset }
            if let placement = frame.scatterPlacement {
                node.position = node.position + placement.position
                node.rotation = Vector3(node.rotation.x, node.rotation.y + placement.yaw, node.rotation.z)
                node.scale = node.scale * placement.scale
            }
            if frame.generated { node.isGeneratedContent = true }
            stack.removeLast()
            guard let parent = stack.last else { return node }
            parent.builtChildren.append(node)
        }
        preconditionFailure("A self-contained node frame must produce its root")
    }

    private func finishSelfContainedNode(path: String, baseURL: URL, meshAsset: MeshAsset?,
                                         childNodes: [SceneNodeAsset], issues: inout [SceneAssetIssue]) throws -> SceneNodeAsset {
        let materialAsset = try meshAsset == nil ? nil : material?.makeInlineMaterial(
            baseURL: baseURL,
            path: "\(path).material",
            ownerName: name,
            issues: &issues
        )

        return try SceneNodeAsset(
            name: name ?? defaultName,
            isVisible: visible ?? true,
            isSelectable: selectable ?? true,
            position: position?.makeVector(path: "\(path).position") ?? .zero,
            rotation: rotation?.makeVector(path: "\(path).rotation") ?? .zero,
            scale: scale?.makeVector(path: "\(path).scale") ?? Vector3(1, 1, 1),
            mesh: meshAsset,
            material: materialAsset,
            materialAssetReference: meshAsset == nil ? nil : material?.asset,
            recipeAssetReference: recipe?.asset,
            recipeParameterOverrides: recipe?.parameters ?? [:],
            recipeSeed: recipe?.seed ?? 0,
            camera: camera?.makeCamera(path: "\(path).camera"),
            light: light?.makeLight(path: "\(path).light", name: name),
            particles: particles,
            lightAnimation: lightAnimation,
            components: components,
            children: childNodes,
            proceduralSource: meshAsset == nil ? nil : proceduralSource?.source,
            repeatSource: repeatSource?.raw,
            choiceSource: choice?.raw,
            scatterSource: scatter?.raw
        )
    }

    private func makeSelfContainedOptionalMeshAsset(
        path: String,
        proceduralCache: inout [ProceduralMeshSource: MeshAsset],
        issues: inout [SceneAssetIssue]
    ) throws -> MeshAsset? {
        guard primitive == nil || procedural == nil else {
            throw AtomicSceneAssetLoaderError.invalidMeshSource(path: path, name: name)
        }

        switch (mesh, proceduralSource) {
        case (.some(let mesh), .none):
            issues.append(SceneAssetIssue(
                kind: .missingMeshFile,
                path: "\(path).mesh",
                ownerName: name,
                referencedPath: mesh,
                underlyingErrorDescription: "External mesh references require AssetRegistry-backed loading"
            ))
            return nil
        case (.none, .some(let procedural)):
            let source = procedural.source
            if let cached = proceduralCache[source] {
                return cached
            }
            do {
                let meshAsset = try makeBuiltInSelfContainedMeshAsset(from: source)
                proceduralCache[source] = meshAsset
                return meshAsset
            } catch ProceduralMeshGeneratorError.unsupportedType(let type) {
                throw AtomicSceneAssetLoaderError.unsupportedProceduralType(
                    path: "\(path).\(procedural.field).type",
                    type: type,
                    name: name
                )
            }
        case (.some, .some):
            throw AtomicSceneAssetLoaderError.invalidMeshSource(path: path, name: name)
        case (.none, .none):
            return nil
        }
    }
}

private struct SceneNodeCameraFile: Decodable, Sendable {
    var fov: Float?
    var fovAxis: String?
    var near: Float?
    var far: Float?
    var aperture: Float?
    var focusDistance: Float?
    var active: Bool?

    func makeCamera(path: String) throws -> SceneNodeCameraAsset {
        try SceneNodeCameraAsset(
            fov: fov ?? 65,
            fovAxis: makeCameraFieldOfViewAxis(fovAxis, path: "\(path).fovAxis"),
            near: near ?? 0.1,
            far: far ?? 1000,
            aperture: aperture ?? CameraComponent.defaultAperture,
            focusDistance: focusDistance ?? CameraComponent.defaultFocusDistance,
            isActive: active ?? false
        )
    }
}

private struct SceneNodeLightFile: Decodable, Sendable {
    var type: String?
    var color: Vector3Value?
    var intensity: Float?
    var intensityUnit: String?
    var intensityMultiplier: Float?
    var range: Float?
    var luxAtDistance: Float?
    var sourceRadius: Float?
    var castsShadows: Bool?
    /// Spot cone half-angles in degrees (ignored by other light types).
    var innerConeAngle: Float?
    var outerConeAngle: Float?
    /// Area rect extent in meters (only meaningful for `"area"`; optional v1 additions).
    var areaWidth: Float?
    var areaHeight: Float?
    var isTwoSided: Bool?
    var volumetricMultiplier: Float?
    /// Optional additions. Absent decodes to the defaults these archives already behaved as
    /// (`"smooth"` / `"shadowMap"` / `0`), so archives written before the fields existed are unchanged.
    var distanceFalloff: String?
    var shadowTechnique: String?
    var angularRadius: Float?

    func makeLight(path: String, name: String?) throws -> SceneNodeLightAsset {
        try SceneNodeLightAsset(
            type: makeLightType(type, path: "\(path).type", name: name),
            color: color?.makeVector(path: "\(path).color") ?? Vector3(1, 1, 1),
            intensity: intensity ?? 1,
            intensityUnit: try makeLightIntensityUnit(intensityUnit, path: "\(path).intensityUnit", name: name),
            intensityMultiplier: max(0, intensityMultiplier ?? 1),
            range: range ?? 10,
            luxAtDistance: sanitizedLuxAtDistance(luxAtDistance),
            sourceRadius: max(0, sourceRadius ?? LightComponent.defaultSourceRadius),
            castsShadows: castsShadows ?? false,
            innerConeAngle: makeConeRadians(innerConeAngle, fallback: LightComponent.defaultInnerConeAngle),
            outerConeAngle: makeConeRadians(outerConeAngle, fallback: LightComponent.defaultOuterConeAngle),
            areaWidth: max(0, areaWidth ?? LightComponent.defaultAreaExtent),
            areaHeight: max(0, areaHeight ?? LightComponent.defaultAreaExtent),
            isTwoSided: isTwoSided ?? false,
            volumetricMultiplier: max(0, volumetricMultiplier ?? 1),
            distanceFalloff: try makeLightDistanceFalloff(
                distanceFalloff, path: "\(path).distanceFalloff", name: name),
            shadowTechnique: try makeLightShadowTechnique(
                shadowTechnique, path: "\(path).shadowTechnique", name: name),
            angularRadius: max(0, angularRadius ?? 0)
        )
    }
}

/// Decodes the optional per-light falloff curve. Absent → `.smooth`, the behavior every archive
/// written before this field had. An unrecognized spelling is an error rather than a silent default:
/// a scene that asks for a curve the engine does not know must not quietly render as a different one.
private func makeLightDistanceFalloff(
    _ value: String?, path: String, name: String?
) throws -> LightDistanceFalloff {
    guard let value else { return .smooth }
    let normalized = value.trimmingCharacters(in: .whitespacesAndNewlines)
    guard let falloff = LightDistanceFalloff(sceneName: normalized) else {
        throw AtomicSceneAssetLoaderError.unsupportedLightDistanceFalloff(
            path: path, falloff: value, name: name)
    }
    return falloff
}

/// Decodes the optional per-light shadow technique. Absent → `.shadowMap`.
/// Absent = `.vertical`, the only axis scenes written before `fovAxis` existed could mean.
private func makeCameraFieldOfViewAxis(_ value: String?, path: String) throws -> CameraFieldOfViewAxis {
    guard let value else { return .vertical }
    let normalized = value.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
    guard let axis = CameraFieldOfViewAxis(rawValue: normalized) else {
        throw AtomicSceneAssetLoaderError.unsupportedCameraFieldOfViewAxis(path: path, axis: value)
    }
    return axis
}

private func makeLightShadowTechnique(
    _ value: String?, path: String, name: String?
) throws -> LightShadowTechnique {
    // Absent = the scene-wide technique. Archives written before the scene-wide field existed omit
    // the key for every shadow-map light; they inherit the scene-wide default, which is shadow
    // maps, so they render exactly as before — and a later scene-wide switch to ray tracing reaches
    // them, which a pinned `.shadowMap` would have prevented.
    guard let value else { return .inherit }
    let normalized = value.trimmingCharacters(in: .whitespacesAndNewlines)
    guard let technique = LightShadowTechnique(sceneName: normalized) else {
        throw AtomicSceneAssetLoaderError.unsupportedLightShadowTechnique(
            path: path, technique: value, name: name)
    }
    return technique
}

private func makeLightIntensityUnit(_ unit: String?, path: String, name: String?) throws -> LightIntensityUnit {
    guard let unit else { return .legacy }
    let normalized = unit.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
    if let value = LightIntensityUnit(rawValue: normalized) {
        return value
    }
    switch normalized {
    case "lumens": return .lumen
    case "candelas": return .candela
    case "nit", "cd/m2", "cd/m^2": return .nits
    case "ev", "ev100": return .ev100
    default:
        throw AtomicSceneAssetLoaderError.unsupportedLightIntensityUnit(path: path, unit: unit, name: name)
    }
}

private func sanitizedLuxAtDistance(_ value: Float?) -> Float {
    guard let value, value > 0 else { return LightComponent.defaultLuxAtDistance }
    return value
}

private func makeLightType(_ type: String?, path: String, name: String?) throws -> LightType {
    switch type ?? "point" {
    case "ambient":
        return .ambient
    case "directional":
        return .directional
    case "point":
        return .point
    case "spot":
        return .spot
    case "area":
        return .area
    case let value:
        throw AtomicSceneAssetLoaderError.unsupportedLightType(path: path, type: value, name: name)
    }
}

private struct SceneMaterialFile: Decodable, Sendable {
    var asset: String?
    var type: String?
    var color: Vector3Value?
    var colorEncoding: String?
    var isEmissive: Bool?
    var lightingEnabled: Bool?
    var usesVertexColor: Bool?
    var specularStrength: Float?
    var emissionColor: Vector3Value?
    var emissionStrength: Float?
    var clearcoat: Float?
    var clearcoatRoughness: Float?
    var sheen: Float?
    var sheenTint: Vector3Value?
    var sheenRoughness: Float?
    var anisotropy: Float?
    var anisotropyRotation: Float?
    var transmission: Float?
    var ior: Float?
    var thickness: Float?
    var attenuationColor: Vector3Value?
    var attenuationDistance: Float?
    var subsurface: Float?
    var subsurfaceColor: Vector3Value?
    var subsurfaceRadius: Float?
    var opacityThreshold: Float?
    var blendMode: String?
    var shininess: Float?
    var roughness: Float?
    var metallic: Float?
    var cullMode: String?
    var diffuseTexture: String?
    var specularTexture: String?
    var normalTexture: String?
    var roughnessTexture: String?
    var metallicTexture: String?
    var ambientOcclusionTexture: String?
    var occlusionRoughnessMetallicTexture: String?
    var emissionTexture: String?
    var lightmapTexture: String?
    var displacementTexture: String?
    var opacityTexture: String?
    var subsurfaceTexture: String?
    var ormTexture: String?
    var uvTransform: SceneUVTransformFile?
    var textureFactors: SceneMaterialTextureFactorsFile?

    @MainActor
    func makeMaterial(
        baseURL: URL,
        context: AssetLoadingContext,
        path: String,
        ownerName: String?,
        issues: SceneAssetIssueCollector
    ) async throws -> MaterialAsset {
        if let asset {
            do {
                let materialURL = try SceneAssetReferenceContainment.resolveURL(
                    reference: asset,
                    baseURL: baseURL,
                    path: "\(path).asset"
                )
                let loaded = try await context.registry.load(
                    AssetLoadRequest(url: materialURL, requestedKind: .material),
                    context: context
                )

                guard case .material(let materialAsset) = loaded else {
                    throw AtomicSceneAssetLoaderError.loadedUnexpectedAssetKind(path: "\(path).asset", url: materialURL)
                }

                return materialAsset
            } catch is CancellationError {
                throw CancellationError()
            } catch {
                // An unresolvable material reference must not fail the whole scene:
                // degrade to a recognizable fallback material and report the issue.
                issues.record(SceneAssetIssue(
                    kind: .missingMaterialAsset,
                    path: "\(path).asset",
                    ownerName: ownerName,
                    referencedPath: asset,
                    underlyingErrorDescription: String(describing: error)
                ))
                // Magenta is the conventional "missing material" indicator.
                return .basic(BasicMaterialDescriptor(
                    color: Vector3(1, 0, 1),
                    colorEncoding: .linear,
                    roughness: 0.9
                ))
            }
        }

        return try makeInlineMaterial(
            baseURL: baseURL,
            path: path,
            ownerName: ownerName
        )
    }

    func makeInlineMaterial(
        baseURL: URL,
        path: String,
        ownerName: String?,
        issues: inout [SceneAssetIssue]
    ) throws -> MaterialAsset {
        if let asset {
            issues.append(SceneAssetIssue(
                kind: .missingMaterialAsset,
                path: "\(path).asset",
                ownerName: ownerName,
                referencedPath: asset,
                underlyingErrorDescription: "External material references require AssetRegistry-backed loading"
            ))
            return .basic(BasicMaterialDescriptor(
                color: Vector3(1, 0, 1),
                colorEncoding: .linear,
                roughness: 0.9
            ))
        }

        return try makeInlineMaterial(
            baseURL: baseURL,
            path: path,
            ownerName: ownerName
        )
    }

    private func makeInlineMaterial(
        baseURL: URL,
        path: String,
        ownerName: String?
    ) throws -> MaterialAsset {
        let materialCullMode = try makeCullMode(path: "\(path).cullMode", ownerName: ownerName)
        let materialBlendMode = try makeBlendMode(path: "\(path).blendMode", ownerName: ownerName)

        switch type ?? "basic" {
        case "basic":
            var basic = try BasicMaterialDescriptor(
                    color: color?.makeVector(path: "\(path).color") ?? Vector3(1, 1, 1),
                    colorEncoding: makeColorEncoding(path: "\(path).colorEncoding"),
                    isEmissive: isEmissive ?? false,
                    lightingEnabled: lightingEnabled ?? true,
                    usesVertexColor: usesVertexColor ?? false,
                    specularStrength: specularStrength ?? 0.5,
                    shininess: shininess ?? 32,
                    roughness: roughness,
                    metallic: metallic ?? 0,
                    emissionColor: try emissionColor?.makeVector(path: "\(path).emissionColor") ?? Vector3(0, 0, 0),
                    emissionStrength: emissionStrength ?? 0,
                    clearcoat: clearcoat ?? 0,
                    clearcoatRoughness: clearcoatRoughness ?? 0.1,
                    sheen: sheen ?? 0,
                    sheenTint: try sheenTint?.makeVector(path: "\(path).sheenTint") ?? Vector3(1, 1, 1),
                    sheenRoughness: sheenRoughness ?? 0.5,
                    anisotropy: anisotropy ?? 0,
                    anisotropyRotation: anisotropyRotation ?? 0,
                    transmission: transmission ?? 0,
                    ior: ior ?? 1.5,
                    thickness: thickness ?? 0,
                    attenuationColor: try attenuationColor?.makeVector(path: "\(path).attenuationColor") ?? Vector3(1, 1, 1),
                    attenuationDistance: attenuationDistance ?? .infinity,
                    subsurface: subsurface ?? 0,
                    subsurfaceColor: try subsurfaceColor?.makeVector(path: "\(path).subsurfaceColor"),
                    subsurfaceRadius: subsurfaceRadius ?? 0,
                    opacityThreshold: opacityThreshold ?? 0,
                    cullMode: materialCullMode
                )
            basic.blendMode = materialBlendMode
            return .basic(basic)
        case "textured":
            var textured = try TextureMaterialDescriptor(
                    color: color?.makeVector(path: "\(path).color") ?? Vector3(1, 1, 1),
                    colorEncoding: makeColorEncoding(path: "\(path).colorEncoding"),
                    diffuseTexture: try makeTextureReference(diffuseTexture, baseURL: baseURL, colorEncoding: .sRGB),
                    specularTexture: try makeTextureReference(specularTexture, baseURL: baseURL, colorEncoding: .linear),
                    normalTexture: try makeTextureReference(normalTexture, baseURL: baseURL, colorEncoding: .linear),
                    roughnessTexture: try makeTextureReference(roughnessTexture, baseURL: baseURL, colorEncoding: .linear),
                    metallicTexture: try makeTextureReference(metallicTexture, baseURL: baseURL, colorEncoding: .linear),
                    ambientOcclusionTexture: try makeTextureReference(ambientOcclusionTexture, baseURL: baseURL, colorEncoding: .linear),
                    occlusionRoughnessMetallicTexture: try makeTextureReference(
                        occlusionRoughnessMetallicTexture ?? ormTexture,
                        baseURL: baseURL,
                        colorEncoding: .linear
                    ),
                    emissionTexture: try makeTextureReference(emissionTexture, baseURL: baseURL, colorEncoding: .linear),
                    lightmapTexture: try makeTextureReference(lightmapTexture, baseURL: baseURL, colorEncoding: .linear),
                    displacementTexture: try makeTextureReference(displacementTexture, baseURL: baseURL, colorEncoding: .linear),
                    opacityTexture: try makeTextureReference(opacityTexture, baseURL: baseURL, colorEncoding: .linear),
                    subsurfaceTexture: try makeTextureReference(subsurfaceTexture, baseURL: baseURL, colorEncoding: .linear),
                    uvTransform: try uvTransform?.makeUVTransform(path: "\(path).uvTransform") ?? MaterialUVTransform(),
                    textureFactors: textureFactors?.makeTextureFactors() ?? MaterialTextureFactors(),
                    lightingEnabled: lightingEnabled ?? true,
                    usesVertexColor: usesVertexColor ?? false,
                    specularStrength: specularStrength ?? 0.5,
                    shininess: shininess ?? 32,
                    roughness: roughness,
                    metallic: metallic ?? 0,
                    emissionColor: try emissionColor?.makeVector(path: "\(path).emissionColor") ?? Vector3(0, 0, 0),
                    emissionStrength: emissionStrength ?? 0,
                    clearcoat: clearcoat ?? 0,
                    clearcoatRoughness: clearcoatRoughness ?? 0.1,
                    sheen: sheen ?? 0,
                    sheenTint: try sheenTint?.makeVector(path: "\(path).sheenTint") ?? Vector3(1, 1, 1),
                    sheenRoughness: sheenRoughness ?? 0.5,
                    anisotropy: anisotropy ?? 0,
                    anisotropyRotation: anisotropyRotation ?? 0,
                    transmission: transmission ?? 0,
                    ior: ior ?? 1.5,
                    thickness: thickness ?? 0,
                    attenuationColor: try attenuationColor?.makeVector(path: "\(path).attenuationColor") ?? Vector3(1, 1, 1),
                    attenuationDistance: attenuationDistance ?? .infinity,
                    subsurface: subsurface ?? 0,
                    subsurfaceColor: try subsurfaceColor?.makeVector(path: "\(path).subsurfaceColor"),
                    subsurfaceRadius: subsurfaceRadius ?? 0,
                    opacityThreshold: opacityThreshold ?? 0,
                    cullMode: materialCullMode
                )
            textured.blendMode = materialBlendMode
            return .textured(textured)
        case let value:
            throw AtomicSceneAssetLoaderError.unsupportedMaterialType(
                path: "\(path).type",
                type: value,
                name: ownerName
            )
        }
    }

    private func makeBlendMode(path: String, ownerName: String?) throws -> SurfaceBlendMode {
        guard let blendMode else { return .opaque }
        guard let mode = SurfaceBlendMode(rawValue: blendMode) else {
            throw AtomicSceneAssetLoaderError.unsupportedMaterialBlendMode(path: path, mode: blendMode, name: ownerName)
        }
        return mode
    }

    private func makeCullMode(path: String, ownerName: String?) throws -> MaterialCullMode {
        guard let cullMode else { return .back }
        guard let mode = MaterialCullMode(rawValue: cullMode) else {
            throw AtomicSceneAssetLoaderError.unsupportedMaterialCullMode(
                path: path,
                mode: cullMode,
                name: ownerName
            )
        }
        return mode
    }

    private func makeColorEncoding(path: String) throws -> ColorEncoding {
        switch colorEncoding {
        case nil, "sRGB", "srgb": return .sRGB
        case "linear": return .linear
        case let value?:
            throw AtomicSceneAssetLoaderError.unsupportedColorEncoding(path: path, encoding: value)
        }
    }

    private func makeTextureReference(_ path: String?, baseURL: URL, colorEncoding: ColorEncoding) throws -> TextureReference? {
        guard let path else { return nil }
        return TextureReference(
            url: try SceneAssetReferenceContainment.resolveURL(
                reference: path,
                baseURL: baseURL,
                path: "texture reference"
            ),
            colorEncoding: colorEncoding
        )
    }
}

private func makeBuiltInSelfContainedMeshAsset(from source: ProceduralMeshSource) throws -> MeshAsset {
    let parameters = try source.decodeParameters(as: SelfContainedPrimitiveParameters.self)

    switch source.type {
    case "cube":
        return MeshAsset(mesh: Primitives.cube(size: parameters.size ?? 1))
    case "quad":
        return MeshAsset(mesh: Primitives.quad(size: parameters.size ?? 1))
    default:
        // Parametric parts build identically here and on the registry path — one implementation,
        // called from both.
        guard let mesh = try ProceduralPartLibrary.makeMesh(from: source) else {
            throw ProceduralMeshGeneratorError.unsupportedType(source.type)
        }
        return MeshAsset(mesh: mesh)
    }
}

/// The legacy `cube`/`quad` payload. Every other built-in type reads its payload through its
/// ``ProceduralPartSchema`` instead.
private struct SelfContainedPrimitiveParameters: Decodable, Sendable {
    var size: Float?
}

private struct SceneMaterialTextureFactorsFile: Decodable, Sendable {
    var roughness: Float?
    var metallic: Float?
    var ambientOcclusionStrength: Float?
    var displacementScale: Float?

    func makeTextureFactors() -> MaterialTextureFactors {
        MaterialTextureFactors(
            roughness: roughness ?? 1,
            metallic: metallic ?? 1,
            ambientOcclusionStrength: ambientOcclusionStrength ?? 1,
            displacementScale: displacementScale ?? MaterialTextureFactors().displacementScale
        )
    }
}

private struct SceneUVTransformFile: Decodable, Sendable {
    var offset: Vector2Value?
    var scale: Vector2Value?

    func makeUVTransform(path: String) throws -> MaterialUVTransform {
        try MaterialUVTransform(
            offset: offset?.makeVector(path: "\(path).offset") ?? .zero,
            scale: scale?.makeVector(path: "\(path).scale") ?? Vector2(1, 1)
        )
    }
}

/// One component of a vector in a scene or recipe document: a plain number, or — inside a
/// `.arecipe` — a reference to one of the recipe's parameters.
///
/// Decoding accepts both forms everywhere so there is one node grammar rather than two; a reference
/// simply has nothing to resolve against outside a recipe and falls back to its literal default.
enum RecipeValueComponent: Decodable, Sendable {
    case literal(Float)
    case reference(parameter: String, scale: Float, offset: Float, fallback: Float)

    private enum CodingKeys: String, CodingKey {
        case param, scale, offset, `default`
    }

    init(from decoder: Decoder) throws {
        if let value = try? decoder.singleValueContainer().decode(Float.self) {
            self = .literal(value)
            return
        }
        let container = try decoder.container(keyedBy: CodingKeys.self)
        self = .reference(
            parameter: try container.decode(String.self, forKey: .param),
            scale: try container.decodeIfPresent(Float.self, forKey: .scale) ?? 1,
            offset: try container.decodeIfPresent(Float.self, forKey: .offset) ?? 0,
            fallback: try container.decodeIfPresent(Float.self, forKey: .default) ?? 0
        )
    }

    /// Resolves against `bindings`.
    ///
    /// An unknown parameter yields the reference's own `default` rather than zero — a typo must not
    /// silently collapse geometry to nothing. It is currently not *reported*: resolution runs on the
    /// nonisolated value-first load path too, where the main-actor issue collector cannot be
    /// touched. Surfacing undeclared references belongs with the editor's recipe validation.
    func resolve(bindings: RecipeParameterBindings) -> Float {
        switch self {
        case let .literal(value):
            return value
        case let .reference(parameter, scale, offset, fallback):
            return (bindings.value(for: parameter) ?? fallback) * scale + offset
        }
    }
}

/// Resolved parameter values for one recipe expansion: declared defaults, overridden by whatever the
/// placement supplied. Empty outside a recipe, which is why an ordinary `.ascene` behaves exactly as
/// it did before parameters existed.
struct RecipeParameterBindings {
    static let empty = RecipeParameterBindings(values: [:])

    private let values: [String: Float]

    init(values: [String: Float]) {
        self.values = values
    }

    /// True outside a recipe expansion. Callers skip reference resolution entirely when this holds,
    /// so ordinary scene loading pays nothing for the feature.
    var isEmpty: Bool { values.isEmpty }

    func value(for key: String) -> Float? { values[key] }

    /// These bindings plus `additional`, which wins on a collision.
    ///
    /// How a repeat hands `$index`/`$total`/`$seed` to the subtree it copies: the child resolves them
    /// through the ordinary reference path, so nothing about repetition reaches the value machinery.
    /// A nested repeat therefore shadows the outer one's values for its own subtree, which is the
    /// only sane reading of `$index` inside two runs at once.
    func adding(_ additional: [String: Float]) -> RecipeParameterBindings {
        guard !additional.isEmpty else { return self }
        return RecipeParameterBindings(values: values.merging(additional) { _, new in new })
    }
}

private struct Vector3Value: Decodable, Sendable {
    var components: [RecipeValueComponent]

    init(from decoder: Decoder) throws {
        let container = try decoder.singleValueContainer()
        components = try container.decode([RecipeValueComponent].self)
    }

    func makeVector(
        path: String,
        bindings: RecipeParameterBindings = .empty
    ) throws -> Vector3 {
        guard components.count == 3 else {
            throw AtomicSceneAssetLoaderError.invalidVectorLength(
                path: path,
                expected: 3,
                actual: components.count
            )
        }

        return Vector3(
            components[0].resolve(bindings: bindings),
            components[1].resolve(bindings: bindings),
            components[2].resolve(bindings: bindings)
        )
    }
}

private struct Vector2Value: Decodable, Sendable {
    var values: [Float]

    init(from decoder: Decoder) throws {
        let container = try decoder.singleValueContainer()
        values = try container.decode([Float].self)
    }

    func makeVector(path: String) throws -> Vector2 {
        guard values.count == 2 else {
            throw AtomicSceneAssetLoaderError.invalidVectorLength(
                path: path,
                expected: 2,
                actual: values.count
            )
        }

        return Vector2(values[0], values[1])
    }
}

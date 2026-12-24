// Stable identifiers of the engine's features, reported by the diagnostics tools.

/// Stable identifiers for engine capabilities tracked by the generated feature matrix.
public enum EngineFeatureID: String, CaseIterable, Hashable, Sendable {
    case accelerationStructures = "path_tracing.acceleration_structures"
    case alphaCutout = "materials.alpha_cutout"
    case ambientOcclusion = "environment.ambient_occlusion"
    case analyticLights = "lighting.analytic_lights"
    case atmosphere = "environment.atmosphere"
    case blendModes = "materials.blend_modes"
    case cameraFieldOfViewAxis = "runtime.camera_field_of_view_axis"
    case clipPlanes = "editor.clip_planes"
    case compressedTextures = "materials.compressed_textures"
    case cullingVisibility = "renderer.culling_visibility"
    case debugViews = "editor.debug_views"
    case drawSubmission = "renderer.draw_submission"
    case dynamicLightOverlay = "lighting.dynamic_light_overlay"
    case environmentSurfaceFire = "environment.surface_fire"
    case environmentWind = "environment.wind"
    case environmentWindBodies = "environment.wind_bodies"
    case fog = "environment.fog"
    case frameDiagnostics = "renderer.frame_diagnostics"
    case gizmosOverlays = "editor.gizmos_overlays"
    case imageBasedLighting = "lighting.image_based_lighting"
    case instanceSets = "geometry.instance_sets"
    case lightmaps = "materials.lightmaps"
    case materialSystem = "materials.architecture"
    case meshDeformation = "geometry.mesh_deformation"
    case meshDepthBias = "renderer.mesh_depth_bias"
    case meshPipeline = "geometry.mesh_pipeline"
    case nativeAssetPreparation = "assets.native_preparation"
    case offMainRendering = "renderer.off_main_rendering"
    case orbitCameraKinematics = "editor.orbit_camera_kinematics"
    case particles = "geometry.particles"
    case pathTracerIntegrator = "path_tracing.integrator"
    case pathTracerLightSampling = "path_tracing.light_sampling"
    case pbrMaterials = "materials.pbr_surface"
    case picking = "editor.picking"
    case portalBackdrop = "materials.portal_backdrop"
    case postProcessing = "environment.post_processing"
    case progressiveStills = "path_tracing.progressive_stills"
    case radiusSubsurface = "materials.radius_subsurface"
    case rasterGI = "lighting.raster_gi"
    case rasterInstancing = "geometry.raster_instancing"
    case rasterResolutionScale = "environment.raster_resolution_scale"
    case realtimePathTracing = "path_tracing.realtime_preview"
    case renderGraph = "renderer.render_graph"
    case runtimeHierarchyTiming = "runtime.hierarchy_timing"
    case runtimePositionedSound = "runtime.positioned_sound"
    case sceneCollection = "renderer.scene_collection"
    case scenePersistence = "editor.scene_persistence"
    case screenSpaceGI = "environment.screen_space_gi"
    case screenSpaceReflectionRayTracing = "environment.ssr_ray_tracing"
    case screenSpaceReflectionTemporal = "environment.ssr_temporal"
    case screenSpaceReflections = "environment.screen_space_reflections"
    case selectionOutlines = "editor.selection_outlines"
    case shaderMaterials = "materials.shader_materials"
    case shaderSceneInputs = "materials.shader_scene_inputs"
    case shadowMaps = "lighting.shadows"
    case shadowOnlyMeshes = "renderer.shadow_only_meshes"
    case skyEnvironment = "environment.sky_environment"
    case streamingGeometry = "geometry.streaming_meshes"
    case swiftAssetAuthoring = "assets.swift_authoring"
    case swiftMaterialAuthoring = "materials.swift_authoring"
    case temporalAntiAliasing = "environment.temporal_anti_aliasing"
    case temporalReconstruction = "path_tracing.temporal_reconstruction"
    case textureMaps = "materials.texture_maps"
    case transparency = "materials.transparency"
    case vertexTangents = "geometry.vertex_tangents"
    case viewportDiagnostics = "editor.viewport_diagnostics"
    case viewportInputLifecycle = "editor.viewport_input_lifecycle"
    case volumetrics = "environment.volumetrics"
    case wireframe = "editor.wireframe"
    case worldStreaming = "runtime.world_streaming"
}

public extension EngineFeatureID {
    /// Whether Editor's standard feature sweep must exercise this capability.
    var requiresFeatureSweep: Bool {
        switch self {
        case .ambientOcclusion, .clipPlanes, .debugViews, .fog, .postProcessing, .rasterResolutionScale, .screenSpaceGI, .screenSpaceReflectionRayTracing, .screenSpaceReflectionTemporal, .screenSpaceReflections, .temporalAntiAliasing, .volumetrics, .wireframe:
            true
        default:
            false
        }
    }

    /// Render-settings schema prefixes owned by this feature.
    var settingPrefixes: [String] {
        switch self {
        case .ambientOcclusion:
            ["scene.render.ambientOcclusion"]
        case .fog:
            ["scene.render.fog"]
        case .postProcessing:
            ["scene.render.includesPostProcessing", "scene.render.exposure", "scene.render.toneMappingMode", "scene.render.bloom", "scene.render.colorGrading"]
        case .screenSpaceGI:
            ["scene.render.globalIllumination.screenSpaceGI"]
        case .screenSpaceReflections:
            ["scene.render.screenSpaceReflection"]
        case .shadowMaps:
            ["scene.render.shadow"]
        case .temporalAntiAliasing:
            ["scene.render.antiAliasing"]
        case .volumetrics:
            ["scene.render.volumetric"]
        default:
            []
        }
    }

    /// Full schema-prefix lookup used to detect settings with no feature owner.
    static var settingCoveragePrefixes: [String: EngineFeatureID] {
        [
            "scene.render.ambientOcclusion": .ambientOcclusion,
            "scene.render.antiAliasing": .temporalAntiAliasing,
            "scene.render.bloom": .postProcessing,
            "scene.render.colorGrading": .postProcessing,
            "scene.render.exposure": .postProcessing,
            "scene.render.fog": .fog,
            "scene.render.globalIllumination.screenSpaceGI": .screenSpaceGI,
            "scene.render.includesPostProcessing": .postProcessing,
            "scene.render.screenSpaceReflection": .screenSpaceReflections,
            "scene.render.shadow": .shadowMaps,
            "scene.render.toneMappingMode": .postProcessing,
            "scene.render.volumetric": .volumetrics,
        ]
    }
}

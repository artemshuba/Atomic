// swift-tools-version: 6.4
// The swift-tools-version declares the minimum version of Swift required to build this package.

import PackageDescription

// One package holds the engine and its optional modules, so a build compiles `AtomicBase` and the SDK
// modules once instead of once per nested package. An optional module is a set of products: a host
// that does not name them never compiles them, and `AtomicBase` carries none of their semantics.
//
// `AtomicBase` is an automatic-linkage library: each app links it statically together with the optional
// modules it uses. (It was dynamic while the editor loaded in-process plug-ins against the shared copy;
// that system is gone.)

/// Debug builds of the hot inner loops (skinning, terrain meshing, wind) still optimise, so tests and the
/// editor stay usable in Debug.
let hotLoops: [SwiftSetting] = [.unsafeFlags(["-O"], .when(configuration: .debug))]

/// Settings of the AppKit/SwiftUI-facing optional modules, which run on the main actor.
let mainActorByDefault: [SwiftSetting] = [.defaultIsolation(MainActor.self)]

/// AtomicAssistantCore predates Swift 6 strict concurrency.
let assistantSettings: [SwiftSetting] = [.defaultIsolation(MainActor.self), .swiftLanguageMode(.v5)]

let package = Package(
    name: "Atomic",
    platforms: [
        .macOS(.v27),
        .iOS(.v27),
        // MetalFX came to tvOS in 27.2.
        .tvOS("27.2")
    ],
    products: [
        .library(name: "AtomicAssets", targets: ["AtomicAssets"]),
        .library(name: "AtomicAssetPreviews", targets: ["AtomicAssetPreviews"]),
        .executable(name: "atomic-render-lab", targets: ["AtomicRenderLab"]),
        .library(name: "AtomicBase", targets: ["AtomicBase"]),
        // Headless project/scene validator for hosts and scripts: loads an .atomicproject or
        // .ascene exactly like the engine does and reports issues, stats, and misconfiguration
        // warnings (machine-readable with --json). See Tools/AtomicValidate.
        .executable(
            name: "atomic-validate",
            targets: ["AtomicValidate"]
        ),
        // Umbrella read-only diagnostics CLI. `atomic inspect-world <scene>` emits a versioned
        // atomic.world-inspection@1 JSON snapshot (authoring hierarchy or render-world frame) for
        // hosts, CI, and scripts. See Tools/AtomicCLI.
        .executable(
            name: "atomic",
            targets: ["AtomicCLI"]
        ),
        .executable(
            name: "atomic-workload",
            targets: ["AtomicWorkload"]
        ),

        // Optional modules (Modules/<Module>). Each product is opt-in for hosts.

        // AtomicGraph: the node-graph core, its SwiftUI canvas, the material graph and the Swift
        // material authoring SDK. Foundation/SwiftUI only, no AtomicBase.
        .library(name: "GraphCore", targets: ["GraphCore"]),
        .library(name: "GraphCanvasUI", targets: ["GraphCanvasUI"]),
        .library(name: "MaterialGraphDomain", targets: ["MaterialGraphDomain"]),
        .library(name: "MaterialAuthoring", targets: ["MaterialAuthoring"]),
        // AtomicAssetLibrary: compiles material graphs and code materials for the renderer, bakes
        // `.amaterial` fallbacks, generates procedural furniture and ships the standard libraries.
        .library(name: "AtomicAssetLibrary", targets: ["AtomicAssetLibrary"]),
        // AtomicRoom: the floor-plan domain, its scene builder and its canvas.
        .library(name: "AtomicPlanDomain", targets: ["AtomicPlanDomain"]),
        .library(name: "AtomicPlanScene", targets: ["AtomicPlanScene"]),
        .library(name: "AtomicPlanCanvas", targets: ["AtomicPlanCanvas"]),
        // AtomicAssistant: the editor assistant's model-independent core.
        .library(name: "AtomicAssistantCore", targets: ["AtomicAssistantCore"]),
        // AtomicGravity: rigid-body physics, destruction, cloth and the collision core.
        .library(name: "AtomicGravity", targets: ["AtomicGravity"]),
        .library(name: "AtomicDestruction", targets: ["AtomicDestruction"]),
        .library(name: "AtomicCloth", targets: ["AtomicCloth"]),
        .library(name: "AtomicCollision", targets: ["AtomicCollision"]),
        // AtomicFPS: first-person character control over AtomicGravity.
        .library(name: "AtomicFPS", targets: ["AtomicFPS"]),
        // AtomicAnimation: skeletal animation and skinning; the core has no AtomicBase.
        .library(name: "AtomicAnimationCore", targets: ["AtomicAnimationCore"]),
        .library(name: "AtomicAnimation", targets: ["AtomicAnimation"]),
        // Horizontal wind samples and spreading surface fire.
        .library(name: "AtomicEnvironment", targets: ["AtomicEnvironment"]),
        // AtomicSound: positioned sound through Apple's PHASE.
        .library(name: "AtomicSound", targets: ["AtomicSound"]),
        // AtomicTerrain: heightfield terrain; the core has no AtomicBase.
        .library(name: "AtomicTerrainCore", targets: ["AtomicTerrainCore"]),
        .library(name: "AtomicTerrain", targets: ["AtomicTerrain"])
    ],
    targets: [
        .target(name: "AtomicAssets", path: "Modules/AtomicAssets/Sources/AtomicAssets"),
        .target(name: "AtomicAssetPreviews", dependencies: ["AtomicAssets", "AtomicBase"], path: "Modules/AtomicAssetPreviews/Sources"),
        .testTarget(name: "AtomicAssetPreviewsTests", dependencies: ["AtomicAssetPreviews"], path: "Modules/AtomicAssetPreviews/Tests"),
        .testTarget(name: "AtomicAssetsTests", dependencies: ["AtomicAssets"], path: "Modules/AtomicAssets/Tests/AtomicAssetsTests"),
        .executableTarget(name: "AtomicRenderLab", dependencies: ["AtomicBase"], path: "Tools/AtomicRenderLab"),
        .target(
            name: "AtomicBase",
            path: "Modules/AtomicBase/Sources",
            resources: [
                .process("Metal/Shaders.metal"),
                .process("Metal/Environment.metal"),
                .process("Metal/EditorOverlays.metal"),
                .process("Metal/Sky.metal"),
                .process("Metal/Shadows.metal"),
                .process("Metal/PathTracerDepth.metal"),
                .process("Metal/PathTracerDenoise.metal"),
                .process("Metal/PathTracerKernels.metal"),
                .process("Metal/PostProcess.metal"),
                // Public shader-material headers, bundled so hosts compiling a
                // fragment from a source string (makeLibrary(source:)) can
                // inline them at runtime (ShaderMaterialSourceSupport).
                .copy("Metal/AtomicLightingABI.h"),
                .copy("Metal/AtomicShaderMaterial.h"),
                .copy("Metal/AtomicSurfaceShader.h"),
                .copy("Metal/AtomicPanelSurface.h"),
                .copy("Metal/AtomicForwardShading.h"),
                .copy("Metal/AtomicAerialPerspective.h"),
                .copy("Metal/AtomicSurfaceShadowRegions.h"),
                // Baked Heitz LTC (Linearly Transformed Cosines) fit tables for
                // analytic area lights. 64x64 RGBA float32 each: the Minv
                // inverse-transform matrix table and the magnitude/Fresnel table.
                // Committed binary assets (offline BRDF fit; see LTCLightTables).
                .copy("Metal/Resources/ltc_matrix.f32"),
                .copy("Metal/Resources/ltc_magnitude.f32")
            ]
        ),
        .executableTarget(
            name: "AtomicValidate",
            dependencies: ["AtomicBase"],
            path: "Tools/AtomicValidate"
        ),
        .executableTarget(
            name: "AtomicCLI",
            dependencies: ["AtomicBase"],
            path: "Tools/AtomicCLI"
        ),
        // World-streaming referee fixture (grid, camera path, naive driver, overlay), shared by the
        // package tests and the workload tool. Not a product: hosts never link it.
        .target(
            name: "AtomicStreamGrid",
            dependencies: ["AtomicBase"],
            path: "Tools/AtomicStreamGrid"
        ),
        .executableTarget(
            name: "AtomicWorkload",
            dependencies: ["AtomicBase", "AtomicStreamGrid"],
            path: "Tools/AtomicWorkload"
        ),
        .testTarget(
            name: "AtomicWorkloadTests",
            dependencies: ["AtomicWorkload"],
            path: "Tools/AtomicWorkloadTests"
        ),
        .testTarget(
            name: "AtomicBaseTests",
            dependencies: ["AtomicBase", "AtomicAssets", "AtomicStreamGrid"],
            path: "Modules/AtomicBase/Tests/AtomicBaseTests",
            resources: [
                .process("Resources")
            ]
        ),

        // MARK: AtomicEnvironment

        .target(name: "AtomicEnvironment", path: "Modules/AtomicEnvironment/Sources", swiftSettings: hotLoops),
        .testTarget(name: "AtomicEnvironmentTests", dependencies: ["AtomicEnvironment"],
                    path: "Modules/AtomicEnvironment/Tests"),

        // MARK: AtomicGraph

        .target(name: "GraphCore", path: "Modules/AtomicGraph/Sources/GraphCore"),
        .target(
            name: "GraphCanvasUI",
            dependencies: ["GraphCore"],
            path: "Modules/AtomicGraph/Sources/GraphCanvasUI"
        ),
        .target(
            name: "MaterialGraphDomain",
            dependencies: ["GraphCore"],
            path: "Modules/AtomicGraph/Sources/MaterialGraphDomain"
        ),
        .target(
            name: "MaterialAuthoring",
            dependencies: ["GraphCore", "MaterialGraphDomain"],
            path: "Modules/AtomicGraph/Sources/MaterialAuthoring"
        ),
        .testTarget(
            name: "GraphCoreTests",
            dependencies: ["GraphCore"],
            path: "Modules/AtomicGraph/Tests/GraphCoreTests"
        ),
        .testTarget(
            name: "GraphCanvasUITests",
            dependencies: ["GraphCanvasUI"],
            path: "Modules/AtomicGraph/Tests/GraphCanvasUITests"
        ),
        .testTarget(
            name: "MaterialGraphDomainTests",
            dependencies: ["MaterialGraphDomain"],
            path: "Modules/AtomicGraph/Tests/MaterialGraphDomainTests"
        ),
        .testTarget(
            name: "MaterialAuthoringTests",
            dependencies: ["MaterialAuthoring"],
            path: "Modules/AtomicGraph/Tests/MaterialAuthoringTests"
        ),

        // MARK: AtomicAssetLibrary

        .target(
            name: "AtomicAssetLibrary",
            dependencies: ["AtomicBase", "MaterialAuthoring", "MaterialGraphDomain", "GraphCore"],
            path: "Modules/AtomicAssetLibrary/Sources",
            resources: [
                .copy("Resources/StandardMaterials.amateriallibrary"),
                .copy("Resources/StandardAssets.aassetlibrary")
            ]
        ),
        // The starter materials Composer copies into a new Swift material package
        // (Examples/SwiftMaterials), compiled here so their visual regressions stay covered. Test-only:
        // not a product.
        .target(
            name: "SwiftMaterialExamples",
            dependencies: ["MaterialAuthoring"],
            path: "Examples/SwiftMaterials/Sources/SwiftMaterialExamples"
        ),
        .testTarget(
            name: "AtomicAssetLibraryTests",
            dependencies: ["AtomicAssetLibrary", "SwiftMaterialExamples"],
            path: "Modules/AtomicAssetLibrary/Tests"
        ),

        // MARK: AtomicRoom

        .target(name: "AtomicPlanDomain", path: "Modules/AtomicRoom/Sources/AtomicPlanDomain"),
        .target(
            name: "AtomicPlanScene",
            dependencies: ["AtomicPlanDomain", "AtomicBase"],
            path: "Modules/AtomicRoom/Sources/AtomicPlanScene",
            swiftSettings: mainActorByDefault
        ),
        .target(
            name: "AtomicPlanCanvas",
            dependencies: ["AtomicPlanDomain"],
            path: "Modules/AtomicRoom/Sources/AtomicPlanCanvas",
            swiftSettings: mainActorByDefault
        ),
        .target(
            name: "AtomicPlanTestSupport",
            dependencies: ["AtomicPlanDomain"],
            path: "Modules/AtomicRoom/Tests/AtomicPlanTestSupport"
        ),
        .testTarget(
            name: "AtomicPlanDomainTests",
            dependencies: ["AtomicPlanDomain", "AtomicPlanTestSupport"],
            path: "Modules/AtomicRoom/Tests/AtomicPlanDomainTests",
            exclude: ["Fixtures"]
        ),
        .testTarget(
            name: "AtomicPlanSceneTests",
            dependencies: ["AtomicPlanScene", "AtomicPlanTestSupport", "AtomicBase"],
            path: "Modules/AtomicRoom/Tests/AtomicPlanSceneTests",
            exclude: ["Fixtures"]
        ),
        .testTarget(
            name: "AtomicPlanCanvasTests",
            dependencies: ["AtomicPlanCanvas", "AtomicPlanDomain"],
            path: "Modules/AtomicRoom/Tests/AtomicPlanCanvasTests"
        ),

        // MARK: AtomicAssistant

        .target(
            name: "AtomicAssistantCore",
            path: "Modules/AtomicAssistant/Sources/AtomicAssistantCore",
            swiftSettings: assistantSettings
        ),
        .testTarget(
            name: "AtomicAssistantCoreTests",
            dependencies: ["AtomicAssistantCore"],
            path: "Modules/AtomicAssistant/Tests/AtomicAssistantCoreTests",
            swiftSettings: assistantSettings
        ),

        // MARK: AtomicGravity

        .target(
            name: "AtomicCollision",
            dependencies: ["AtomicBase"],
            path: "Modules/AtomicGravity/Sources/AtomicCollision"
        ),
        .target(
            name: "AtomicGravity",
            dependencies: ["AtomicBase", "AtomicCollision"],
            path: "Modules/AtomicGravity/Sources/AtomicGravity"
        ),
        .target(
            name: "AtomicDestruction",
            dependencies: ["AtomicBase", "AtomicGravity"],
            path: "Modules/AtomicGravity/Sources/AtomicDestruction"
        ),
        .target(
            name: "AtomicCloth",
            dependencies: ["AtomicBase"],
            path: "Modules/AtomicGravity/Sources/AtomicCloth"
        ),
        .testTarget(
            name: "AtomicCollisionTests",
            dependencies: ["AtomicCollision"],
            path: "Modules/AtomicGravity/Tests/AtomicCollisionTests"
        ),
        .testTarget(
            name: "AtomicGravityTests",
            dependencies: ["AtomicGravity"],
            path: "Modules/AtomicGravity/Tests/AtomicGravityTests"
        ),
        .testTarget(
            name: "AtomicDestructionTests",
            dependencies: ["AtomicDestruction"],
            path: "Modules/AtomicGravity/Tests/AtomicDestructionTests"
        ),
        .testTarget(
            name: "AtomicClothTests",
            dependencies: ["AtomicCloth"],
            path: "Modules/AtomicGravity/Tests/AtomicClothTests"
        ),

        // MARK: AtomicFPS

        .target(
            name: "AtomicFPS",
            dependencies: ["AtomicBase", "AtomicGravity"],
            path: "Modules/AtomicFPS/Sources/AtomicFPS"
        ),
        .testTarget(
            name: "AtomicFPSTests",
            dependencies: ["AtomicFPS", "AtomicBase", "AtomicGravity"],
            path: "Modules/AtomicFPS/Tests/AtomicFPSTests"
        ),

        // MARK: AtomicAnimation

        .target(
            name: "AtomicAnimationCore",
            path: "Modules/AtomicAnimation/Sources/AtomicAnimationCore",
            swiftSettings: hotLoops
        ),
        .target(
            name: "AtomicAnimation",
            dependencies: ["AtomicAnimationCore", "AtomicBase"],
            path: "Modules/AtomicAnimation/Sources/AtomicAnimation",
            swiftSettings: hotLoops
        ),
        .testTarget(
            name: "AtomicAnimationCoreTests",
            dependencies: ["AtomicAnimationCore"],
            path: "Modules/AtomicAnimation/Tests/AtomicAnimationCoreTests"
        ),
        .testTarget(
            name: "AtomicAnimationTests",
            dependencies: ["AtomicAnimation", "AtomicAnimationCore", "AtomicBase"],
            path: "Modules/AtomicAnimation/Tests/AtomicAnimationTests"
        ),

        // MARK: AtomicSound

        .target(name: "AtomicSound", dependencies: ["AtomicBase"], path: "Modules/AtomicSound/Sources"),
        .testTarget(
            name: "AtomicSoundTests",
            dependencies: ["AtomicSound", "AtomicBase"],
            path: "Modules/AtomicSound/Tests"
        ),

        // MARK: AtomicTerrain

        .target(
            name: "AtomicTerrainCore",
            path: "Modules/AtomicTerrain/Sources/AtomicTerrainCore",
            swiftSettings: hotLoops
        ),
        .target(
            name: "AtomicTerrain",
            dependencies: ["AtomicTerrainCore", "AtomicBase"],
            path: "Modules/AtomicTerrain/Sources/AtomicTerrain",
            swiftSettings: hotLoops
        ),
        .testTarget(
            name: "AtomicTerrainCoreTests",
            dependencies: ["AtomicTerrainCore"],
            path: "Modules/AtomicTerrain/Tests/AtomicTerrainCoreTests"
        ),
        .testTarget(
            name: "AtomicTerrainTests",
            dependencies: ["AtomicTerrain", "AtomicTerrainCore", "AtomicBase"],
            path: "Modules/AtomicTerrain/Tests/AtomicTerrainTests"
        )
    ]
)

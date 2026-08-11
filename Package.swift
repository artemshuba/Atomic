// swift-tools-version: 6.4
// The swift-tools-version declares the minimum version of Swift required to build this package.

import PackageDescription

let package = Package(
    name: "Atomic",
    platforms: [
        .macOS(.v26)
    ],
    products: [
        .library(
            name: "AtomicBase",
            type: .dynamic,
            targets: ["AtomicBase"]
        ),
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
        // AtomicRoom — the shared plan-authoring core: author a metric 2D floor plan, get 3D rooms.
        // It lives in Modules/AtomicRoom and used to be its own SwiftPM package. It is declared here
        // instead because SwiftPM cannot resolve a package nested inside a repository: a remote
        // dependency must point at a repository root, and a package consumed remotely may not carry
        // local path dependencies ("required using a revision-based requirement and it depends on
        // local package"). Folding it in is what lets hosts depend on this repository by URL and pin
        // a commit. The directory layout is unchanged.
        .library(
            name: "AtomicPlanDomain",
            type: .dynamic,
            targets: ["AtomicPlanDomain"]
        ),
        .library(
            name: "AtomicPlanScene",
            type: .dynamic,
            targets: ["AtomicPlanScene"]
        ),
        .library(
            name: "AtomicPlanCanvas",
            type: .dynamic,
            targets: ["AtomicPlanCanvas"]
        )
    ],
    targets: [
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
                .copy("Metal/AtomicForwardShading.h"),
                .copy("Metal/AtomicAerialPerspective.h"),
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
        .testTarget(
            name: "AtomicBaseTests",
            dependencies: ["AtomicBase"],
            path: "Modules/AtomicBase/Tests/AtomicBaseTests",
            resources: [
                .process("Resources")
            ]
        ),

        // MARK: - AtomicRoom (Modules/AtomicRoom)

        // AtomicPlanDomain is engine-free (Foundation/CoreGraphics only) and MUST stay that way:
        // it must never gain a dependency on AtomicBase. That invariant used to be enforced
        // structurally, by AtomicRoom being a separate package; here it is a rule about this
        // target's dependency list, guarded by the hosts' architecture-boundary tests.
        .target(
            name: "AtomicPlanDomain",
            path: "Modules/AtomicRoom/Sources/AtomicPlanDomain"
        ),
        // AtomicPlanScene generates AtomicBase scenes from plans.
        .target(
            name: "AtomicPlanScene",
            dependencies: ["AtomicPlanDomain", "AtomicBase"],
            path: "Modules/AtomicRoom/Sources/AtomicPlanScene",
            swiftSettings: [
                // The scene generator was authored under the app's default-MainActor isolation;
                // explicit `nonisolated` marks the deliberate exceptions, exactly as in the app.
                .defaultIsolation(MainActor.self)
            ]
        ),
        // AtomicPlanCanvas is the reusable 2D canvas core (engine-free: AtomicPlanDomain +
        // SwiftUI/AppKit only).
        .target(
            name: "AtomicPlanCanvas",
            dependencies: ["AtomicPlanDomain"],
            path: "Modules/AtomicRoom/Sources/AtomicPlanCanvas",
            swiftSettings: [
                // The 2D canvas was authored under the app's default-MainActor isolation;
                // explicit `nonisolated` marks the pure-geometry exceptions, as in the app.
                .defaultIsolation(MainActor.self)
            ]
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
            // Golden/schema fixtures are read via #filePath, not Bundle resources.
            exclude: ["Fixtures"]
        ),
        .testTarget(
            name: "AtomicPlanSceneTests",
            dependencies: ["AtomicPlanScene", "AtomicPlanTestSupport", "AtomicBase"],
            path: "Modules/AtomicRoom/Tests/AtomicPlanSceneTests",
            // The scene-graph golden fixture is read via #filePath, not a Bundle resource.
            exclude: ["Fixtures"]
        ),
        .testTarget(
            name: "AtomicPlanCanvasTests",
            dependencies: ["AtomicPlanCanvas", "AtomicPlanDomain"],
            path: "Modules/AtomicRoom/Tests/AtomicPlanCanvasTests"
        )
    ]
)

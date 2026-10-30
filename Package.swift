// swift-tools-version: 6.4
// The swift-tools-version declares the minimum version of Swift required to build this package.

import PackageDescription

let package = Package(
    name: "Atomic",
    platforms: [
        .macOS(.v27)
    ],
    products: [
        .library(name: "AtomicAssets", targets: ["AtomicAssets"]),
        .library(name: "AtomicAssetPreviews", targets: ["AtomicAssetPreviews"]),
        .executable(name: "atomic-render-lab", targets: ["AtomicRenderLab"]),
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
        .executable(
            name: "atomic-workload",
            targets: ["AtomicWorkload"]
        )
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
        )
    ]
)

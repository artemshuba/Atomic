// swift-tools-version: 6.4
// The swift-tools-version declares the minimum version of Swift required to build this package.

import PackageDescription

let package = Package(
    name: "Atomic",
    platforms: [
        .macOS(.v27)
    ],
    products: [
        .library(
            name: "AtomicBase",
            type: .dynamic,
            targets: ["AtomicBase"]
        ),
        // Plan-authoring domain: metric floor plans (walls/openings/rooms/objects), topology
        // commands, validation, and document-package path containment. Engine-free (Foundation +
        // CoreGraphics only) — the shared core consumed by a host app and the editor's plan tooling.
        // AtomicBase stays domain-agnostic; this is an optional capability module beside it.
        .library(
            name: "AtomicPlanDomain",
            targets: ["AtomicPlanDomain"]
        ),
        // Headless project/scene validator for hosts and scripts: loads an .atomicproject or
        // .ascene exactly like the engine does and reports issues, stats, and misconfiguration
        // warnings (machine-readable with --json). See Tools/AtomicValidate.
        .executable(
            name: "atomic-validate",
            targets: ["AtomicValidate"]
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
        .target(
            name: "AtomicPlanDomain",
            path: "Modules/AtomicRoom/Sources/AtomicPlanDomain"
        ),
        .executableTarget(
            name: "AtomicValidate",
            dependencies: ["AtomicBase"],
            path: "Tools/AtomicValidate"
        ),
        .testTarget(
            name: "AtomicPlanDomainTests",
            dependencies: ["AtomicPlanDomain"],
            path: "Modules/AtomicRoom/Tests/AtomicPlanDomainTests"
        ),
        .testTarget(
            name: "AtomicBaseTests",
            dependencies: ["AtomicBase"],
            path: "Modules/AtomicBase/Tests/AtomicBaseTests",
            resources: [
                .process("Resources")
            ]
        )
    ]
)

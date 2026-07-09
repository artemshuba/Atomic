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

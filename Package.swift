// swift-tools-version: 6.4
// The swift-tools-version declares the minimum version of Swift required to build this package.

import PackageDescription
import CompilerPluginSupport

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
        )
    ],
    dependencies: [
        .package(
            url: "https://github.com/swiftlang/swift-syntax.git",
            exact: "604.0.0-prerelease-2026-06-05"
        )
    ],
    targets: [
        .target(
            name: "AtomicBase",
            dependencies: ["AtomicMacros"],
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
        .macro(
            name: "AtomicMacros",
            dependencies: [
                .product(name: "SwiftCompilerPlugin", package: "swift-syntax"),
                .product(name: "SwiftDiagnostics", package: "swift-syntax"),
                .product(name: "SwiftSyntax", package: "swift-syntax"),
                .product(name: "SwiftSyntaxBuilder", package: "swift-syntax"),
                .product(name: "SwiftSyntaxMacros", package: "swift-syntax")
            ],
            path: "Modules/AtomicMacros/Sources"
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
        )
    ]
)

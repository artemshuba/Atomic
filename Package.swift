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
        .library(
            name: "AtomicGravity",
            targets: ["AtomicGravity"]
        ),
        .library(
            name: "AtomicDestruction",
            targets: ["AtomicDestruction"]
        ),
        .library(
            name: "AtomicCloth",
            targets: ["AtomicCloth"]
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
                .process("Metal/PathTracer.metal"),
                .process("Metal/PostProcess.metal"),
                // Public shader-material headers, bundled so hosts compiling a
                // fragment from a source string (makeLibrary(source:)) can
                // inline them at runtime (ShaderMaterialSourceSupport).
                .copy("Metal/AtomicShaderMaterial.h"),
                .copy("Metal/AtomicSurfaceShader.h"),
                .copy("Metal/AtomicForwardShading.h"),
                .copy("Metal/AtomicAerialPerspective.h")
            ]
        ),
        .target(
            name: "AtomicGravity",
            dependencies: ["AtomicBase"],
            path: "Modules/AtomicGravity/Sources"
        ),
        .target(
            name: "AtomicDestruction",
            dependencies: ["AtomicBase", "AtomicGravity"],
            path: "Modules/AtomicDestruction/Sources"
        ),
        .target(
            name: "AtomicCloth",
            dependencies: ["AtomicBase"],
            path: "Modules/AtomicCloth/Sources"
        ),
        .testTarget(
            name: "AtomicBaseTests",
            dependencies: ["AtomicBase"],
            path: "Modules/AtomicBase/Tests/AtomicBaseTests",
            resources: [
                .process("Resources")
            ]
        ),
        .testTarget(
            name: "AtomicGravityTests",
            dependencies: ["AtomicGravity"],
            path: "Modules/AtomicGravity/Tests/AtomicGravityTests"
        ),
        .testTarget(
            name: "AtomicDestructionTests",
            dependencies: ["AtomicDestruction"],
            path: "Modules/AtomicDestruction/Tests/AtomicDestructionTests"
        ),
        .testTarget(
            name: "AtomicClothTests",
            dependencies: ["AtomicCloth"],
            path: "Modules/AtomicCloth/Tests/AtomicClothTests"
        )
    ]
)

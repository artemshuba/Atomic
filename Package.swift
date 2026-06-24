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
            targets: ["AtomicBase"]
        ),
        .library(
            name: "AtomicGravity",
            targets: ["AtomicGravity"]
        ),
        .library(
            name: "AtomicDestruction",
            targets: ["AtomicDestruction"]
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
                .process("Metal/RealisticPreview.metal"),
                .process("Metal/PostProcess.metal")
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
        )
    ]
)

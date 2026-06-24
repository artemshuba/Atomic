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
            name: "AtomicPhysics",
            targets: ["AtomicPhysics"]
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
            name: "AtomicPhysics",
            dependencies: ["AtomicBase"],
            path: "Modules/AtomicPhysics/Sources"
        ),
        .target(
            name: "AtomicDestruction",
            dependencies: ["AtomicBase", "AtomicPhysics"],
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
            name: "AtomicPhysicsTests",
            dependencies: ["AtomicPhysics"],
            path: "Modules/AtomicPhysics/Tests/AtomicPhysicsTests"
        ),
        .testTarget(
            name: "AtomicDestructionTests",
            dependencies: ["AtomicDestruction"],
            path: "Modules/AtomicDestruction/Tests/AtomicDestructionTests"
        )
    ]
)

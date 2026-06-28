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
                .process("Metal/PathTracer.metal"),
                .process("Metal/PostProcess.metal")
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

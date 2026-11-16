// swift-tools-version: 6.4
// AtomicAnimation — the optional skeletal animation and skinning module (see
// the design notes). Kept out of the root `Atomic` package like the other optional
// modules, so `AtomicBase` carries no skeleton, clip, skin-weight or morph semantics (decision R3).
// It depends on the root package for `AtomicBase` via a relative local path.
//
// Products:
//   AtomicAnimationCore — skeletons, poses, clips, players, skin bindings, morph targets and the CPU
//                         skin deformer. Pure Swift + simd, no AtomicBase: importers and offline tools
//                         use it without the renderer.
//   AtomicAnimation     — AnimatorComponent: plays a skeleton, publishes deformed meshes into a scene
//                         through Mesh.mutateVertices and moves nodes attached to joints.

import PackageDescription

// The deformer is per-vertex code; keep it optimized in debug builds too, so hosts debugging the
// rest of their app still play characters at frame rate.
let hotLoops: [SwiftSetting] = [.unsafeFlags(["-O"], .when(configuration: .debug))]

let package = Package(
    name: "AtomicAnimation",
    platforms: [
        .macOS(.v27)
    ],
    products: [
        .library(name: "AtomicAnimationCore", targets: ["AtomicAnimationCore"]),
        .library(name: "AtomicAnimation", targets: ["AtomicAnimation"])
    ],
    dependencies: [
        // The root package (AtomicBase). Relative to Modules/AtomicAnimation this is the repo root.
        .package(name: "Atomic", path: "../..")
    ],
    targets: [
        .target(
            name: "AtomicAnimationCore",
            path: "Sources/AtomicAnimationCore",
            swiftSettings: hotLoops
        ),
        .target(
            name: "AtomicAnimation",
            dependencies: [
                "AtomicAnimationCore",
                .product(name: "AtomicBase", package: "Atomic")
            ],
            path: "Sources/AtomicAnimation",
            swiftSettings: hotLoops
        ),
        .testTarget(
            name: "AtomicAnimationCoreTests",
            dependencies: ["AtomicAnimationCore"],
            path: "Tests/AtomicAnimationCoreTests"
        ),
        .testTarget(
            name: "AtomicAnimationTests",
            dependencies: [
                "AtomicAnimation",
                "AtomicAnimationCore",
                .product(name: "AtomicBase", package: "Atomic")
            ],
            path: "Tests/AtomicAnimationTests"
        )
    ]
)

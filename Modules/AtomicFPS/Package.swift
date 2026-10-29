// swift-tools-version: 6.4
// AtomicFPS — ready-made first-person navigation: a first-person camera rig and a controller
// component that looks, flies, or publishes walking intent for a character controller. It carries no
// gameplay semantics, so a walkthrough host uses it as readily as a game (see
// the design notes). Kept out of the root `Atomic` package like the other
// optional modules; it depends on the root package for `AtomicBase` and on `Modules/AtomicGravity`
// for the character-movement contract, both via relative local paths.
//
// Products:
//   AtomicFPS — FirstPersonCameraRig, FirstPersonControllerComponent, FirstPersonKeyBindings.

import PackageDescription

let package = Package(
    name: "AtomicFPS",
    platforms: [
        .macOS(.v27)
    ],
    products: [
        .library(
            name: "AtomicFPS",
            targets: ["AtomicFPS"]
        )
    ],
    dependencies: [
        // The root package (AtomicBase). Relative to Modules/AtomicFPS this is the repo root.
        .package(name: "Atomic", path: "../.."),
        .package(name: "AtomicGravity", path: "../AtomicGravity")
    ],
    targets: [
        .target(
            name: "AtomicFPS",
            dependencies: [
                .product(name: "AtomicBase", package: "Atomic"),
                .product(name: "AtomicGravity", package: "AtomicGravity")
            ],
            path: "Sources/AtomicFPS"
        ),
        .testTarget(
            name: "AtomicFPSTests",
            dependencies: [
                "AtomicFPS",
                .product(name: "AtomicBase", package: "Atomic"),
                .product(name: "AtomicGravity", package: "AtomicGravity")
            ],
            path: "Tests/AtomicFPSTests"
        )
    ]
)

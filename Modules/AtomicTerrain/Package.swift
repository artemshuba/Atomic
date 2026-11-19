// swift-tools-version: 6.4
// AtomicTerrain — the optional terrain module. Kept out of
// the root `Atomic` package like the other optional modules, so `AtomicBase` carries no terrain types.
// It depends on the root package for `AtomicBase` via a relative local path.
//
// Products:
//   AtomicTerrainCore — height sources, tile addresses, pages, the page cache and executors, and the
//                       screen-space-error quadtree selector. Pure Swift + simd, no AtomicBase, so it is
//                       testable headless and usable by collision and offline tools.
//   AtomicTerrain     — TerrainComponent: a fixed pool of tile nodes that follows the selection by
//                       rewriting vertices in place.

import PackageDescription

// Page building and vertex writing are per-sample loops; keep them optimized in debug builds too.
let hotLoops: [SwiftSetting] = [.unsafeFlags(["-O"], .when(configuration: .debug))]

let package = Package(
    name: "AtomicTerrain",
    platforms: [
        .macOS(.v27)
    ],
    products: [
        .library(name: "AtomicTerrainCore", targets: ["AtomicTerrainCore"]),
        .library(name: "AtomicTerrain", targets: ["AtomicTerrain"])
    ],
    dependencies: [
        // The root package (AtomicBase). Relative to Modules/AtomicTerrain this is the repo root.
        .package(name: "Atomic", path: "../..")
    ],
    targets: [
        .target(
            name: "AtomicTerrainCore",
            path: "Sources/AtomicTerrainCore",
            swiftSettings: hotLoops
        ),
        .target(
            name: "AtomicTerrain",
            dependencies: [
                "AtomicTerrainCore",
                .product(name: "AtomicBase", package: "Atomic")
            ],
            path: "Sources/AtomicTerrain",
            swiftSettings: hotLoops
        ),
        .testTarget(
            name: "AtomicTerrainCoreTests",
            dependencies: ["AtomicTerrainCore"],
            path: "Tests/AtomicTerrainCoreTests"
        ),
        .testTarget(
            name: "AtomicTerrainTests",
            dependencies: [
                "AtomicTerrain",
                "AtomicTerrainCore",
                .product(name: "AtomicBase", package: "Atomic")
            ],
            path: "Tests/AtomicTerrainTests"
        )
    ]
)

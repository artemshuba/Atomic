// swift-tools-version: 6.4
// AtomicGravity — the optional physics/simulation experiment, kept out of the root
// `Atomic` package so external consumers of `AtomicBase` never compile or ship physics
// code. It depends on the root package for
// `AtomicBase` (Scene/Node/Component/math/geometry) via a relative local path, mirroring
// how `Modules/AtomicGraph` is a standalone in-repo package consumed by the editor.
//
// Products:
//   AtomicGravity      — rigid-body solver (PhysicsWorld/PhysicsSystem/RigidBody/Collider).
//   AtomicDestruction  — Voronoi fracture; depends on AtomicGravity for rigid-body shards.
//   AtomicCloth        — XPBD cloth; depends only on AtomicBase.
//   AtomicCollision    — stateless filtering plus discrete and swept geometry queries.
//   AtomicCollisionEvidence — strict schema-v1 replay of authored humanoid capsule evidence.

import PackageDescription

let package = Package(
    name: "AtomicGravity",
    platforms: [
        .macOS(.v27)
    ],
    products: [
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
        ),
        .library(
            name: "AtomicCollision",
            targets: ["AtomicCollision"]
        ),
        .library(
            name: "AtomicCollisionEvidence",
            targets: ["AtomicCollisionEvidence"]
        ),
        .executable(
            name: "atomic-collision-evidence-check",
            targets: ["AtomicCollisionEvidenceCLI"]
        ),
        .executable(
            name: "atomic-collision-geometry-evidence-check",
            targets: ["AtomicCollisionGeometryEvidenceCLI"]
        ),
        .executable(
            name: "atomic-collision-mesh-evidence-check",
            targets: ["AtomicCollisionMeshEvidenceCLI"]
        ),
        .executable(
            name: "atomic-collision-global-mesh-evidence-check",
            targets: ["AtomicCollisionGlobalMeshEvidenceCLI"]
        )
    ],
    dependencies: [
        // The root package (AtomicBase). Relative to Modules/AtomicGravity this is the repo root.
        .package(name: "Atomic", path: "../..")
    ],
    targets: [
        .target(
            name: "AtomicGravity",
            dependencies: [
                .product(name: "AtomicBase", package: "Atomic")
            ],
            path: "Sources/AtomicGravity"
        ),
        .target(
            name: "AtomicDestruction",
            dependencies: [
                .product(name: "AtomicBase", package: "Atomic"),
                "AtomicGravity"
            ],
            path: "Sources/AtomicDestruction"
        ),
        .target(
            name: "AtomicCloth",
            dependencies: [
                .product(name: "AtomicBase", package: "Atomic")
            ],
            path: "Sources/AtomicCloth"
        ),
        .target(
            name: "AtomicCollision",
            dependencies: [
                .product(name: "AtomicBase", package: "Atomic")
            ],
            path: "Sources/AtomicCollision"
        ),
        .target(
            name: "AtomicCollisionEvidence",
            dependencies: [
                .product(name: "AtomicBase", package: "Atomic"),
                "AtomicCollision"
            ],
            path: "Sources/AtomicCollisionEvidence"
        ),
        .executableTarget(
            name: "AtomicCollisionEvidenceCLI",
            dependencies: ["AtomicCollisionEvidence"],
            path: "Sources/AtomicCollisionEvidenceCLI"
        ),
        .executableTarget(
            name: "AtomicCollisionGeometryEvidenceCLI",
            dependencies: ["AtomicCollisionEvidence"],
            path: "Sources/AtomicCollisionGeometryEvidenceCLI"
        ),
        .executableTarget(
            name: "AtomicCollisionMeshEvidenceCLI",
            dependencies: ["AtomicCollisionEvidence"],
            path: "Sources/AtomicCollisionMeshEvidenceCLI"
        ),
        .executableTarget(
            name: "AtomicCollisionGlobalMeshEvidenceCLI",
            dependencies: ["AtomicCollisionEvidence"],
            path: "Sources/AtomicCollisionGlobalMeshEvidenceCLI"
        ),
        .testTarget(
            name: "AtomicGravityTests",
            dependencies: ["AtomicGravity"],
            path: "Tests/AtomicGravityTests"
        ),
        .testTarget(
            name: "AtomicDestructionTests",
            dependencies: ["AtomicDestruction"],
            path: "Tests/AtomicDestructionTests"
        ),
        .testTarget(
            name: "AtomicClothTests",
            dependencies: ["AtomicCloth"],
            path: "Tests/AtomicClothTests"
        ),
        .testTarget(
            name: "AtomicCollisionTests",
            dependencies: ["AtomicCollision"],
            path: "Tests/AtomicCollisionTests"
        ),
        .testTarget(
            name: "AtomicCollisionEvidenceTests",
            dependencies: ["AtomicCollision", "AtomicCollisionEvidence"],
            path: "Tests/AtomicCollisionEvidenceTests"
        )
    ]
)

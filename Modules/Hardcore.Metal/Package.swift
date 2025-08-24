// swift-tools-version: 6.2
// The swift-tools-version declares the minimum version of Swift required to build this package.

import PackageDescription

let package = Package(
    name: "Hardcore.Metal",
    products: [
        // Products define the executables and libraries a package produces, making them visible to other packages.
        .library(
            name: "Hardcore.Metal",
            targets: ["HardcoreMetal"]
        ),
    ],
    dependencies: [
        .package(path: "../Hardcore.Core"),
        .package(path: "../Hardcore.Render")
    ],
    targets: [
        // Targets are the basic building blocks of a package, defining a module or a test suite.
        // Targets can depend on other targets in this package and products from dependencies.
        .target(
            name: "HardcoreMetal",
            dependencies: [
                "Hardcore.Core",
                "Hardcore.Render"
            ]
        ),
    ]
)

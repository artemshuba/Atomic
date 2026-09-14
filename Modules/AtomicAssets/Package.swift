// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "AtomicAssets",
    platforms: [.macOS(.v13)],
    products: [.library(name: "AtomicAssets", targets: ["AtomicAssets"])],
    targets: [
        .target(name: "AtomicAssets"),
        .testTarget(name: "AtomicAssetsTests", dependencies: ["AtomicAssets"])
    ]
)

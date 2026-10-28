import AtomicBase
import CryptoKit
import Foundation

struct ClassicAssets: Sendable {
    let root: URL
    let sceneAsset: SceneAsset
    let baseSize: Int
    let lightmapSize: Int
    let fileHashes: [String: String]

    @MainActor
    static func prepare(at root: URL, baseSize: Int = 2048, lightmapSize: Int = 1024) async throws -> ClassicAssets {
        let hashes = try await Task.detached(priority: .userInitiated) {
            try writeInputs(at: root, baseSize: baseSize, lightmapSize: lightmapSize)
        }.value
        let registry = AssetRegistry(loaders: [AtomicMeshAssetLoader(), AtomicSceneAssetLoader()])
        let loaded = try await registry.load(AssetLoadRequest(url: root.appendingPathComponent("Scenes/Level.ascene"),
            requestedKind: .scene), context: AssetLoadingContext(registry: registry))
        guard case .scene(let scene) = loaded, scene.issues.isEmpty else { throw CocoaError(.coderInvalidValue) }
        return ClassicAssets(root: root, sceneAsset: scene, baseSize: baseSize, lightmapSize: lightmapSize, fileHashes: hashes)
    }

    func base(_ index: Int) -> TextureReference { .file(root.appendingPathComponent("Assets/base-\(index).png")) }
    func lightmap(_ index: Int) -> TextureReference {
        .file(root.appendingPathComponent("Assets/lightmap-\(index).png"), colorEncoding: .linear)
    }

    private static func writeInputs(at root: URL, baseSize: Int, lightmapSize: Int) throws -> [String: String] {
        guard baseSize > 0, lightmapSize > 0, !FileManager.default.fileExists(atPath: root.path) else {
            throw CocoaError(.fileWriteFileExists)
        }
        for name in ["Assets", "Scenes"] {
            try FileManager.default.createDirectory(at: root.appendingPathComponent(name), withIntermediateDirectories: true)
        }
        var hashes: [String: String] = [:]
        func write(_ data: Data, _ path: String) throws {
            try data.write(to: root.appendingPathComponent(path), options: .withoutOverwriting)
            hashes[path] = SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
        }
        for index in 0..<16 {
            for baked in [false, true] {
                let size = baked ? lightmapSize : baseSize
                try autoreleasepool {
                    var pixels = [UInt8](repeating: 255, count: size * size * 4)
                    for y in 0..<size { for x in 0..<size {
                        let stripe = (x * 8 / size + y * 8 / size) % 2
                        let color: (UInt8, UInt8, UInt8)
                        if baked {
                            let value = UInt8(16 + (index % 4) * 8 + x * 24 / size + y * 24 / size)
                            color = (value, value, value)
                        } else {
                            color = (UInt8(80 + index % 4 * 40 + stripe * 15),
                                     UInt8(80 + index / 4 * 40 + stripe * 15), UInt8(160 - stripe * 30))
                        }
                        let offset = (y * size + x) * 4
                        pixels[offset] = color.0; pixels[offset + 1] = color.1; pixels[offset + 2] = color.2
                    } }
                    try write(FixturePNG.encode(pixels: pixels, size: size), "Assets/\(baked ? "lightmap" : "base")-\(index).png")
                }
            }
        }
        let mesh = patch()
        try write(BinaryMeshContainer.encode(vertices: mesh.vertices, indices: mesh.indices,
            id: UUID(uuidString: "A7000023-0000-4000-8000-000000000001")!), "Assets/Surface.amesh")
        var nodes: [[String: Any]] = []
        for index in 0..<2000 {
            nodes.append(["name": "Surface-\(index)", "mesh": "../Assets/Surface.amesh",
                "position": [(Double(index % 50) - 24.5) * 2, 0, (Double(index / 50) - 19.5) * 2],
                "material": ["type": "textured", "color": [1, 1, 1], "lightingEnabled": false,
                    "diffuseTexture": "../Assets/base-\(index % 16).png",
                    "lightmapTexture": "../Assets/lightmap-\(index % 16).png"]])
        }
        let document: [String: Any] = ["version": 1, "nodes": nodes,
            "environment": ["background": ["type": "color", "color": [0.02, 0.03, 0.04]]],
            "cameras": [["name": "Level camera", "position": [0, 90, 140], "lookAt": [0, 0, 0],
                         "fov": 75, "near": 0.1, "far": 500, "active": true]]]
        try write(JSONSerialization.data(withJSONObject: document, options: [.sortedKeys]), "Scenes/Level.ascene")
        return hashes
    }

    private static func patch() -> Mesh {
        var vertices: [Vertex] = []
        var indices: [UInt32] = []
        for z in 0...8 { for x in 0...8 {
            let uv = Vector2(Float(x) / 8, Float(z) / 8)
            vertices.append(Vertex(position: Vector3((uv.x - 0.5) * 1.8, 0, (uv.y - 0.5) * 1.8),
                color: Vector3(1, 1, 1), normal: Vector3(0, 1, 0), uv: uv, uv1: uv))
        } }
        for z in 0..<8 { for x in 0..<8 {
            let a = UInt32(z * 9 + x), b = a + 1, c = a + 9, d = c + 1
            indices += [a, c, b, b, c, d]
        } }
        return Mesh(vertices: vertices, indices: indices)
    }
}

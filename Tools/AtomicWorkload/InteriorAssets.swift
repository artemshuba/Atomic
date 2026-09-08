import AtomicBase
import CoreGraphics
import CryptoKit
import Foundation
import ImageIO
import UniformTypeIdentifiers

/// File-backed room inputs, retained outside lifecycle timing. Captures always use 2048² maps;
/// smaller maps are available to functional tests only. The generated files are capture evidence.
struct InteriorAssets: Sendable {
    let root: URL
    let sceneAsset: SceneAsset
    let textureSize: Int
    let fileHashes: [String: String]

    @MainActor
    static func prepare(at root: URL, textureSize: Int = 2048) async throws -> InteriorAssets {
        let hashes = try await Task.detached(priority: .userInitiated) {
            try writeInputs(at: root, textureSize: textureSize)
        }.value
        let registry = AssetRegistry(loaders: [AtomicMaterialAssetLoader(), AtomicSceneAssetLoader()])
        let loaded = try await registry.load(AssetLoadRequest(url: root.appendingPathComponent("Scenes/Room.ascene"),
            requestedKind: .scene), context: AssetLoadingContext(registry: registry))
        guard case .scene(let scene) = loaded, scene.issues.isEmpty else { throw CocoaError(.coderInvalidValue) }
        return InteriorAssets(root: root, sceneAsset: scene, textureSize: textureSize, fileHashes: hashes)
    }

    private static func writeInputs(at root: URL, textureSize: Int) throws -> [String: String] {
        guard textureSize > 0, !FileManager.default.fileExists(atPath: root.path) else {
            throw CocoaError(.fileWriteFileExists)
        }
        for folder in ["Assets/Textures", "Assets/Materials", "Scenes"] {
            try FileManager.default.createDirectory(at: root.appendingPathComponent(folder), withIntermediateDirectories: true)
        }
        let maps = ["specular", "normal", "roughness", "metallic", "ao", "orm", "emission", "lightmap", "displacement"]
        var hashes: [String: String] = [:]
        func write(_ data: Data, _ path: String) throws {
            try data.write(to: root.appendingPathComponent(path), options: .withoutOverwriting)
            hashes[path] = SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
        }
        for index in 0..<25 {
            let name = index < 16 ? "albedo-\(index)" : maps[index - 16]
            try autoreleasepool {
                try write(texturePNG(name: name, palette: index, size: textureSize), "Assets/Textures/\(name).png")
            }
        }
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        for index in 0..<16 {
            var material = AtomicMaterialAssetDocument(type: "textured", color: [1, 1, 1],
                roughness: index == 15 ? 0.08 : 0.65, metallic: index == 3 ? 0.8 : 0)
            material.diffuseTexture = "../Textures/albedo-\(index).png"
            material.specularTexture = "../Textures/specular.png"
            material.normalTexture = "../Textures/normal.png"
            material.roughnessTexture = "../Textures/roughness.png"
            material.metallicTexture = "../Textures/metallic.png"
            material.ambientOcclusionTexture = "../Textures/ao.png"
            material.occlusionRoughnessMetallicTexture = "../Textures/orm.png"
            material.emissionTexture = "../Textures/emission.png"
            material.lightmapTexture = "../Textures/lightmap.png"
            material.displacementTexture = "../Textures/displacement.png"
            material.uvTransform = .init(offset: [0, 0], scale: [index % 2 == 0 ? 1 : -1, 1])
            material.textureFactors = .init(roughness: 1, metallic: 1, ambientOcclusionStrength: 0.75,
                                            displacementScale: 0.015)
            material.cullMode = .none
            if index == 15 { material.transmission = 0.85; material.ior = 1.45; material.thickness = 0.02 }
            try write(encoder.encode(material), "Assets/Materials/material-\(index).amaterial")
        }
        try write(JSONSerialization.data(withJSONObject: roomDocument(), options: [.sortedKeys]), "Scenes/Room.ascene")
        return hashes
    }

    private static func texturePNG(name: String, palette: Int, size: Int) throws -> Data {
        var pixels = [UInt8](repeating: 255, count: size * size * 4)
        for y in 0..<size {
            for x in 0..<size {
                let stripe = ((x * 16 / size) + (y * 16 / size)) % 2
                let color: (UInt8, UInt8, UInt8)
                switch name {
                case "normal": color = (stripe == 0 ? 118 : 138, 128, 254)
                case "roughness": color = (180, 180, 180)
                case "metallic", "emission": color = (0, 0, 0)
                case "orm": color = (255, 180, 0)
                case "ao", "lightmap": color = (255, 255, 255)
                case "specular": color = (128, 128, 128)
                case "displacement": color = (stripe == 0 ? 112 : 144, 128, 128)
                default:
                    let step = stripe * 12
                    color = (UInt8(100 + (palette * 17) % 110 + step),
                             UInt8(90 + (palette * 29) % 120 + step), UInt8(80 + (palette * 37) % 130 + step))
                }
                let offset = (y * size + x) * 4
                pixels[offset] = color.0; pixels[offset + 1] = color.1; pixels[offset + 2] = color.2
            }
        }
        guard let provider = CGDataProvider(data: Data(pixels) as CFData),
              let image = CGImage(width: size, height: size, bitsPerComponent: 8, bitsPerPixel: 32,
                bytesPerRow: size * 4, space: CGColorSpaceCreateDeviceRGB(),
                bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.premultipliedLast.rawValue),
                provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent) else {
            throw CocoaError(.coderInvalidValue)
        }
        let data = NSMutableData()
        guard let destination = CGImageDestinationCreateWithData(data, UTType.png.identifier as CFString, 1, nil) else {
            throw CocoaError(.fileWriteUnknown)
        }
        CGImageDestinationAddImage(destination, image, nil)
        guard CGImageDestinationFinalize(destination) else { throw CocoaError(.fileWriteUnknown) }
        return data as Data
    }

    private static func roomDocument() -> [String: Any] {
        var nodes: [[String: Any]] = []
        func box(_ name: String, _ position: [Double], _ scale: [Double], _ material: Int) {
            nodes.append(["name": name, "procedural": ["type": "cube", "size": 1], "position": position,
                "scale": scale, "material": ["asset": "../Assets/Materials/material-\(material).amaterial"]])
        }
        for z in 0..<10 { for x in 0..<10 {
            box("Floor-\(z * 10 + x)", [Double(x) - 4.5, -0.01, Double(z) - 4.5], [1, 0.02, 1], (x + z) % 15)
        } }
        box("Back wall", [0, 1.5, -5], [10, 3, 0.02], 2)
        box("Left wall", [-5, 1.5, 0], [0.02, 3, 10], 2)
        box("Right wall", [5, 1.5, 0], [0.02, 3, 10], 2)
        box("Glass divider A", [-2.5, 1.2, -1], [2, 2.4, 0.02], 15)
        box("Glass divider B", [2.5, 1.2, -1], [2, 2.4, 0.02], 15)
        for index in 0..<16 {
            nodes.append(["name": "Vase-\(index)", "procedural": ["type": "sphere", "radius": 0.35,
                "latitudeSegments": 50, "longitudeSegments": 64],
                "position": [Double(index % 4) * 2.1 - 3.15, 0.7, Double(index / 4) * 2.1 - 3.15],
                "scale": [1.0, 2.0, 1.0], "material": ["asset": "../Assets/Materials/material-\(index % 15).amaterial"]])
        }
        for index in 0..<4 {
            let x = index % 2 == 0 ? -2.0 : 2.0, z = index < 2 ? -2.0 : 2.0
            box("Table-\(index)", [x, 0.8, z], [1.6, 0.08, 1], 1)
            for leg in 0..<4 {
                box("Table-\(index)-leg-\(leg)", [x + (leg % 2 == 0 ? -0.65 : 0.65), 0.4,
                    z + (leg < 2 ? -0.35 : 0.35)], [0.08, 0.8, 0.08], 3)
            }
            for side in [-1.0, 1.0] {
                let chairZ = z + side * 1.1
                box("Chair-\(index)-\(side)-seat", [x, 0.45, chairZ], [0.6, 0.08, 0.6], 5)
                box("Chair-\(index)-\(side)-back", [x, 0.8, chairZ + side * 0.27], [0.6, 0.7, 0.06], 5)
                for leg in 0..<4 {
                    box("Chair-\(index)-\(side)-leg-\(leg)", [x + (leg % 2 == 0 ? -0.24 : 0.24), 0.2,
                        chairZ + (leg < 2 ? -0.24 : 0.24)], [0.06, 0.4, 0.06], 3)
                }
            }
        }
        var lights: [[String: Any]] = []
        for index in 0..<8 {
            let x = Double(index % 4) * 2.4 - 3.6
            let z: Double = index < 4 ? -3 : 3
            lights.append(["name": "Local-\(index)", "type": "point", "position": [x, 2.7, z],
                "color": [1.0, 0.92, 0.8], "intensity": 3.0, "range": 8.0, "castsShadows": index < 4])
        }
        return ["version": 1, "environment": ["background": ["type": "color", "color": [0.03, 0.04, 0.06]],
            "lighting": ["color": [1, 1, 1], "intensity": 0.12]],
            "cameras": [["name": "Room camera", "position": [0, 7, 13], "lookAt": [0, 1, 0],
                         "fov": 65, "near": 0.05, "far": 60, "active": true]],
            "lights": lights, "nodes": nodes]
    }
}

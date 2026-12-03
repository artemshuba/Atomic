import CoreGraphics
import Foundation

/// Renders a material to a static thumbnail image off-screen and caches the result.
///
/// Reusable across hosts so material previews don't each run a live
/// render loop. Rendering is one-shot via `Renderer.renderImage` (no attached view, no
/// continuous loop), so a cached thumbnail costs nothing on the main thread until the
/// material's content actually changes.
@MainActor
public final class MaterialThumbnailRenderer {
    private let runtime: SceneRuntime
    private let cacheLimit: Int
    private var cache: [Key: CGImage] = [:]
    private var lruOrder: [Key] = []
    private var isTornDown = false

    /// Creates a thumbnail renderer with its own offscreen runtime.
    /// - Parameter cacheLimit: Maximum number of cached thumbnails (LRU-evicted beyond this).
    /// - Throws: If the offscreen renderer cannot be created.
    public init(cacheLimit: Int = 64) throws {
        self.runtime = try SceneRuntime()
        self.cacheLimit = max(1, cacheLimit)
        runtime.renderer.toneMappingMode = .acesApproximation
        runtime.renderer.exposure = -0.1
        runtime.renderer.applyQualityPreset(.performance)
    }

    /// Returns a cached thumbnail for `material`, rendering one on a cache miss. `size` is in
    /// points and `scale` maps it to backing pixels. Returns nil if the backend cannot render.
    ///
    /// - Note: `async` since the render-actor migration — it `await`s ``Renderer/renderImage`` (a raster
    ///   still here, one hop). Migration: add `await` at the call site.
    public func thumbnail(for material: any Material, size: CGSize, scale: CGFloat = 2) async -> CGImage? {
        guard !isTornDown else { return nil }
        let pixelWidth = max(1, Int((size.width * scale).rounded()))
        let pixelHeight = max(1, Int((size.height * scale).rounded()))
        let key = Key(signature: Self.signature(for: material), width: pixelWidth, height: pixelHeight)

        if let cached = cache[key] {
            touch(key)
            return cached
        }

        guard let image = await render(material: material, pixelWidth: pixelWidth, pixelHeight: pixelHeight),
              !isTornDown else {
            return nil
        }
        store(key, image)
        return image
    }

    /// Empties the thumbnail cache.
    public func clearCache() {
        cache.removeAll()
        lruOrder.removeAll()
    }

    /// Releases the renderer and its GPU caches. Hosts that retain a thumbnail renderer for a document
    /// lifetime must call this when that document closes; clearing the image cache alone does not release
    /// the off-screen `SceneRuntime`.
    public func teardown() {
        guard !isTornDown else { return }
        isTornDown = true
        clearCache()
        runtime.teardown()
    }

    private func render(material: any Material, pixelWidth: Int, pixelHeight: Int) async -> CGImage? {
        let scene = Self.makeScene(material: material)
        guard let cameraNode = scene.activeCamera,
              let rendered = await runtime.renderer.renderImage(
                scene: scene,
                camera: cameraNode,
                size: CGSize(width: pixelWidth, height: pixelHeight),
                supersampleFactor: 2
              ) else {
            return nil
        }
        return Self.cgImage(from: rendered)
    }

    /// The studio scene used for every material thumbnail: a sphere lit by a key + fill light
    /// in a soft IBL environment. Public so other hosts can match the look or reuse it.
    public static func makeScene(material: any Material) -> Scene {
        let scene = Scene(environment: SceneEnvironment(
            background: .color(Vector3(0.015, 0.015, 0.018), colorEncoding: .linear),
            ambientLight: .color(Vector3(0.015, 0.016, 0.018)),
            lighting: SceneEnvironmentLighting(
                color: Vector3(0.05, 0.06, 0.07),
                colorEncoding: .linear,
                intensity: 0.4
            ),
            imageBasedLighting: SceneImageBasedLighting(
                diffuseColor: Vector3(0.55, 0.62, 0.72),
                specularColor: Vector3(1.0, 0.94, 0.84),
                colorEncoding: .sRGB,
                diffuseIntensity: 0.18,
                specularIntensity: 0.9
            )
        ))
        scene.addCamera(
            name: "Thumbnail Camera",
            position: Vector3(0, 0.05, 3.1),
            lookAt: Vector3(0, 0, 0),
            fov: 32,
            near: 0.05,
            far: 20
        )
        scene.addLight(
            name: "Key Light",
            type: .directional,
            color: Vector3(1, 0.95, 0.85),
            intensity: 2.6,
            rotation: Vector3(-0.75, -0.65, 0)
        )
        scene.addLight(
            name: "Fill Light",
            type: .point,
            color: Vector3(0.42, 0.55, 1),
            intensity: 0.55,
            range: 5,
            position: Vector3(-1.8, 1.5, 2.2)
        )
        scene.addMesh(
            name: "Sphere",
            mesh: Primitives.sphere(radius: 1, latitudeSegments: 48, longitudeSegments: 96),
            material: material,
            isSelectable: false
        )
        return scene
    }

    /// A stable content signature: two materials with the same signature render identically,
    /// so the cache key changes exactly when the rendered result would.
    static func signature(for material: any Material) -> String {
        switch material {
        case let basic as BasicMaterial:
            let s = basic.surface
            return [
                "basic", color(s.baseColor), "\(s.colorEncoding)",
                "\(s.roughness)", "\(s.metallic)", "\(s.specularStrength)",
                "e:\(color(s.emissionColor)),\(s.emissionStrength)",
                "cc:\(s.clearcoat),\(s.clearcoatRoughness)",
                "sh:\(s.sheen),\(color(s.sheenTint)),\(s.sheenRoughness)",
                "an:\(s.anisotropy),\(s.anisotropyRotation)",
                "tr:\(s.transmission),\(s.ior),\(s.thickness),\(color(s.attenuationColor)),\(s.attenuationDistance)",
                "ss:\(s.subsurface),\(color(s.subsurfaceColor)),\(s.subsurfaceRadius)",
                "\(basic.isEmissive)", "\(basic.lightingEnabled)", "\(basic.usesVertexColor)",
                "\(basic.cullMode)"
            ].joined(separator: "|")
        case let textured as TextureMaterial:
            let s = textured.surface
            return [
                "textured", color(s.baseColor), "\(s.colorEncoding)",
                "\(s.roughness)", "\(s.metallic)", "\(s.specularStrength)",
                "e:\(color(s.emissionColor)),\(s.emissionStrength)",
                "cc:\(s.clearcoat),\(s.clearcoatRoughness)",
                "sh:\(s.sheen),\(color(s.sheenTint)),\(s.sheenRoughness)",
                "an:\(s.anisotropy),\(s.anisotropyRotation)",
                "tr:\(s.transmission),\(s.ior),\(s.thickness),\(color(s.attenuationColor)),\(s.attenuationDistance)",
                "ss:\(s.subsurface),\(color(s.subsurfaceColor)),\(s.subsurfaceRadius)",
                "\(textured.lightingEnabled)", "\(textured.usesVertexColor)", "\(textured.cullMode)",
                "d:" + tex(textured.diffuseTexture),
                "s:" + tex(textured.specularTexture),
                "n:" + tex(textured.normalTexture),
                "r:" + tex(textured.roughnessTexture),
                "m:" + tex(textured.metallicTexture),
                "ao:" + tex(textured.ambientOcclusionTexture),
                "orm:" + tex(textured.occlusionRoughnessMetallicTexture),
                "eTex:" + tex(textured.emissionTexture),
                "lm:" + tex(textured.lightmapTexture),
                "lmLayers:" + textured.lightmapLayerTextures.map { tex($0) }.joined(separator: ","),
                "lmWeights:" + textured.lightLayerWeights.map { String($0) }.joined(separator: ","),
                "disp:" + tex(textured.displacementTexture),
                "ssTex:" + tex(textured.subsurfaceTexture),
                "uv:\(textured.uvTransform.offset.x),\(textured.uvTransform.offset.y),"
                    + "\(textured.uvTransform.scale.x),\(textured.uvTransform.scale.y)"
                    + (textured.uvTransform.horizontalRotation == 0 ? "" : ",\(textured.uvTransform.horizontalRotation)"),
                "f:\(textured.textureFactors.roughness),\(textured.textureFactors.metallic),"
                    + "\(textured.textureFactors.ambientOcclusionStrength),"
                    + "\(textured.textureFactors.displacementScale)"
            ].joined(separator: "|")
        case let grid as GridMaterial:
            let g = grid.grid
            return [
                "grid", surfaceSignature(grid.surface), "\(grid.lightingEnabled)", "\(grid.cullMode)",
                "enabled:\(g.isEnabled)", "spacing:\(g.spacing)", "majorEvery:\(g.majorLineEvery)",
                "minor:\(color(g.minorColor)),\(g.minorAlpha)",
                "major:\(color(g.majorColor)),\(g.majorAlpha)",
                "axes:\(color(g.xAxisColor)),\(color(g.zAxisColor)),\(g.axisAlpha)",
                "widths:\(g.minorLineWidthPixels),\(g.majorLineWidthPixels),\(g.axisLineWidthPixels)",
                "fade:\(g.fadeStartDistance),\(g.fadeEndDistance)", "\(g.colorEncoding)"
            ].joined(separator: "|")
        case let shader as ShaderMaterial:
            // A bake draws instead of the shader, so it keys like the textured material it is.
            if let baked = shader.baked {
                return "shader-baked|" + signature(for: baked)
            }
            // The thumbnail runtime does not register editor graph definitions, so ShaderMaterial draws
            // through its fallback surface. Key exactly the state that fallback renderer consumes.
            return [
                "shader-fallback", surfaceSignature(shader.fallbackSurface),
                "\(shader.fallbackIsEmissive)", "\(shader.fallbackLightingEnabled)",
                "\(shader.fallbackUsesVertexColor)", "\(shader.rasterBlendMode)", "\(shader.cullMode)"
            ].joined(separator: "|")
        case let backdrop as PortalBackdropMaterial:
            let layerSignature = backdrop.layers.map { layer in
                [
                    tex(layer.texture),
                    "\(layer.scrollVelocity.x),\(layer.scrollVelocity.y)",
                    "\(layer.opacity)",
                    "\(layer.uvTransform.offset.x),\(layer.uvTransform.offset.y),"
                        + "\(layer.uvTransform.scale.x),\(layer.uvTransform.scale.y)"
                ].joined(separator: ",")
            }.joined(separator: ";")
            return [
                "portal-backdrop", layerSignature, "\(backdrop.projection)",
                "\(backdrop.depthBehavior)", color(backdrop.fallbackColor),
                "\(backdrop.colorEncoding)", "\(backdrop.cullMode)"
            ].joined(separator: "|")
        default:
            return "other|\(ObjectIdentifier(material as AnyObject))"
        }
    }

    private static func color(_ value: Vector3) -> String {
        "\(value.x),\(value.y),\(value.z)"
    }

    private static func surfaceSignature(_ surface: SurfaceProperties) -> String {
        [
            color(surface.baseColor), "\(surface.colorEncoding)",
            "\(surface.roughness)", "\(surface.metallic)", "\(surface.specularStrength)",
            "e:\(color(surface.emissionColor)),\(surface.emissionStrength)",
            "cc:\(surface.clearcoat),\(surface.clearcoatRoughness)",
            "sh:\(surface.sheen),\(color(surface.sheenTint)),\(surface.sheenRoughness)",
            "an:\(surface.anisotropy),\(surface.anisotropyRotation)",
            "tr:\(surface.transmission),\(surface.ior),\(surface.thickness),"
                + "\(color(surface.attenuationColor)),\(surface.attenuationDistance)",
            "ss:\(surface.subsurface),\(color(surface.subsurfaceColor)),\(surface.subsurfaceRadius)"
        ].joined(separator: "|")
    }

    private static func tex(_ reference: TextureReference?) -> String {
        guard let reference else { return "-" }
        switch reference.source {
        case .file(let url):
            return "file:\(url.path):\(reference.colorEncoding)"
        case .generated(let asset):
            return [
                "generated", asset.id.uuidString, "\(asset.revision)",
                "\(asset.width)x\(asset.height)", "\(asset.pixelFormat)", "\(reference.colorEncoding)"
            ].joined(separator: ":")
        case .dynamic(let asset):
            return [
                "dynamic", asset.id.uuidString, "\(asset.revision)",
                "\(asset.width)x\(asset.height)x\(asset.arrayLength)",
                "\(asset.pixelFormat)", "\(reference.colorEncoding)"
            ].joined(separator: ":")
        case .animated(let asset):
            // The selected frame participates: a thumbnail of frame 3 is a different image than frame 0.
            return ["animated", asset.id.uuidString, "\(asset.frameIndex)", tex(reference.resolvedFrame)]
                .joined(separator: ":")
        case .external(let texture):
            // Identity only: a live GPU texture has no revision, so a cached thumbnail shows whatever
            // the texture held when it was rendered. Thumbnails are not a live view of host textures.
            let identity = String(UInt(bitPattern: Int(bitPattern: ObjectIdentifier(texture))), radix: 16)
            return "external:\(identity):\(reference.colorEncoding)"
        }
    }

    private static func cgImage(from image: RenderedImage) -> CGImage? {
        guard image.width > 0,
              image.height > 0,
              image.rgba8Pixels.count == image.width * image.height * 4,
              let provider = CGDataProvider(data: Data(image.rgba8Pixels) as CFData) else {
            return nil
        }
        let colorSpace = CGColorSpace(name: CGColorSpace.sRGB) ?? CGColorSpaceCreateDeviceRGB()
        let bitmapInfo = CGBitmapInfo(rawValue: CGImageAlphaInfo.premultipliedLast.rawValue)
        return CGImage(
            width: image.width,
            height: image.height,
            bitsPerComponent: 8,
            bitsPerPixel: 32,
            bytesPerRow: image.width * 4,
            space: colorSpace,
            bitmapInfo: bitmapInfo,
            provider: provider,
            decode: nil,
            shouldInterpolate: true,
            intent: .defaultIntent
        )
    }

    private struct Key: Hashable {
        let signature: String
        let width: Int
        let height: Int
    }

    private func touch(_ key: Key) {
        guard let index = lruOrder.firstIndex(of: key) else { return }
        lruOrder.remove(at: index)
        lruOrder.append(key)
    }

    private func store(_ key: Key, _ image: CGImage) {
        if cache[key] == nil {
            lruOrder.append(key)
        } else {
            touch(key)
        }
        cache[key] = image
        while lruOrder.count > cacheLimit {
            let evicted = lruOrder.removeFirst()
            cache.removeValue(forKey: evicted)
        }
    }
}

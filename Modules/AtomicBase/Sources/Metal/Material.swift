//
//  Material.swift
//  AtomicBase
//
//  Created by Artem Shuba on 25/11/2025.
//

import Foundation

/// How an authored color value is encoded, so the renderer can convert it to the linear space it
/// shades in.
public enum ColorEncoding: String, Sendable, Hashable, Codable {
    /// Already linear; used as-is (clamped to non-negative).
    case linear
    /// sRGB-gamma encoded (the usual UI/asset authoring space); decoded to linear before shading.
    case sRGB

    /// Decodes a single channel from this encoding to linear.
    public func decodeToLinear(_ value: Float) -> Float {
        switch self {
        case .linear:
            return max(0, value)
        case .sRGB:
            let clamped = max(0, min(1, value))
            if clamped <= 0.04045 {
                return clamped / 12.92
            }
            return pow((clamped + 0.055) / 1.055, 2.4)
        }
    }

    /// Decodes an RGB color from this encoding to linear, channel by channel.
    public func decodeToLinear(_ color: Vector3) -> Vector3 {
        Vector3(
            decodeToLinear(color.x),
            decodeToLinear(color.y),
            decodeToLinear(color.z)
        )
    }
}

/// Shared PBR-ish surface parameters used by the material types. Values are sanitized on assignment
/// (roughness clamped to `minimumRoughness...1`, metallic/specular to valid ranges). Exposes a
/// legacy `shininess` view mapped to/from `roughness`.
public struct SurfaceProperties: Sendable, Equatable {
    /// Lower bound for roughness; avoids an infinitely sharp (and aliasing) specular highlight.
    public static let minimumRoughness: Float = 0.04
    public static let maximumShininess: Float = 512

    public var baseColor: Vector3
    public var colorEncoding: ColorEncoding
    public var roughness: Float {
        didSet { roughness = Self.sanitizeRoughness(roughness) }
    }
    public var metallic: Float {
        didSet { metallic = Self.saturate(metallic) }
    }
    public var specularStrength: Float {
        didSet { specularStrength = max(0, specularStrength) }
    }
    public var emissionColor: Vector3
    public var emissionStrength: Float {
        didSet { emissionStrength = Self.nonNegative(emissionStrength) }
    }
    public var clearcoat: Float {
        didSet { clearcoat = Self.saturate(clearcoat) }
    }
    public var clearcoatRoughness: Float {
        didSet { clearcoatRoughness = Self.sanitizeRoughness(clearcoatRoughness) }
    }
    public var sheen: Float {
        didSet { sheen = Self.saturate(sheen) }
    }
    public var sheenTint: Vector3
    public var sheenRoughness: Float {
        didSet { sheenRoughness = Self.sanitizeRoughness(sheenRoughness) }
    }
    public var anisotropy: Float {
        didSet { anisotropy = Self.saturate(anisotropy) }
    }
    public var anisotropyRotation: Float
    public var transmission: Float {
        didSet { transmission = Self.saturate(transmission) }
    }
    public var ior: Float {
        didSet { ior = max(1, ior) }
    }
    public var thickness: Float {
        didSet { thickness = Self.nonNegative(thickness) }
    }
    public var attenuationColor: Vector3
    public var attenuationDistance: Float {
        didSet { attenuationDistance = Self.nonNegative(attenuationDistance) }
    }
    public var subsurface: Float {
        didSet { subsurface = Self.saturate(subsurface) }
    }
    public var subsurfaceColor: Vector3
    public var subsurfaceRadius: Float {
        didSet { subsurfaceRadius = Self.nonNegative(subsurfaceRadius) }
    }

    public var shininess: Float {
        Self.shininess(fromRoughness: roughness)
    }

    public init(
        baseColor: Vector3 = Vector3(1, 1, 1),
        colorEncoding: ColorEncoding = .sRGB,
        roughness: Float = 0.5,
        metallic: Float = 0,
        specularStrength: Float = 0.5,
        emissionColor: Vector3 = Vector3(0, 0, 0),
        emissionStrength: Float = 0,
        clearcoat: Float = 0,
        clearcoatRoughness: Float = 0.1,
        sheen: Float = 0,
        sheenTint: Vector3 = Vector3(1, 1, 1),
        sheenRoughness: Float = 0.5,
        anisotropy: Float = 0,
        anisotropyRotation: Float = 0,
        transmission: Float = 0,
        ior: Float = 1.5,
        thickness: Float = 0,
        attenuationColor: Vector3 = Vector3(1, 1, 1),
        attenuationDistance: Float = .infinity,
        subsurface: Float = 0,
        subsurfaceColor: Vector3? = nil,
        subsurfaceRadius: Float = 0
    ) {
        self.baseColor = baseColor
        self.colorEncoding = colorEncoding
        self.roughness = Self.sanitizeRoughness(roughness)
        self.metallic = Self.saturate(metallic)
        self.specularStrength = max(0, specularStrength)
        self.emissionColor = emissionColor
        self.emissionStrength = Self.nonNegative(emissionStrength)
        self.clearcoat = Self.saturate(clearcoat)
        self.clearcoatRoughness = Self.sanitizeRoughness(clearcoatRoughness)
        self.sheen = Self.saturate(sheen)
        self.sheenTint = sheenTint
        self.sheenRoughness = Self.sanitizeRoughness(sheenRoughness)
        self.anisotropy = Self.saturate(anisotropy)
        self.anisotropyRotation = anisotropyRotation
        self.transmission = Self.saturate(transmission)
        self.ior = max(1, ior)
        self.thickness = Self.nonNegative(thickness)
        self.attenuationColor = attenuationColor
        self.attenuationDistance = Self.nonNegative(attenuationDistance)
        self.subsurface = Self.saturate(subsurface)
        self.subsurfaceColor = subsurfaceColor ?? baseColor
        self.subsurfaceRadius = Self.nonNegative(subsurfaceRadius)
    }

    public init(
        color: Vector3 = Vector3(1, 1, 1),
        colorEncoding: ColorEncoding = .sRGB,
        specularStrength: Float = 0.5,
        shininess: Float = 32,
        roughness: Float? = nil,
        metallic: Float = 0,
        emissionColor: Vector3 = Vector3(0, 0, 0),
        emissionStrength: Float = 0,
        clearcoat: Float = 0,
        clearcoatRoughness: Float = 0.1,
        sheen: Float = 0,
        sheenTint: Vector3 = Vector3(1, 1, 1),
        sheenRoughness: Float = 0.5,
        anisotropy: Float = 0,
        anisotropyRotation: Float = 0,
        transmission: Float = 0,
        ior: Float = 1.5,
        thickness: Float = 0,
        attenuationColor: Vector3 = Vector3(1, 1, 1),
        attenuationDistance: Float = .infinity,
        subsurface: Float = 0,
        subsurfaceColor: Vector3? = nil,
        subsurfaceRadius: Float = 0
    ) {
        self.init(
            baseColor: color,
            colorEncoding: colorEncoding,
            roughness: roughness ?? Self.roughness(fromShininess: shininess),
            metallic: metallic,
            specularStrength: specularStrength,
            emissionColor: emissionColor,
            emissionStrength: emissionStrength,
            clearcoat: clearcoat,
            clearcoatRoughness: clearcoatRoughness,
            sheen: sheen,
            sheenTint: sheenTint,
            sheenRoughness: sheenRoughness,
            anisotropy: anisotropy,
            anisotropyRotation: anisotropyRotation,
            transmission: transmission,
            ior: ior,
            thickness: thickness,
            attenuationColor: attenuationColor,
            attenuationDistance: attenuationDistance,
            subsurface: subsurface,
            subsurfaceColor: subsurfaceColor,
            subsurfaceRadius: subsurfaceRadius
        )
    }

    public static func roughness(fromShininess shininess: Float) -> Float {
        let safeShininess = max(1, min(maximumShininess, shininess))
        return sanitizeRoughness(sqrt(2 / (safeShininess + 2)))
    }

    public static func shininess(fromRoughness roughness: Float) -> Float {
        let safeRoughness = sanitizeRoughness(roughness)
        return max(1, min(maximumShininess, (2 / (safeRoughness * safeRoughness)) - 2))
    }

    private static func sanitizeRoughness(_ value: Float) -> Float {
        max(minimumRoughness, min(1, value))
    }

    private static func saturate(_ value: Float) -> Float {
        max(0, min(1, value))
    }

    private static func nonNegative(_ value: Float) -> Float {
        max(0, value)
    }
}

/// Which triangle faces the rasterizer discards.
public enum MaterialCullMode: String, Sendable, Equatable, Codable {
    /// Draw both faces (two-sided).
    case none
    /// Cull front faces.
    case front
    /// Cull back faces (the default).
    case back
}

/// A surface appearance assignable to a ``MeshComponent``. Concrete kinds (``BasicMaterial``,
/// ``TextureMaterial``, ``GridMaterial``, ``PortalBackdropMaterial``) are matched by the renderer's
/// material binder.
public protocol Material {
    /// Face culling mode; defaults to ``MaterialCullMode/back``.
    var cullMode: MaterialCullMode { get }
}

public extension Material {
    var cullMode: MaterialCullMode { .back }
}

extension Material {
    var rasterTransmission: Float {
        switch self {
        case let material as BasicMaterial:
            return material.surface.transmission
        case let material as TextureMaterial:
            return material.surface.transmission
        case let material as GridMaterial:
            return material.surface.transmission
        default:
            return 0
        }
    }
}

/// An untextured material: a solid base color shaded with the ``surface`` PBR parameters. The
/// color/roughness/metallic/etc. accessors are conveniences that forward to ``surface``.
public class BasicMaterial: Material {
    public var surface: SurfaceProperties
    /// When `true`, the surface emits its own color and ignores scene lighting.
    public var isEmissive: Bool
    /// When `false`, the surface is drawn unlit (base color only).
    public var lightingEnabled: Bool
    /// When `true`, multiplies in the mesh's per-vertex colors.
    public var usesVertexColor: Bool
    public var cullMode: MaterialCullMode

    public var color: Vector3 {
        get { surface.baseColor }
        set { surface.baseColor = newValue }
    }

    public var colorEncoding: ColorEncoding {
        get { surface.colorEncoding }
        set { surface.colorEncoding = newValue }
    }

    public var roughness: Float {
        get { surface.roughness }
        set { surface.roughness = newValue }
    }

    public var metallic: Float {
        get { surface.metallic }
        set { surface.metallic = newValue }
    }

    public var specularStrength: Float {
        get { surface.specularStrength }
        set { surface.specularStrength = newValue }
    }

    public var emissionColor: Vector3 {
        get { surface.emissionColor }
        set { surface.emissionColor = newValue }
    }

    public var emissionStrength: Float {
        get { surface.emissionStrength }
        set { surface.emissionStrength = newValue }
    }

    public var clearcoat: Float {
        get { surface.clearcoat }
        set { surface.clearcoat = newValue }
    }

    public var clearcoatRoughness: Float {
        get { surface.clearcoatRoughness }
        set { surface.clearcoatRoughness = newValue }
    }

    public var sheen: Float {
        get { surface.sheen }
        set { surface.sheen = newValue }
    }

    public var sheenTint: Vector3 {
        get { surface.sheenTint }
        set { surface.sheenTint = newValue }
    }

    public var sheenRoughness: Float {
        get { surface.sheenRoughness }
        set { surface.sheenRoughness = newValue }
    }

    public var anisotropy: Float {
        get { surface.anisotropy }
        set { surface.anisotropy = newValue }
    }

    public var anisotropyRotation: Float {
        get { surface.anisotropyRotation }
        set { surface.anisotropyRotation = newValue }
    }

    public var transmission: Float {
        get { surface.transmission }
        set { surface.transmission = newValue }
    }

    public var ior: Float {
        get { surface.ior }
        set { surface.ior = newValue }
    }

    public var thickness: Float {
        get { surface.thickness }
        set { surface.thickness = newValue }
    }

    public var attenuationColor: Vector3 {
        get { surface.attenuationColor }
        set { surface.attenuationColor = newValue }
    }

    public var attenuationDistance: Float {
        get { surface.attenuationDistance }
        set { surface.attenuationDistance = newValue }
    }

    public var subsurface: Float {
        get { surface.subsurface }
        set { surface.subsurface = newValue }
    }

    public var subsurfaceColor: Vector3 {
        get { surface.subsurfaceColor }
        set { surface.subsurfaceColor = newValue }
    }

    public var subsurfaceRadius: Float {
        get { surface.subsurfaceRadius }
        set { surface.subsurfaceRadius = newValue }
    }

    public var shininess: Float {
        get { surface.shininess }
        set { surface.roughness = SurfaceProperties.roughness(fromShininess: newValue) }
    }

    public init(
        color: Vector3 = Vector3(1, 1, 1),
        colorEncoding: ColorEncoding = .sRGB,
        isEmissive: Bool = false,
        lightingEnabled: Bool = true,
        usesVertexColor: Bool = false,
        specularStrength: Float = 0.5,
        shininess: Float = 32,
        roughness: Float? = nil,
        metallic: Float = 0,
        emissionColor: Vector3 = Vector3(0, 0, 0),
        emissionStrength: Float = 0,
        clearcoat: Float = 0,
        clearcoatRoughness: Float = 0.1,
        sheen: Float = 0,
        sheenTint: Vector3 = Vector3(1, 1, 1),
        sheenRoughness: Float = 0.5,
        anisotropy: Float = 0,
        anisotropyRotation: Float = 0,
        transmission: Float = 0,
        ior: Float = 1.5,
        thickness: Float = 0,
        attenuationColor: Vector3 = Vector3(1, 1, 1),
        attenuationDistance: Float = .infinity,
        subsurface: Float = 0,
        subsurfaceColor: Vector3? = nil,
        subsurfaceRadius: Float = 0,
        cullMode: MaterialCullMode = .back,
        surface: SurfaceProperties? = nil
    ) {
        self.surface = surface ?? SurfaceProperties(
            color: color,
            colorEncoding: colorEncoding,
            specularStrength: specularStrength,
            shininess: shininess,
            roughness: roughness,
            metallic: metallic,
            emissionColor: emissionColor,
            emissionStrength: emissionStrength,
            clearcoat: clearcoat,
            clearcoatRoughness: clearcoatRoughness,
            sheen: sheen,
            sheenTint: sheenTint,
            sheenRoughness: sheenRoughness,
            anisotropy: anisotropy,
            anisotropyRotation: anisotropyRotation,
            transmission: transmission,
            ior: ior,
            thickness: thickness,
            attenuationColor: attenuationColor,
            attenuationDistance: attenuationDistance,
            subsurface: subsurface,
            subsurfaceColor: subsurfaceColor,
            subsurfaceRadius: subsurfaceRadius
        )
        self.isEmissive = isEmissive
        self.lightingEnabled = lightingEnabled
        self.usesVertexColor = usesVertexColor
        self.cullMode = cullMode
    }
}

/// Procedural grid parameters for a material-owned ground/floor surface.
///
/// Unlike the renderer viewport grid overlay, this grid is evaluated in the forward material
/// shader and writes the same depth as the base surface. Use it when the grid must be physically
/// occluded by scene geometry and must not z-fight with a separate coplanar line mesh.
public struct MaterialGridSettings: Sendable, Equatable {
    public var isEnabled: Bool
    public var spacing: Float
    public var majorLineEvery: Int
    public var minorColor: Vector3
    public var minorAlpha: Float
    public var majorColor: Vector3
    public var majorAlpha: Float
    public var xAxisColor: Vector3
    public var zAxisColor: Vector3
    public var axisAlpha: Float
    public var minorLineWidthPixels: Float
    public var majorLineWidthPixels: Float
    public var axisLineWidthPixels: Float
    public var fadeStartDistance: Float
    public var fadeEndDistance: Float
    public var colorEncoding: ColorEncoding

    public init(
        isEnabled: Bool = true,
        spacing: Float = 1,
        majorLineEvery: Int = 4,
        minorColor: Vector3 = Vector3(0, 0, 0),
        minorAlpha: Float = 0.12,
        majorColor: Vector3 = Vector3(0, 0, 0),
        majorAlpha: Float = 0.35,
        xAxisColor: Vector3 = Vector3(0.95, 0.22, 0.22),
        zAxisColor: Vector3 = Vector3(0.2, 0.42, 1.0),
        axisAlpha: Float = 0.45,
        minorLineWidthPixels: Float = 0.8,
        majorLineWidthPixels: Float = 1.25,
        axisLineWidthPixels: Float = 1.4,
        fadeStartDistance: Float = 0,
        fadeEndDistance: Float = 0,
        colorEncoding: ColorEncoding = .sRGB
    ) {
        let sanitizedSpacing = max(spacing, 0.001)
        self.isEnabled = isEnabled
        self.spacing = sanitizedSpacing
        self.majorLineEvery = max(majorLineEvery, 1)
        self.minorColor = minorColor
        self.minorAlpha = max(0, min(minorAlpha, 1))
        self.majorColor = majorColor
        self.majorAlpha = max(0, min(majorAlpha, 1))
        self.xAxisColor = xAxisColor
        self.zAxisColor = zAxisColor
        self.axisAlpha = max(0, min(axisAlpha, 1))
        self.minorLineWidthPixels = max(0, minorLineWidthPixels)
        self.majorLineWidthPixels = max(0, majorLineWidthPixels)
        self.axisLineWidthPixels = max(0, axisLineWidthPixels)
        let sanitizedFadeStart = max(0, fadeStartDistance)
        let sanitizedFadeEnd = max(0, fadeEndDistance)
        if sanitizedFadeEnd > sanitizedFadeStart {
            self.fadeStartDistance = sanitizedFadeStart
            self.fadeEndDistance = sanitizedFadeEnd
        } else {
            self.fadeStartDistance = 0
            self.fadeEndDistance = 0
        }
        self.colorEncoding = colorEncoding
    }
}

/// Lit material that blends a derivative-antialiased XZ grid over a PBR base color.
///
/// This is intended for editor/planner ground planes and other real scene surfaces that should
/// own depth. Pure helper grids that should hover independently belong in renderer overlays.
public class GridMaterial: Material {
    public var surface: SurfaceProperties
    public var grid: MaterialGridSettings
    public var lightingEnabled: Bool
    public var cullMode: MaterialCullMode

    public var color: Vector3 {
        get { surface.baseColor }
        set { surface.baseColor = newValue }
    }

    public var colorEncoding: ColorEncoding {
        get { surface.colorEncoding }
        set { surface.colorEncoding = newValue }
    }

    public var roughness: Float {
        get { surface.roughness }
        set { surface.roughness = newValue }
    }

    public var metallic: Float {
        get { surface.metallic }
        set { surface.metallic = newValue }
    }

    public var specularStrength: Float {
        get { surface.specularStrength }
        set { surface.specularStrength = newValue }
    }

    public init(
        color: Vector3 = Vector3(1, 1, 1),
        colorEncoding: ColorEncoding = .sRGB,
        grid: MaterialGridSettings = MaterialGridSettings(),
        lightingEnabled: Bool = true,
        specularStrength: Float = 0.5,
        roughness: Float = 0.8,
        metallic: Float = 0,
        cullMode: MaterialCullMode = .back,
        surface: SurfaceProperties? = nil
    ) {
        self.surface = surface ?? SurfaceProperties(
            baseColor: color,
            colorEncoding: colorEncoding,
            roughness: roughness,
            metallic: metallic,
            specularStrength: specularStrength
        )
        self.grid = grid
        self.lightingEnabled = lightingEnabled
        self.cullMode = cullMode
    }
}

/// How a ``PortalBackdropMaterial`` maps view rays to its backdrop texture layers.
public enum PortalBackdropProjection: String, Sendable, Equatable, Codable {
    /// Project from the camera/view direction instead of ordinary mesh-local UVs.
    case cameraDirection

    var shaderValue: Float {
        switch self {
        case .cameraDirection: return 0
        }
    }
}

/// Depth behavior for portal backdrop surfaces.
public enum PortalBackdropDepthBehavior: String, Sendable, Equatable, Codable {
    /// The surface acts as a portal mask: it is depth-tested as submitted geometry, but shaded as
    /// distant backdrop instead of as a nearby physical wall.
    case portal

    var shaderValue: Float {
        switch self {
        case .portal: return 0
        }
    }
}

/// One animated texture layer in a ``PortalBackdropMaterial``.
///
/// The renderer applies `uvTransform` to camera-direction backdrop coordinates, then adds
/// `scrollVelocity * time` in the shader. Hosts should mutate these parameters when authored values
/// change, not replace the material every frame to animate the backdrop.
public struct PortalBackdropLayer: Sendable, Equatable {
    /// Optional texture sampled by this layer. A missing or unloadable texture leaves the fallback
    /// backdrop color visible for this layer.
    public var texture: TextureReference?
    /// Per-second UV scroll in backdrop-projection space.
    public var scrollVelocity: Vector2
    /// Layer opacity, clamped to `0...1`.
    public var opacity: Float {
        didSet { opacity = Self.saturate(opacity) }
    }
    /// Layer tiling and offset applied before animation.
    public var uvTransform: MaterialUVTransform

    public init(
        texture: TextureReference? = nil,
        scrollVelocity: Vector2 = .zero,
        opacity: Float = 1,
        uvTransform: MaterialUVTransform = MaterialUVTransform()
    ) {
        self.texture = texture
        self.scrollVelocity = scrollVelocity
        self.opacity = Self.saturate(opacity)
        self.uvTransform = uvTransform
    }

    private static func saturate(_ value: Float) -> Float {
        max(0, min(1, value))
    }
}

/// Unlit portal-style backdrop material for surfaces that should reveal animated distant imagery rather
/// than render as ordinary near-world textured polygons.
///
/// The realtime raster renderer supports up to two animated layers evaluated on the GPU from
/// camera-direction backdrop coordinates. Non-raster preview backends currently use ``fallbackColor`` as
/// a stable unlit fallback so unsupported portal backdrop sampling never produces holes or black output.
public class PortalBackdropMaterial: Material {
    /// Maximum layer count evaluated by the realtime shader.
    public static let maximumLayerCount = 2

    /// Animated backdrop layers. Assigning more than ``maximumLayerCount`` layers keeps the first two.
    public var layers: [PortalBackdropLayer] {
        didSet { layers = Self.sanitizeLayers(layers) }
    }
    public var projection: PortalBackdropProjection
    public var depthBehavior: PortalBackdropDepthBehavior
    /// Solid color used when a layer is missing and by preview backends without portal backdrop
    /// sampling. Authored in ``colorEncoding``.
    public var fallbackColor: Vector3
    public var colorEncoding: ColorEncoding
    /// Portal backdrops are two-sided by default because hosts often submit portal boundary faces whose
    /// winding is inherited from source geometry.
    public var cullMode: MaterialCullMode

    public init(
        layers: [PortalBackdropLayer] = [],
        projection: PortalBackdropProjection = .cameraDirection,
        depthBehavior: PortalBackdropDepthBehavior = .portal,
        fallbackColor: Vector3 = Vector3(0.07, 0.08, 0.11),
        colorEncoding: ColorEncoding = .sRGB,
        cullMode: MaterialCullMode = .none
    ) {
        self.layers = Self.sanitizeLayers(layers)
        self.projection = projection
        self.depthBehavior = depthBehavior
        self.fallbackColor = fallbackColor
        self.colorEncoding = colorEncoding
        self.cullMode = cullMode
    }

    private static func sanitizeLayers(_ layers: [PortalBackdropLayer]) -> [PortalBackdropLayer] {
        Array(layers.prefix(maximumLayerCount))
    }
}

/// CPU-side pixel format for a renderer-neutral ``TextureAsset``.
public enum TextureAssetPixelFormat: String, Sendable, Hashable, Codable {
    /// Four 8-bit channels in RGBA byte order.
    case rgba8Unorm

    public var bytesPerPixel: Int {
        switch self {
        case .rgba8Unorm:
            return 4
        }
    }
}

/// Renderer-neutral texture pixels that can be generated in memory by host apps.
///
/// `id` is the stable texture identity and `revision` is the content/version component used by
/// renderer caches. When regenerating pixels for the same logical texture, keep `id` stable and bump
/// `revision`; this lets the renderer replace stale GPU/atlas resources without hashing the full
/// pixel payload.
public struct TextureAsset: Sendable {
    /// Stable logical texture identity. Keep this unchanged when regenerating the same texture.
    public var id: UUID
    /// Content version used by renderer caches.
    ///
    /// - Important: Bump this value whenever `bytes` changes for the same `id`; generated texture
    ///   equality intentionally does not hash the full pixel payload.
    public var revision: UInt64
    public var width: Int
    public var height: Int
    public var pixelFormat: TextureAssetPixelFormat
    public var bytesPerRow: Int
    public var bytes: [UInt8]

    public init(
        id: UUID = UUID(),
        revision: UInt64 = 0,
        width: Int,
        height: Int,
        pixelFormat: TextureAssetPixelFormat = .rgba8Unorm,
        bytes: [UInt8],
        bytesPerRow: Int? = nil
    ) {
        self.id = id
        self.revision = revision
        self.width = width
        self.height = height
        self.pixelFormat = pixelFormat
        self.bytesPerRow = bytesPerRow ?? max(0, width) * pixelFormat.bytesPerPixel
        self.bytes = bytes
    }

    public static func rgba8Unorm(
        id: UUID = UUID(),
        revision: UInt64 = 0,
        width: Int,
        height: Int,
        bytes: [UInt8],
        bytesPerRow: Int? = nil
    ) -> TextureAsset {
        TextureAsset(
            id: id,
            revision: revision,
            width: width,
            height: height,
            pixelFormat: .rgba8Unorm,
            bytes: bytes,
            bytesPerRow: bytesPerRow
        )
    }

    public var minimumBytesPerRow: Int {
        max(0, width) * pixelFormat.bytesPerPixel
    }

    public var requiredByteCount: Int {
        guard width > 0, height > 0, bytesPerRow >= minimumBytesPerRow else { return 0 }
        return bytesPerRow * height
    }

    public var hasValidStorage: Bool {
        width > 0
            && height > 0
            && bytesPerRow >= minimumBytesPerRow
            && bytes.count >= requiredByteCount
    }

    /// Returns a tightly packed byte buffer, copying rows only when `bytesPerRow` contains padding.
    public func makeTightlyPackedBytes() -> [UInt8]? {
        guard hasValidStorage else { return nil }
        let compactBytesPerRow = minimumBytesPerRow
        let compactByteCount = compactBytesPerRow * height
        if bytesPerRow == compactBytesPerRow {
            return Array(bytes.prefix(compactByteCount))
        }

        var compact = [UInt8](repeating: 0, count: compactByteCount)
        for row in 0..<height {
            let sourceStart = row * bytesPerRow
            let destinationStart = row * compactBytesPerRow
            compact[destinationStart..<(destinationStart + compactBytesPerRow)] =
                bytes[sourceStart..<(sourceStart + compactBytesPerRow)]
        }
        return compact
    }
}

/// Texture input with explicit color-space intent.
///
/// Base-color/diffuse maps should normally use `.sRGB`; data maps such as normal, roughness,
/// metallic, ambient occlusion, packed ORM, and displacement/height must use `.linear` so the
/// renderer does not apply hardware sRGB decoding to non-color data.
public struct TextureReference: Hashable, Sendable {
    public enum Source: Sendable {
        /// Texture loaded from an image file URL.
        case file(URL)
        /// Texture supplied as in-memory pixels by a host app or procedural generator.
        case generated(TextureAsset)
    }

    public var source: Source {
        didSet { updateIdentity() }
    }
    public var colorEncoding: ColorEncoding {
        didSet { updateIdentity() }
    }

    /// Precomputed cheap identity for Set/dictionary use. Hashing and equality read these instead of
    /// rebuilding and retaining a `Source`-derived key (and comparing `URL`s) on every comparison —
    /// this type is collected into a `Set` for every visible mesh on the per-frame render hot path.
    /// Recomputed only when `source` or `colorEncoding` changes.
    private var cachedHash = 0
    private var comparisonKey = ""

    /// Compatibility accessor for file-backed references. Assigning replaces the source with `.file`.
    public var url: URL {
        get {
            switch source {
            case .file(let url):
                return url
            case .generated(let asset):
                return Self.generatedURL(for: asset)
            }
        }
        set {
            source = .file(newValue)
        }
    }

    public var fileURL: URL? {
        guard case .file(let url) = source else { return nil }
        return url
    }

    public var textureAsset: TextureAsset? {
        guard case .generated(let asset) = source else { return nil }
        return asset
    }

    public init(url: URL, colorEncoding: ColorEncoding = .sRGB) {
        self.source = .file(url)
        self.colorEncoding = colorEncoding
        updateIdentity()
    }

    public init(source: Source, colorEncoding: ColorEncoding = .sRGB) {
        self.source = source
        self.colorEncoding = colorEncoding
        updateIdentity()
    }

    public static func file(_ url: URL, colorEncoding: ColorEncoding = .sRGB) -> TextureReference {
        TextureReference(url: url, colorEncoding: colorEncoding)
    }

    /// Creates a reference to an in-memory generated texture.
    ///
    /// - Important: Renderer caches identify generated textures by ``TextureAsset/id`` plus
    ///   ``TextureAsset/revision`` and metadata, not by hashing `bytes`. Keep `id` stable for the
    ///   same logical texture and bump `revision` whenever regenerated pixels should replace cached
    ///   GPU, atlas, or CPU sampler resources.
    public static func generated(_ asset: TextureAsset, colorEncoding: ColorEncoding = .sRGB) -> TextureReference {
        TextureReference(source: .generated(asset), colorEncoding: colorEncoding)
    }

    public static func == (lhs: TextureReference, rhs: TextureReference) -> Bool {
        lhs.cachedHash == rhs.cachedHash
            && lhs.colorEncoding == rhs.colorEncoding
            && lhs.comparisonKey == rhs.comparisonKey
    }

    public func hash(into hasher: inout Hasher) {
        hasher.combine(cachedHash)
    }

    /// Rebuilds the precomputed `comparisonKey` + `cachedHash` from the current source and color
    /// encoding. Generated textures are identified by id + revision + metadata (not pixel bytes),
    /// matching the renderer cache contract; file textures by their URL string.
    private mutating func updateIdentity() {
        switch source {
        case .file(let url):
            comparisonKey = "f:" + url.absoluteString
        case .generated(let asset):
            comparisonKey = "g:\(asset.id.uuidString):\(asset.revision):\(asset.width)x\(asset.height):\(asset.pixelFormat):\(asset.bytesPerRow)"
        }
        var hasher = Hasher()
        hasher.combine(comparisonKey)
        hasher.combine(colorEncoding)
        cachedHash = hasher.finalize()
    }

    private static func generatedURL(for asset: TextureAsset) -> URL {
        URL(string: "atomic-generated-texture://\(asset.id.uuidString)/\(asset.revision)")!
    }
}

/// A per-material UV remap applied to texture lookups: `uv * scale + offset` (tiling and offset).
public struct MaterialUVTransform: Sendable, Equatable {
    public var offset: Vector2
    public var scale: Vector2

    public init(
        offset: Vector2 = .zero,
        scale: Vector2 = Vector2(1, 1)
    ) {
        self.offset = offset
        self.scale = scale
    }
}

/// Scalar multipliers applied on top of a ``TextureMaterial``'s sampled data maps (roughness,
/// metallic, AO), plus the shader-only displacement height scale.
public struct MaterialTextureFactors: Sendable, Equatable {
    public var roughness: Float {
        didSet { roughness = max(0, roughness) }
    }
    public var metallic: Float {
        didSet { metallic = max(0, metallic) }
    }
    public var ambientOcclusionStrength: Float {
        didSet { ambientOcclusionStrength = max(0, min(1, ambientOcclusionStrength)) }
    }
    /// World-ish parallax height scale used by shader-only displacement.
    ///
    /// This does not alter mesh silhouettes, shadow casters, picking, or ray-tracing geometry; it
    /// only offsets texture lookup and derives a fallback bump normal in the realtime raster path.
    public var displacementScale: Float {
        didSet { displacementScale = max(0, displacementScale) }
    }

    public init(
        roughness: Float = 1,
        metallic: Float = 1,
        ambientOcclusionStrength: Float = 1,
        displacementScale: Float = 0.03
    ) {
        self.roughness = max(0, roughness)
        self.metallic = max(0, metallic)
        self.ambientOcclusionStrength = max(0, min(1, ambientOcclusionStrength))
        self.displacementScale = max(0, displacementScale)
    }
}

struct MaterialUniforms {
    var color: SIMD4<Float>
    var flags: SIMD4<Float> // x=hasDiffuse, y=hasSpecular, z=hasNormal, w=lightingEnabled
    var extra: SIMD4<Float> // x=isEmissive, y=usesVertexColor, z=hasRoughness, w=hasMetallic
    var surface: SIMD4<Float> // x=roughness, y=metallic, z=specularStrength, w=shininess
    var emission: SIMD4<Float> // rgb=linear emission color, w=strength
    var clearcoat: SIMD4<Float> // x=amount, y=roughness, zw=reserved
    var sheen: SIMD4<Float> // rgb=linear tint, w=amount
    var anisotropy: SIMD4<Float> // x=amount, y=rotation radians, z=sheen roughness, w=reserved
    var subsurface: SIMD4<Float> // rgb=linear scattering color, w=amount
    var transmissionOptions: SIMD4<Float> // x=ior, y=thickness, z=attenuation distance, w=reserved
    var attenuation: SIMD4<Float> // rgb=linear attenuation color, w=reserved
    var textureOptions: SIMD4<Float> // x=hasAmbientOcclusion, y=hasORM, z=hasDisplacement, w=transmission
    var uvTransform: SIMD4<Float> // xy=offset, zw=scale
    var textureFactors: SIMD4<Float> // x=roughness, y=metallic, z=aoStrength, w=displacementScale
    var procedural: SIMD4<Float> // x=grid enabled, y=spacing, z=major interval, w=reserved
    var gridMinorColorAlpha: SIMD4<Float>
    var gridMajorColorAlpha: SIMD4<Float>
    var gridXAxisColorAlpha: SIMD4<Float>
    var gridZAxisColorAlpha: SIMD4<Float>
    var gridLineOptions: SIMD4<Float> // x=minor px, y=major px, z=axis px, w=reserved
    var gridFade: SIMD4<Float> // x=start distance, y=end distance, zw=reserved
    var backdropOptions: SIMD4<Float> // x=enabled, y=projection, z=depth behavior, w=layer count
    var backdropLayer0Transform: SIMD4<Float> // xy=offset, zw=scale
    var backdropLayer0ScrollOpacity: SIMD4<Float> // xy=scroll velocity, z=opacity, w=has texture
    var backdropLayer1Transform: SIMD4<Float> // xy=offset, zw=scale
    var backdropLayer1ScrollOpacity: SIMD4<Float> // xy=scroll velocity, z=opacity, w=has texture
    var emissionTextureOptions: SIMD4<Float> // x=has emission texture, yzw=reserved

    static func surface(
        color: Vector3 = Vector3(1, 1, 1),
        colorEncoding: ColorEncoding = .sRGB,
        roughness: Float? = nil,
        metallic: Float = 0,
        hasDiffuseTexture: Bool = false,
        hasSpecularTexture: Bool = false,
        hasNormalTexture: Bool = false,
        hasRoughnessTexture: Bool = false,
        hasMetallicTexture: Bool = false,
        hasAmbientOcclusionTexture: Bool = false,
        hasOcclusionRoughnessMetallicTexture: Bool = false,
        hasDisplacementTexture: Bool = false,
        hasEmissionTexture: Bool = false,
        uvTransform: MaterialUVTransform = MaterialUVTransform(),
        textureFactors: MaterialTextureFactors = MaterialTextureFactors(),
        lightingEnabled: Bool = true,
        isEmissive: Bool = false,
        usesVertexColor: Bool = false,
        specularStrength: Float = 0.5,
        shininess: Float? = nil,
        emissionColor: Vector3 = Vector3(0, 0, 0),
        emissionStrength: Float = 0,
        clearcoat: Float = 0,
        clearcoatRoughness: Float = 0.1,
        sheen: Float = 0,
        sheenTint: Vector3 = Vector3(1, 1, 1),
        sheenRoughness: Float = 0.5,
        anisotropy: Float = 0,
        anisotropyRotation: Float = 0,
        transmission: Float = 0,
        ior: Float = 1.5,
        thickness: Float = 0,
        attenuationColor: Vector3 = Vector3(1, 1, 1),
        attenuationDistance: Float = .infinity,
        subsurface: Float = 0,
        subsurfaceColor: Vector3? = nil,
        grid: MaterialGridSettings? = nil
    ) -> MaterialUniforms {
        let linearColor = colorEncoding.decodeToLinear(color)
        let linearEmissionColor = colorEncoding.decodeToLinear(emissionColor)
        let linearSheenTint = colorEncoding.decodeToLinear(sheenTint)
        let linearAttenuationColor = colorEncoding.decodeToLinear(attenuationColor)
        let linearSubsurfaceColor = subsurfaceColor.map { colorEncoding.decodeToLinear($0) } ?? linearColor
        let resolvedRoughness = roughness ?? shininess.map(SurfaceProperties.roughness(fromShininess:)) ?? 0.5
        let safeRoughness = max(SurfaceProperties.minimumRoughness, min(1, resolvedRoughness))
        let derivedShininess = shininess ?? SurfaceProperties.shininess(fromRoughness: safeRoughness)
        let safeIOR = ior.isFinite ? max(1, ior) : 1.5
        let safeThickness = thickness.isFinite ? max(0, thickness) : 0
        let safeAttenuationDistance = attenuationDistance.isNaN ? Float.infinity : max(0, attenuationDistance)
        let resolvedGrid = grid ?? MaterialGridSettings(isEnabled: false)
        let gridEncoding = resolvedGrid.colorEncoding
        let minorGridColor = gridEncoding.decodeToLinear(resolvedGrid.minorColor)
        let majorGridColor = gridEncoding.decodeToLinear(resolvedGrid.majorColor)
        let xAxisGridColor = gridEncoding.decodeToLinear(resolvedGrid.xAxisColor)
        let zAxisGridColor = gridEncoding.decodeToLinear(resolvedGrid.zAxisColor)
        return MaterialUniforms(
            color: SIMD4<Float>(linearColor.x, linearColor.y, linearColor.z, 1.0),
            flags: SIMD4<Float>(
                hasDiffuseTexture ? 1.0 : 0.0,
                hasSpecularTexture ? 1.0 : 0.0,
                hasNormalTexture ? 1.0 : 0.0,
                lightingEnabled ? 1.0 : 0.0
            ),
            extra: SIMD4<Float>(
                isEmissive ? 1.0 : 0.0,
                usesVertexColor ? 1.0 : 0.0,
                hasRoughnessTexture ? 1.0 : 0.0,
                hasMetallicTexture ? 1.0 : 0.0
            ),
            surface: SIMD4<Float>(
                safeRoughness,
                max(0, min(1, metallic)),
                max(0, specularStrength),
                max(1, derivedShininess)
            ),
            emission: SIMD4<Float>(
                linearEmissionColor.x,
                linearEmissionColor.y,
                linearEmissionColor.z,
                max(0, emissionStrength)
            ),
            clearcoat: SIMD4<Float>(
                max(0, min(1, clearcoat)),
                max(SurfaceProperties.minimumRoughness, min(1, clearcoatRoughness)),
                0,
                0
            ),
            sheen: SIMD4<Float>(
                linearSheenTint.x,
                linearSheenTint.y,
                linearSheenTint.z,
                max(0, min(1, sheen))
            ),
            anisotropy: SIMD4<Float>(
                max(0, min(1, anisotropy)),
                anisotropyRotation,
                max(SurfaceProperties.minimumRoughness, min(1, sheenRoughness)),
                0
            ),
            subsurface: SIMD4<Float>(
                max(0, linearSubsurfaceColor.x),
                max(0, linearSubsurfaceColor.y),
                max(0, linearSubsurfaceColor.z),
                max(0, min(1, subsurface))
            ),
            transmissionOptions: SIMD4<Float>(
                safeIOR,
                safeThickness,
                safeAttenuationDistance,
                0
            ),
            attenuation: SIMD4<Float>(
                max(0, linearAttenuationColor.x),
                max(0, linearAttenuationColor.y),
                max(0, linearAttenuationColor.z),
                0
            ),
            textureOptions: SIMD4<Float>(
                hasAmbientOcclusionTexture ? 1.0 : 0.0,
                hasOcclusionRoughnessMetallicTexture ? 1.0 : 0.0,
                hasDisplacementTexture ? 1.0 : 0.0,
                max(0, min(1, transmission))
            ),
            uvTransform: SIMD4<Float>(
                uvTransform.offset.x,
                uvTransform.offset.y,
                uvTransform.scale.x,
                uvTransform.scale.y
            ),
            textureFactors: SIMD4<Float>(
                textureFactors.roughness,
                textureFactors.metallic,
                textureFactors.ambientOcclusionStrength,
                textureFactors.displacementScale
            ),
            procedural: SIMD4<Float>(
                resolvedGrid.isEnabled ? 1.0 : 0.0,
                resolvedGrid.spacing,
                Float(resolvedGrid.majorLineEvery),
                0.0
            ),
            gridMinorColorAlpha: SIMD4<Float>(
                minorGridColor.x,
                minorGridColor.y,
                minorGridColor.z,
                resolvedGrid.minorAlpha
            ),
            gridMajorColorAlpha: SIMD4<Float>(
                majorGridColor.x,
                majorGridColor.y,
                majorGridColor.z,
                resolvedGrid.majorAlpha
            ),
            gridXAxisColorAlpha: SIMD4<Float>(
                xAxisGridColor.x,
                xAxisGridColor.y,
                xAxisGridColor.z,
                resolvedGrid.axisAlpha
            ),
            gridZAxisColorAlpha: SIMD4<Float>(
                zAxisGridColor.x,
                zAxisGridColor.y,
                zAxisGridColor.z,
                resolvedGrid.axisAlpha
            ),
            gridLineOptions: SIMD4<Float>(
                resolvedGrid.minorLineWidthPixels,
                resolvedGrid.majorLineWidthPixels,
                resolvedGrid.axisLineWidthPixels,
                0.0
            ),
            gridFade: SIMD4<Float>(
                resolvedGrid.fadeStartDistance,
                resolvedGrid.fadeEndDistance,
                0.0,
                0.0
            ),
            backdropOptions: .zero,
            backdropLayer0Transform: SIMD4<Float>(0, 0, 1, 1),
            backdropLayer0ScrollOpacity: .zero,
            backdropLayer1Transform: SIMD4<Float>(0, 0, 1, 1),
            backdropLayer1ScrollOpacity: .zero,
            emissionTextureOptions: SIMD4<Float>(hasEmissionTexture ? 1 : 0, 0, 0, 0)
        )
    }

    static func portalBackdrop(
        material: PortalBackdropMaterial,
        hasLayer0Texture: Bool,
        hasLayer1Texture: Bool
    ) -> MaterialUniforms {
        let snapshot = RasterPortalBackdropMaterialSnapshot(material: material)
        return portalBackdrop(
            material: snapshot,
            hasLayer0Texture: hasLayer0Texture,
            hasLayer1Texture: hasLayer1Texture
        )
    }

    static func portalBackdrop(
        material: RasterPortalBackdropMaterialSnapshot,
        hasLayer0Texture: Bool,
        hasLayer1Texture: Bool
    ) -> MaterialUniforms {
        let linearColor = material.colorEncoding.decodeToLinear(material.fallbackColor)
        let layer0 = material.layers.indices.contains(0) ? material.layers[0] : nil
        let layer1 = material.layers.indices.contains(1) ? material.layers[1] : nil

        return MaterialUniforms(
            color: SIMD4<Float>(linearColor.x, linearColor.y, linearColor.z, 1.0),
            flags: SIMD4<Float>(0, 0, 0, 0),
            extra: SIMD4<Float>(1, 0, 0, 0),
            surface: SIMD4<Float>(1, 0, 0, 1),
            emission: .zero,
            clearcoat: .zero,
            sheen: .zero,
            anisotropy: .zero,
            subsurface: .zero,
            transmissionOptions: SIMD4<Float>(1.5, 0, .infinity, 0),
            attenuation: SIMD4<Float>(1, 1, 1, 0),
            textureOptions: .zero,
            uvTransform: SIMD4<Float>(0, 0, 1, 1),
            textureFactors: SIMD4<Float>(1, 1, 1, 0),
            procedural: .zero,
            gridMinorColorAlpha: .zero,
            gridMajorColorAlpha: .zero,
            gridXAxisColorAlpha: .zero,
            gridZAxisColorAlpha: .zero,
            gridLineOptions: .zero,
            gridFade: .zero,
            backdropOptions: SIMD4<Float>(
                1,
                material.projection.shaderValue,
                material.depthBehavior.shaderValue,
                Float(material.layers.count)
            ),
            backdropLayer0Transform: backdropTransform(layer0),
            backdropLayer0ScrollOpacity: backdropScrollOpacity(layer0, hasTexture: hasLayer0Texture),
            backdropLayer1Transform: backdropTransform(layer1),
            backdropLayer1ScrollOpacity: backdropScrollOpacity(layer1, hasTexture: hasLayer1Texture),
            emissionTextureOptions: .zero
        )
    }

    private static func backdropTransform(_ layer: PortalBackdropLayer?) -> SIMD4<Float> {
        guard let layer else { return SIMD4<Float>(0, 0, 1, 1) }
        return SIMD4<Float>(
            layer.uvTransform.offset.x,
            layer.uvTransform.offset.y,
            layer.uvTransform.scale.x,
            layer.uvTransform.scale.y
        )
    }

    private static func backdropScrollOpacity(_ layer: PortalBackdropLayer?, hasTexture: Bool) -> SIMD4<Float> {
        guard let layer else { return .zero }
        return SIMD4<Float>(
            layer.scrollVelocity.x,
            layer.scrollVelocity.y,
            layer.opacity,
            hasTexture ? 1 : 0
        )
    }
}

/// A textured PBR material: a ``surface`` base plus optional data maps (diffuse, specular, normal,
/// roughness, metallic, AO, packed ORM, emission, displacement). Unset maps fall back to the
/// corresponding ``surface``/``textureFactors`` scalar. Each map's ``TextureReference`` carries
/// its color-space intent (sRGB for diffuse, linear for data/emission maps).
public class TextureMaterial: Material {
    public var surface: SurfaceProperties
    public var diffuseTexture: TextureReference?
    public var specularTexture: TextureReference?
    public var normalTexture: TextureReference?
    public var roughnessTexture: TextureReference?
    public var metallicTexture: TextureReference?
    public var ambientOcclusionTexture: TextureReference?
    /// Packed occlusion/roughness/metallic map (R=AO, G=roughness, B=metallic).
    public var occlusionRoughnessMetallicTexture: TextureReference?
    /// Linear RGB multiplier for explicit emission. Final emission is
    /// `emissionTexture.rgb * surface.emissionColor * surface.emissionStrength`; when nil, the
    /// multiplier is white and existing uniform emission behavior is preserved.
    public var emissionTexture: TextureReference?
    public var displacementTexture: TextureReference?
    /// Tiling/offset applied to all texture lookups.
    public var uvTransform: MaterialUVTransform
    /// Scalar multipliers over the sampled data maps (and displacement height).
    public var textureFactors: MaterialTextureFactors
    public var lightingEnabled: Bool
    public var usesVertexColor: Bool
    public var cullMode: MaterialCullMode

    public var color: Vector3 {
        get { surface.baseColor }
        set { surface.baseColor = newValue }
    }

    public var colorEncoding: ColorEncoding {
        get { surface.colorEncoding }
        set { surface.colorEncoding = newValue }
    }

    public var roughness: Float {
        get { surface.roughness }
        set { surface.roughness = newValue }
    }

    public var metallic: Float {
        get { surface.metallic }
        set { surface.metallic = newValue }
    }

    public var specularStrength: Float {
        get { surface.specularStrength }
        set { surface.specularStrength = newValue }
    }

    public var emissionColor: Vector3 {
        get { surface.emissionColor }
        set { surface.emissionColor = newValue }
    }

    public var emissionStrength: Float {
        get { surface.emissionStrength }
        set { surface.emissionStrength = newValue }
    }

    public var clearcoat: Float {
        get { surface.clearcoat }
        set { surface.clearcoat = newValue }
    }

    public var clearcoatRoughness: Float {
        get { surface.clearcoatRoughness }
        set { surface.clearcoatRoughness = newValue }
    }

    public var sheen: Float {
        get { surface.sheen }
        set { surface.sheen = newValue }
    }

    public var sheenTint: Vector3 {
        get { surface.sheenTint }
        set { surface.sheenTint = newValue }
    }

    public var sheenRoughness: Float {
        get { surface.sheenRoughness }
        set { surface.sheenRoughness = newValue }
    }

    public var anisotropy: Float {
        get { surface.anisotropy }
        set { surface.anisotropy = newValue }
    }

    public var anisotropyRotation: Float {
        get { surface.anisotropyRotation }
        set { surface.anisotropyRotation = newValue }
    }

    public var transmission: Float {
        get { surface.transmission }
        set { surface.transmission = newValue }
    }

    public var ior: Float {
        get { surface.ior }
        set { surface.ior = newValue }
    }

    public var thickness: Float {
        get { surface.thickness }
        set { surface.thickness = newValue }
    }

    public var attenuationColor: Vector3 {
        get { surface.attenuationColor }
        set { surface.attenuationColor = newValue }
    }

    public var attenuationDistance: Float {
        get { surface.attenuationDistance }
        set { surface.attenuationDistance = newValue }
    }

    public var subsurface: Float {
        get { surface.subsurface }
        set { surface.subsurface = newValue }
    }

    public var subsurfaceColor: Vector3 {
        get { surface.subsurfaceColor }
        set { surface.subsurfaceColor = newValue }
    }

    public var subsurfaceRadius: Float {
        get { surface.subsurfaceRadius }
        set { surface.subsurfaceRadius = newValue }
    }

    public var shininess: Float {
        get { surface.shininess }
        set { surface.roughness = SurfaceProperties.roughness(fromShininess: newValue) }
    }

    public init(
        color: Vector3 = Vector3(1, 1, 1),
        colorEncoding: ColorEncoding = .sRGB,
        diffuse: TextureReference? = nil,
        specular: TextureReference? = nil,
        normal: TextureReference? = nil,
        roughnessTexture: TextureReference? = nil,
        metallicTexture: TextureReference? = nil,
        ambientOcclusionTexture: TextureReference? = nil,
        occlusionRoughnessMetallicTexture: TextureReference? = nil,
        emissionTexture: TextureReference? = nil,
        displacementTexture: TextureReference? = nil,
        uvTransform: MaterialUVTransform = MaterialUVTransform(),
        textureFactors: MaterialTextureFactors = MaterialTextureFactors(),
        lightingEnabled: Bool = true,
        usesVertexColor: Bool = false,
        specularStrength: Float = 0.5,
        shininess: Float = 32,
        roughness: Float? = nil,
        metallic: Float = 0,
        emissionColor: Vector3 = Vector3(0, 0, 0),
        emissionStrength: Float = 0,
        clearcoat: Float = 0,
        clearcoatRoughness: Float = 0.1,
        sheen: Float = 0,
        sheenTint: Vector3 = Vector3(1, 1, 1),
        sheenRoughness: Float = 0.5,
        anisotropy: Float = 0,
        anisotropyRotation: Float = 0,
        transmission: Float = 0,
        ior: Float = 1.5,
        thickness: Float = 0,
        attenuationColor: Vector3 = Vector3(1, 1, 1),
        attenuationDistance: Float = .infinity,
        subsurface: Float = 0,
        subsurfaceColor: Vector3? = nil,
        subsurfaceRadius: Float = 0,
        cullMode: MaterialCullMode = .back,
        surface: SurfaceProperties? = nil
    ) {
        self.surface = surface ?? SurfaceProperties(
            color: color,
            colorEncoding: colorEncoding,
            specularStrength: specularStrength,
            shininess: shininess,
            roughness: roughness,
            metallic: metallic,
            emissionColor: emissionColor,
            emissionStrength: emissionStrength,
            clearcoat: clearcoat,
            clearcoatRoughness: clearcoatRoughness,
            sheen: sheen,
            sheenTint: sheenTint,
            sheenRoughness: sheenRoughness,
            anisotropy: anisotropy,
            anisotropyRotation: anisotropyRotation,
            transmission: transmission,
            ior: ior,
            thickness: thickness,
            attenuationColor: attenuationColor,
            attenuationDistance: attenuationDistance,
            subsurface: subsurface,
            subsurfaceColor: subsurfaceColor,
            subsurfaceRadius: subsurfaceRadius
        )
        self.diffuseTexture = diffuse
        self.specularTexture = specular
        self.normalTexture = normal
        self.roughnessTexture = roughnessTexture
        self.metallicTexture = metallicTexture
        self.ambientOcclusionTexture = ambientOcclusionTexture
        self.occlusionRoughnessMetallicTexture = occlusionRoughnessMetallicTexture
        self.emissionTexture = emissionTexture
        self.displacementTexture = displacementTexture
        self.uvTransform = uvTransform
        self.textureFactors = textureFactors
        self.lightingEnabled = lightingEnabled
        self.usesVertexColor = usesVertexColor
        self.cullMode = cullMode
    }
}

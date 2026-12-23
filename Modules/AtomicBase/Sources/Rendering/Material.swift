// atomic-feature: materials.pbr_surface
// atomic-feature: materials.texture_maps
// atomic-feature: materials.architecture
// atomic-feature: materials.lightmaps
// atomic-feature: materials.portal_backdrop
// atomic-feature: lighting.dynamic_light_overlay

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

/// Controls whether a surface's emission is gated by the **key directional light's** incidence: a surface
/// can glow everywhere (`.always`) or only where it faces away from the key light (e.g. an emissive sign
/// or panel that should read only when it is not directly lit). Uses the key light's `N·L`, so the glow
/// fades in smoothly across the incidence boundary. Generic — the engine assigns no domain meaning to the
/// lit/unlit sides; a host maps it to its own concept. Default `.always` keeps unconditional emission.
public enum EmissionLightGating: Sendable, Equatable {
    /// Emission is unconditional (default; current behavior).
    case always
    /// Emission appears only where the surface is shadowed from the key directional light (`N·L <= 0`),
    /// fading smoothly through the incidence boundary.
    case keyLightShadowed
    /// Explicit suppression of emission by key-light incidence in `0...1`
    /// (`0` == ``always``, `1` == ``keyLightShadowed``).
    case keyLightSuppression(Float)

    /// Key-light suppression factor in `0...1` packed for the GPU (`0` = unconditional, `1` = shadowed-only).
    public var keyLightSuppression: Float {
        switch self {
        case .always: return 0
        case .keyLightShadowed: return 1
        case .keyLightSuppression(let value): return min(max(value, 0), 1)
        }
    }
}

/// Additive dynamic-light overlay for surfaces that bypass the PBR lighting path (`lightingEnabled ==
/// false`, or emissive): local punctual scene lights (point and spot) are **added on top of** the
/// surface's unlit base color instead of being ignored. This is the classic lightmap-era lighting
/// model — a surface whose static lighting is already composed into its base color (e.g. via the
/// baked-lighting layers) keeps that look untouched at rest, while transient runtime lights brighten
/// it additively where they reach.
///
/// Per light, the added term is `baseColor × lightColor × intensity × distanceAttenuation ×
/// spotCone × shadow × orientation`, with `orientation = mix(1, saturate(N·L), normalInfluence)`.
/// There is no ambient/IBL multiply — the overlay is exactly zero when no local light is in range, so
/// enabling it never changes the at-rest look. Directional and area lights are skipped: infinite and
/// analytic-rect sources read as part of the static scene on a baked surface. Lights that carry a
/// shadow assignment (shadow map or ray-traced mask) are shadowed like the lit path; unshadowed
/// lights add unconditionally.
///
/// - Note: Realtime raster only. The progressive path tracer computes its own transport and ignores
///   the overlay. Ignored while the surface takes the PBR path (`lightingEnabled == true` and not
///   emissive), which already integrates scene lights.
///
/// ```swift
/// // A surface whose static lighting is baked (albedo × lightmap), with transient
/// // runtime point lights added on top in the classic orientation-independent style:
/// let world = TextureMaterial(diffuse: albedo, lightmapTexture: bakedLighting,
///                             lightingEnabled: false)
/// world.surface.dynamicLightOverlay = DynamicLightOverlay(normalInfluence: 0)
/// // The host submits ordinary point lights; a linear falloff reaches the full radius:
/// scene.addLight(type: .point, intensity: 4, range: 3, distanceFalloff: .linear,
///                position: flashPosition)
/// ```
public struct DynamicLightOverlay: Sendable, Equatable {
    /// Whether the overlay accumulates lights. Default `false` preserves existing unlit behavior.
    public var isEnabled: Bool
    /// How strongly the surface's orientation gates each light, in `0...1` (clamped on assignment).
    /// `1` (default) weights lights by Lambert `saturate(N·L)`; `0` is orientation-independent — the
    /// light also reaches surfaces facing away from it, matching the bleed-through look of classic
    /// baked-era renderers. Intermediate values blend the two.
    public var normalInfluence: Float {
        didSet { normalInfluence = min(max(normalInfluence, 0), 1) }
    }

    /// The default: no overlay.
    public static let disabled = DynamicLightOverlay(isEnabled: false)

    /// Creates an overlay configuration. `isEnabled` defaults to `true` so
    /// `DynamicLightOverlay(normalInfluence: 0)` reads as "enabled, orientation-independent".
    public init(isEnabled: Bool = true, normalInfluence: Float = 1) {
        self.isEnabled = isEnabled
        self.normalInfluence = min(max(normalInfluence, 0), 1)
    }
}

/// How a stock material's surface composites over what is behind it in the raster passes.
///
/// The glTF `alphaMode` counterpart: ``opaque`` is `OPAQUE` (or `MASK` together with
/// ``SurfaceProperties/opacityThreshold``) and ``alphaBlend`` is `BLEND`. ``additive`` has no glTF
/// counterpart: it is the glow card of game content (light shafts, lamp halos, screen glows).
// atomic-feature: materials.blend_modes
public enum SurfaceBlendMode: String, Sendable, Equatable, Codable, CaseIterable {
    /// The surface hides what is behind it (default). A positive ``SurfaceProperties/transmission``
    /// still makes it transmissive glass.
    case opaque
    /// The surface's coverage (base-colour alpha, or the red channel of
    /// ``TextureMaterial/opacityTexture`` when one is bound) blends it over what is behind it. It draws
    /// in the transparent queue (sorted or weighted-OIT), writes no depth and casts no shadow. No
    /// refraction or Fresnel term applies unless ``SurfaceProperties/transmission`` is positive.
    case alphaBlend
    /// The surface adds its shaded colour times its coverage to what is behind it, so it only ever
    /// brightens. It draws in the transparent queue, writes no depth and casts no shadow. With sorted
    /// transparency it draws with the other transparent surfaces back to front; with weighted OIT it
    /// draws into the scene colour first, so transparent surfaces in front still dim it. The path
    /// tracer does not see it.
    case additive
}

/// Shared PBR-ish surface parameters used by the material types. Values are sanitized on assignment
/// (roughness clamped to `minimumRoughness...1`, metallic/specular to valid ranges). Exposes a
/// legacy `shininess` view mapped to/from `roughness`.
public struct SurfaceProperties: Sendable, Equatable {
    /// Lower bound for roughness; avoids an infinitely sharp (and aliasing) specular highlight.
    public static let minimumRoughness: Float = 0.04
    /// Upper bound used when converting legacy shininess values to roughness.
    public static let maximumShininess: Float = 512

    /// Base albedo colour before texture modulation.
    public var baseColor: Vector3
    /// Encoding of authored colour-like values stored in this surface.
    public var colorEncoding: ColorEncoding
    /// Microfacet roughness in `minimumRoughness...1`.
    public var roughness: Float {
        didSet { roughness = Self.sanitizeRoughness(roughness) }
    }
    /// Metallic factor in `0...1`.
    public var metallic: Float {
        didSet { metallic = Self.saturate(metallic) }
    }
    /// Non-negative specular strength multiplier.
    public var specularStrength: Float {
        didSet { specularStrength = max(0, specularStrength) }
    }
    /// Authored emission colour.
    public var emissionColor: Vector3
    /// Non-negative emission intensity multiplier.
    public var emissionStrength: Float {
        didSet { emissionStrength = Self.nonNegative(emissionStrength) }
    }
    /// Whether emission is gated by the key directional light's incidence (e.g. a surface that should glow
    /// only where it faces away from the key light). Defaults to ``EmissionLightGating/always`` —
    /// unconditional, the previous behavior.
    public var emissionLightGating: EmissionLightGating = .always
    /// Additive dynamic-light overlay for the unlit path: when the owning material has lighting
    /// disabled (or is emissive), local punctual lights are added on top of the base color instead of
    /// being ignored — see ``DynamicLightOverlay``. Defaults to ``DynamicLightOverlay/disabled``,
    /// the previous behavior. Realtime raster only; ignored by the PBR-lit path.
    public var dynamicLightOverlay: DynamicLightOverlay = .disabled
    /// Clearcoat layer amount in `0...1`.
    public var clearcoat: Float {
        didSet { clearcoat = Self.saturate(clearcoat) }
    }
    /// Clearcoat roughness in `minimumRoughness...1`.
    public var clearcoatRoughness: Float {
        didSet { clearcoatRoughness = Self.sanitizeRoughness(clearcoatRoughness) }
    }
    /// Sheen lobe amount in `0...1`.
    public var sheen: Float {
        didSet { sheen = Self.saturate(sheen) }
    }
    /// Tint colour used by the sheen lobe.
    public var sheenTint: Vector3
    /// Sheen roughness in `minimumRoughness...1`.
    public var sheenRoughness: Float {
        didSet { sheenRoughness = Self.sanitizeRoughness(sheenRoughness) }
    }
    /// Anisotropy amount in `0...1`.
    public var anisotropy: Float {
        didSet { anisotropy = Self.saturate(anisotropy) }
    }
    /// Anisotropy orientation in radians.
    public var anisotropyRotation: Float
    /// Transmission amount in `0...1`.
    public var transmission: Float {
        didSet { transmission = Self.saturate(transmission) }
    }
    /// Index of refraction, clamped to at least `1`.
    public var ior: Float {
        didSet { ior = max(1, ior) }
    }
    /// Non-negative transmission thickness in world units. The live raster refraction split
    /// projects a parallel slab through the opaque scene, using 0.18 units when thickness is zero.
    public var thickness: Float {
        didSet { thickness = Self.nonNegative(thickness) }
    }
    /// Beer-Lambert attenuation colour for transmitted light.
    public var attenuationColor: Vector3
    /// Non-negative attenuation distance; `.infinity` disables distance falloff.
    public var attenuationDistance: Float {
        didSet { attenuationDistance = Self.nonNegative(attenuationDistance) }
    }
    /// Subsurface scattering amount in `0...1`.
    public var subsurface: Float {
        didSet { subsurface = Self.saturate(subsurface) }
    }
    /// Subsurface scattering colour.
    public var subsurfaceColor: Vector3
    /// Non-negative approximate subsurface radius.
    public var subsurfaceRadius: Float {
        didSet { subsurfaceRadius = Self.nonNegative(subsurfaceRadius) }
    }
    /// Share of the light a thin surface lets through, in `0...1`, tinted by its base colour: a lampshade's
    /// or a curtain's fabric, paper, a leaf. What passes scatters out of the far side; the rest is reflected
    /// as before. Unlike ``transmission`` (glass, seen through) and ``subsurface`` (light wandering inside a
    /// solid), nothing is seen through such a surface and no shadow ray crosses it: light reaches the far
    /// side only by scattering in it (glTF `KHR_materials_diffuse_transmission`, thin-walled). The path
    /// tracer draws it; the raster renderer does not yet, where a lamp's ``LightShade`` stands in for its
    /// shade and the surface's emission for its glow. So the path tracer leaves out the emission of a surface
    /// that lets light through: its lights light it through, and the glow would light it twice. Default 0.
    public var diffuseTransmission: Float = 0 {
        didSet { diffuseTransmission = Self.saturate(diffuseTransmission) }
    }
    /// Alpha-cutout threshold in `0...1`. `0` (default) disables the alpha test and preserves the
    /// pre-cutout look; a positive value discards fragments and ray hits whose resolved opacity is
    /// **strictly below** it, giving a hard-edged mask rather than blending.
    ///
    /// Opacity is the base-colour texture's alpha, or the red channel of
    /// ``TextureMaterial/opacityTexture`` when that map is bound. This is the glTF `MASK` /
    /// USD `opacityThreshold` channel; it is independent of ``transmission``, which blends instead of
    /// discarding. A cutout material stays in the opaque draw queue: it writes depth, casts shadows
    /// through the alpha-tested prepasses, and is not routed to order-independent transparency.
    ///
    /// - Important: Masked geometry is usually authored as thin two-sided cards, so a cutout material
    ///   normally also wants ``MaterialCullMode/none``. The channel does not imply it — set the cull
    ///   mode explicitly (importers that can detect a mask do it for you).
    /// - Note: Combined with a displacement/parallax map, the colour pass masks on the parallax-shifted
    ///   UV while the depth, shadow and velocity prepasses mask on the plain UV — the parallax offset is
    ///   view-dependent, so those passes cannot reproduce it.
    public var opacityThreshold: Float {
        didSet { opacityThreshold = Self.saturate(opacityThreshold) }
    }
    /// How the surface composites in the raster passes; ``SurfaceBlendMode/opaque`` by default.
    ///
    /// With ``SurfaceBlendMode/alphaBlend`` a positive ``opacityThreshold`` still trims coverage
    /// below it. The path tracer approximates an alpha-blended surface as a cutout at half coverage
    /// (or at ``opacityThreshold`` when that is higher), and leaves an additive one out.
    public var blendMode: SurfaceBlendMode = .opaque

    /// Legacy shininess view derived from ``roughness``.
    public var shininess: Float {
        Self.shininess(fromRoughness: roughness)
    }

    /// Creates a surface from modern roughness-first material parameters.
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
        subsurfaceRadius: Float = 0,
        opacityThreshold: Float = 0,
        blendMode: SurfaceBlendMode = .opaque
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
        self.opacityThreshold = Self.saturate(opacityThreshold)
        self.blendMode = blendMode
    }

    /// The transmission the raster passes route by: a blended (alpha or additive) surface is
    /// transparent whatever its physical transmission (the same convention as
    /// ``ShaderMaterialRasterBlendMode/alphaBlend``).
    var rasterRoutingTransmission: Float {
        blendMode == .opaque ? transmission : 1
    }

    /// Creates a surface from legacy shininess-first material parameters.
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
        subsurfaceRadius: Float = 0,
        opacityThreshold: Float = 0,
        blendMode: SurfaceBlendMode = .opaque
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
            subsurfaceRadius: subsurfaceRadius,
            opacityThreshold: opacityThreshold,
            blendMode: blendMode
        )
    }

    /// Converts a legacy shininess value into roughness.
    public static func roughness(fromShininess shininess: Float) -> Float {
        let safeShininess = max(1, min(maximumShininess, shininess))
        return sanitizeRoughness(sqrt(2 / (safeShininess + 2)))
    }

    /// Converts roughness into the legacy shininess scale.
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
///
/// A face is *front* when its triangle is wound **counter-clockwise** in screen space (the renderer
/// sets `frontFacing = .counterClockwise`), which for correctly authored geometry is the side its
/// outward normal points toward. So the default ``back`` keeps the outward-facing surface and culls
/// the inside. If a closed mesh renders inside-out or vanishes, the triangle winding is reversed —
/// fix the winding (see ``Mesh``) rather than switching to ``none``; use ``none`` only for genuinely
/// two-sided surfaces such as thin walls, foliage, or helper grids.
public enum MaterialCullMode: String, Sendable, Equatable, Codable {
    /// Draw both faces (two-sided).
    case none
    /// Cull front (counter-clockwise) faces.
    case front
    /// Cull back (clockwise) faces (the default).
    case back
}

/// Raster blending policy for ``ShaderMaterial``.
///
/// The default ``fallbackSurface`` mode preserves the legacy behavior where the fallback
/// ``SurfaceProperties/transmission`` value decides whether the raster path treats the material as
/// transparent. Use ``alphaBlend`` when a registered shader fragment returns straight-alpha color
/// data for Atomic's standard source-alpha blend pass.
public enum ShaderMaterialRasterBlendMode: String, Sendable, Equatable, Codable {
    /// Use ``ShaderMaterial/fallbackSurface`` transmission to choose the raster transparency path.
    case fallbackSurface
    /// Draw through the registered shader in the opaque forward pass.
    case opaque
    /// Draw through the registered shader in Atomic's source-alpha transparent pass.
    case alphaBlend
}

/// A surface appearance assignable to a ``MeshComponent``. Concrete kinds (``BasicMaterial``,
/// ``TextureMaterial``, ``GridMaterial``, ``PortalBackdropMaterial``, ``ShaderMaterial``) are
/// matched by the renderer's material binder.
public protocol Material {
    /// Face culling mode; defaults to ``MaterialCullMode/back``.
    var cullMode: MaterialCullMode { get }
}

public extension Material {
    /// Default material culling mode.
    var cullMode: MaterialCullMode { .back }
}

extension Material {
    var rasterTransmission: Float {
        switch self {
        case let material as BasicMaterial:
            return material.surface.rasterRoutingTransmission
        case let material as TextureMaterial:
            return material.surface.rasterRoutingTransmission
        case let material as GridMaterial:
            return material.surface.rasterRoutingTransmission
        case let material as ShaderMaterial:
            return material.rasterTransmission
        default:
            return 0
        }
    }
}

/// An untextured material: a solid base color shaded with the ``surface`` PBR parameters. The
/// color/roughness/metallic/etc. accessors are conveniences that forward to ``surface``.
public class BasicMaterial: Material {
    /// Bumped by every stored-property change, so the renderer can reuse this material's captured
    /// raster snapshot across frames until the material changes (see `RasterMaterialCaptureCache`).
    private(set) var captureRevision: UInt64 = 0
    /// Complete surface parameter set used by this material.
    public var surface: SurfaceProperties {
        didSet { captureRevision &+= 1 }
    }
    /// When `true`, the surface emits its own color and ignores scene lighting.
    public var isEmissive: Bool {
        didSet { captureRevision &+= 1 }
    }
    /// When `false`, the surface is drawn unlit (base color only).
    public var lightingEnabled: Bool {
        didSet { captureRevision &+= 1 }
    }
    /// When `true`, multiplies in the mesh's per-vertex colors.
    public var usesVertexColor: Bool {
        didSet { captureRevision &+= 1 }
    }
    /// Face culling mode for this material.
    public var cullMode: MaterialCullMode {
        didSet { captureRevision &+= 1 }
    }

    /// Convenience access to ``SurfaceProperties/baseColor``.
    public var color: Vector3 {
        get { surface.baseColor }
        set { surface.baseColor = newValue }
    }

    /// Convenience access to ``SurfaceProperties/colorEncoding``.
    public var colorEncoding: ColorEncoding {
        get { surface.colorEncoding }
        set { surface.colorEncoding = newValue }
    }

    /// Convenience access to ``SurfaceProperties/roughness``.
    public var roughness: Float {
        get { surface.roughness }
        set { surface.roughness = newValue }
    }

    /// Convenience access to ``SurfaceProperties/metallic``.
    public var metallic: Float {
        get { surface.metallic }
        set { surface.metallic = newValue }
    }

    /// Convenience access to ``SurfaceProperties/specularStrength``.
    public var specularStrength: Float {
        get { surface.specularStrength }
        set { surface.specularStrength = newValue }
    }

    /// Convenience access to ``SurfaceProperties/emissionColor``.
    public var emissionColor: Vector3 {
        get { surface.emissionColor }
        set { surface.emissionColor = newValue }
    }

    /// Convenience access to ``SurfaceProperties/emissionStrength``.
    public var emissionStrength: Float {
        get { surface.emissionStrength }
        set { surface.emissionStrength = newValue }
    }

    /// Convenience access to ``SurfaceProperties/clearcoat``.
    public var clearcoat: Float {
        get { surface.clearcoat }
        set { surface.clearcoat = newValue }
    }

    /// Convenience access to ``SurfaceProperties/clearcoatRoughness``.
    public var clearcoatRoughness: Float {
        get { surface.clearcoatRoughness }
        set { surface.clearcoatRoughness = newValue }
    }

    /// Convenience access to ``SurfaceProperties/sheen``.
    public var sheen: Float {
        get { surface.sheen }
        set { surface.sheen = newValue }
    }

    /// Convenience access to ``SurfaceProperties/sheenTint``.
    public var sheenTint: Vector3 {
        get { surface.sheenTint }
        set { surface.sheenTint = newValue }
    }

    /// Convenience access to ``SurfaceProperties/sheenRoughness``.
    public var sheenRoughness: Float {
        get { surface.sheenRoughness }
        set { surface.sheenRoughness = newValue }
    }

    /// Convenience access to ``SurfaceProperties/anisotropy``.
    public var anisotropy: Float {
        get { surface.anisotropy }
        set { surface.anisotropy = newValue }
    }

    /// Convenience access to ``SurfaceProperties/anisotropyRotation``.
    public var anisotropyRotation: Float {
        get { surface.anisotropyRotation }
        set { surface.anisotropyRotation = newValue }
    }

    /// Convenience access to ``SurfaceProperties/transmission``.
    public var transmission: Float {
        get { surface.transmission }
        set { surface.transmission = newValue }
    }

    /// Convenience access to ``SurfaceProperties/ior``.
    public var ior: Float {
        get { surface.ior }
        set { surface.ior = newValue }
    }

    /// Convenience access to ``SurfaceProperties/thickness``.
    public var thickness: Float {
        get { surface.thickness }
        set { surface.thickness = newValue }
    }

    /// Convenience access to ``SurfaceProperties/attenuationColor``.
    public var attenuationColor: Vector3 {
        get { surface.attenuationColor }
        set { surface.attenuationColor = newValue }
    }

    /// Convenience access to ``SurfaceProperties/attenuationDistance``.
    public var attenuationDistance: Float {
        get { surface.attenuationDistance }
        set { surface.attenuationDistance = newValue }
    }

    /// Convenience access to ``SurfaceProperties/subsurface``.
    public var subsurface: Float {
        get { surface.subsurface }
        set { surface.subsurface = newValue }
    }

    /// Convenience access to ``SurfaceProperties/subsurfaceColor``.
    public var subsurfaceColor: Vector3 {
        get { surface.subsurfaceColor }
        set { surface.subsurfaceColor = newValue }
    }

    /// Convenience access to ``SurfaceProperties/subsurfaceRadius``.
    public var subsurfaceRadius: Float {
        get { surface.subsurfaceRadius }
        set { surface.subsurfaceRadius = newValue }
    }

    /// Convenience access to ``SurfaceProperties/opacityThreshold``.
    public var opacityThreshold: Float {
        get { surface.opacityThreshold }
        set { surface.opacityThreshold = newValue }
    }

    /// Convenience access to ``SurfaceProperties/blendMode``.
    public var blendMode: SurfaceBlendMode {
        get { surface.blendMode }
        set { surface.blendMode = newValue }
    }

    /// Legacy shininess view that writes through to ``SurfaceProperties/roughness``.
    public var shininess: Float {
        get { surface.shininess }
        set { surface.roughness = SurfaceProperties.roughness(fromShininess: newValue) }
    }

    /// Creates an untextured material from either scalar parameters or a complete surface override.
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
        opacityThreshold: Float = 0,
        blendMode: SurfaceBlendMode = .opaque,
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
            subsurfaceRadius: subsurfaceRadius,
            opacityThreshold: opacityThreshold,
            blendMode: blendMode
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
    /// Whether the grid overlay is evaluated by the material shader.
    public var isEnabled: Bool
    /// World-space distance between minor grid lines.
    public var spacing: Float
    /// Number of minor intervals between major grid lines.
    public var majorLineEvery: Int
    /// Minor grid line colour.
    public var minorColor: Vector3
    /// Minor grid line alpha in `0...1`.
    public var minorAlpha: Float
    /// Major grid line colour.
    public var majorColor: Vector3
    /// Major grid line alpha in `0...1`.
    public var majorAlpha: Float
    /// X-axis line colour.
    public var xAxisColor: Vector3
    /// Z-axis line colour.
    public var zAxisColor: Vector3
    /// Axis line alpha in `0...1`.
    public var axisAlpha: Float
    /// Minor line width in screen pixels.
    public var minorLineWidthPixels: Float
    /// Major line width in screen pixels.
    public var majorLineWidthPixels: Float
    /// Axis line width in screen pixels.
    public var axisLineWidthPixels: Float
    /// Distance where grid fading starts; zero disables fading unless ``fadeEndDistance`` is larger.
    public var fadeStartDistance: Float
    /// Distance where grid fading ends; must be greater than ``fadeStartDistance`` to enable fading.
    public var fadeEndDistance: Float
    /// Encoding used by authored grid colours.
    public var colorEncoding: ColorEncoding

    /// Creates sanitized material grid settings.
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
    /// Bumped by every stored-property change, so the renderer can reuse this material's captured
    /// raster snapshot across frames until the material changes (see `RasterMaterialCaptureCache`).
    private(set) var captureRevision: UInt64 = 0
    /// Base surface parameters beneath the procedural grid.
    public var surface: SurfaceProperties {
        didSet { captureRevision &+= 1 }
    }
    /// Procedural grid settings evaluated by the shader.
    public var grid: MaterialGridSettings {
        didSet { captureRevision &+= 1 }
    }
    /// Whether scene lights affect the base surface.
    public var lightingEnabled: Bool {
        didSet { captureRevision &+= 1 }
    }
    /// Face culling mode for this material.
    public var cullMode: MaterialCullMode {
        didSet { captureRevision &+= 1 }
    }

    /// Convenience access to ``SurfaceProperties/baseColor``.
    public var color: Vector3 {
        get { surface.baseColor }
        set { surface.baseColor = newValue }
    }

    /// Convenience access to ``SurfaceProperties/colorEncoding``.
    public var colorEncoding: ColorEncoding {
        get { surface.colorEncoding }
        set { surface.colorEncoding = newValue }
    }

    /// Convenience access to ``SurfaceProperties/roughness``.
    public var roughness: Float {
        get { surface.roughness }
        set { surface.roughness = newValue }
    }

    /// Convenience access to ``SurfaceProperties/metallic``.
    public var metallic: Float {
        get { surface.metallic }
        set { surface.metallic = newValue }
    }

    /// Convenience access to ``SurfaceProperties/specularStrength``.
    public var specularStrength: Float {
        get { surface.specularStrength }
        set { surface.specularStrength = newValue }
    }

    /// Creates a lit procedural grid material.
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

/// A world-space coordinate axis, for APIs that take a data-driven axis selection (e.g.
/// ``PortalBackdropProjection/flattenedDirection(upAxis:upScale:uvScale:)``).
public enum WorldAxis: String, Sendable, Equatable, Codable {
    /// The world X axis.
    case x
    /// The world Y axis (Atomic's default up).
    case y
    /// The world Z axis.
    case z

    /// Component index in `(x, y, z)` order, packed as a float for the GPU.
    var shaderValue: Float {
        switch self {
        case .x: return 0
        case .y: return 1
        case .z: return 2
        }
    }
}

/// How a ``PortalBackdropMaterial`` maps view rays to its backdrop texture layers.
///
/// Both modes depend only on the camera-ray direction — never on polygon UVs, tessellation, or
/// portal-face distance — so adjacent portal faces sharing one material never show seams.
public enum PortalBackdropProjection: Sendable, Equatable {
    /// Equirectangular camera-direction mapping: azimuth (`atan2`) drives U and elevation (`asin`)
    /// drives V, both wrapped to `[0, 1]`. The default; output is unchanged for existing hosts.
    case cameraDirection
    /// Flattened-direction plane projection: the view direction's `upAxis` component is multiplied
    /// by `upScale` **before** normalization, then the two remaining components (in ascending axis
    /// order — `y,z` for `upAxis == .x`, `x,z` for `.y`, `x,y` for `.z`) index a repeating 2D plane
    /// scaled by `uvScale`. This is the classic compressed "cloud plane" sky mapping: raising
    /// `upScale` flattens the backdrop toward the horizon and speeds up its apparent motion
    /// overhead. Per-layer ``PortalBackdropLayer/uvTransform`` and scroll apply on top of the
    /// projected UV, so axis orientation and sign remain a host concern. The projected UV tiles
    /// (it is not clamped to `[0, 1]`).
    case flattenedDirection(upAxis: WorldAxis, upScale: Float, uvScale: Float)

    var shaderValue: Float {
        switch self {
        case .cameraDirection: return 0
        case .flattenedDirection: return 1
        }
    }

    /// GPU projection parameters for portal-backdrop draws (`MaterialUniforms.procedural` reuse):
    /// x = up-axis index, y = up-axis scale, z = UV scale, w = reserved. Zero for the
    /// equirectangular mode.
    var shaderParameters: SIMD4<Float> {
        switch self {
        case .cameraDirection:
            return .zero
        case .flattenedDirection(let upAxis, let upScale, let uvScale):
            return SIMD4<Float>(upAxis.shaderValue, upScale, uvScale, 0)
        }
    }

    /// Reference implementation of the backdrop UV mapping, shared with tests and available to
    /// hosts for authoring math. `direction` is the world-space camera→surface ray (any nonzero
    /// length). Matches the GPU path: equirectangular wraps to `[0, 1]`; flattened tiles.
    public func projectedUV(direction: Vector3) -> Vector2 {
        switch self {
        case .cameraDirection:
            let d = direction.normalized()
            let u = atan2(d.z, d.x) / (2 * Float.pi) + 0.5
            let v = asin(max(-1, min(1, d.y))) / Float.pi + 0.5
            return Vector2(u, v)
        case .flattenedDirection(let upAxis, let upScale, let uvScale):
            var d = direction
            switch upAxis {
            case .x: d.x *= upScale
            case .y: d.y *= upScale
            case .z: d.z *= upScale
            }
            let length = d.length()
            guard length > 1e-6 else { return .zero }
            d = d / length
            let planar: Vector2
            switch upAxis {
            case .x: planar = Vector2(d.y, d.z)
            case .y: planar = Vector2(d.x, d.z)
            case .z: planar = Vector2(d.x, d.y)
            }
            return planar * uvScale
        }
    }
}

extension PortalBackdropProjection: Codable {
    private enum CodingKeys: String, CodingKey {
        case mode
        case upAxis
        case upScale
        case uvScale
    }

    private static let cameraDirectionName = "cameraDirection"
    private static let flattenedDirectionName = "flattenedDirection"

    /// Decodes either the legacy raw-string form (`"cameraDirection"`, written while this enum was
    /// `String`-raw-valued) or the keyed form used since the flattened mode was added.
    public init(from decoder: Decoder) throws {
        if let single = try? decoder.singleValueContainer(), let raw = try? single.decode(String.self) {
            guard raw == Self.cameraDirectionName else {
                throw DecodingError.dataCorrupted(DecodingError.Context(
                    codingPath: decoder.codingPath,
                    debugDescription: "Unknown portal backdrop projection \"\(raw)\""))
            }
            self = .cameraDirection
            return
        }
        let container = try decoder.container(keyedBy: CodingKeys.self)
        let mode = try container.decode(String.self, forKey: .mode)
        switch mode {
        case Self.cameraDirectionName:
            self = .cameraDirection
        case Self.flattenedDirectionName:
            self = .flattenedDirection(
                upAxis: try container.decodeIfPresent(WorldAxis.self, forKey: .upAxis) ?? .y,
                upScale: try container.decodeIfPresent(Float.self, forKey: .upScale) ?? 1,
                uvScale: try container.decodeIfPresent(Float.self, forKey: .uvScale) ?? 1)
        default:
            throw DecodingError.dataCorrupted(DecodingError.Context(
                codingPath: decoder.codingPath,
                debugDescription: "Unknown portal backdrop projection \"\(mode)\""))
        }
    }

    /// `.cameraDirection` keeps the legacy bare-string encoding so old and new archives stay
    /// mutually readable; the flattened mode uses a keyed object.
    public func encode(to encoder: Encoder) throws {
        switch self {
        case .cameraDirection:
            var single = encoder.singleValueContainer()
            try single.encode(Self.cameraDirectionName)
        case .flattenedDirection(let upAxis, let upScale, let uvScale):
            var container = encoder.container(keyedBy: CodingKeys.self)
            try container.encode(Self.flattenedDirectionName, forKey: .mode)
            try container.encode(upAxis, forKey: .upAxis)
            try container.encode(upScale, forKey: .upScale)
            try container.encode(uvScale, forKey: .uvScale)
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

/// Where an animated material samples its animation time from.
public enum MaterialAnimationTimeSource: String, Sendable, Equatable, Codable {
    /// The renderer's frame clock. The default — animation advances with wall time and existing
    /// hosts keep their current behavior.
    case renderer
    /// A host-supplied phase (e.g. ``PortalBackdropMaterial/animationPhase``): animation time
    /// advances only when the host mutates the phase, enabling deterministic fixed-step advancement
    /// and pause/resume without touching textures, materials, or render-item identity.
    case manual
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

    /// Creates one animated backdrop layer.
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
    /// Projection mode used to derive backdrop coordinates.
    public var projection: PortalBackdropProjection
    /// Depth behavior used by the portal surface.
    public var depthBehavior: PortalBackdropDepthBehavior
    /// Solid color used when a layer is missing and by preview backends without portal backdrop
    /// sampling. Authored in ``colorEncoding``.
    public var fallbackColor: Vector3
    /// Encoding of ``fallbackColor``.
    public var colorEncoding: ColorEncoding
    /// Portal backdrops are two-sided by default because hosts often submit portal boundary faces whose
    /// winding is inherited from source geometry.
    public var cullMode: MaterialCullMode
    /// Where layer scroll animation reads its time. Default ``MaterialAnimationTimeSource/renderer``
    /// keeps the existing wall-clock behavior; ``MaterialAnimationTimeSource/manual`` makes scroll a
    /// pure function of ``animationPhase``, so the host owns pause/step/resume.
    public var timeSource: MaterialAnimationTimeSource
    /// Animation phase in seconds, consumed when ``timeSource`` is `.manual` (ignored otherwise).
    ///
    /// Mutating the phase on a live material is a cheap per-frame uniform update: it does **not**
    /// reassign the material, so it does not bump the owning node's content revision, rebuild the
    /// render index, or re-upload any texture. Pausing means not mutating it; resuming continues
    /// from the preserved value rather than wall time, and equal phases render byte-identical
    /// backdrops.
    ///
    /// - Important: In the path tracer the phase is resolved at accumulation start; changing it is
    ///   an explicit, bounded accumulation invalidation (a new frame key), not a per-frame reset.
    public var animationPhase: Float

    /// Creates a portal backdrop material.
    public init(
        layers: [PortalBackdropLayer] = [],
        projection: PortalBackdropProjection = .cameraDirection,
        depthBehavior: PortalBackdropDepthBehavior = .portal,
        fallbackColor: Vector3 = Vector3(0.07, 0.08, 0.11),
        colorEncoding: ColorEncoding = .sRGB,
        cullMode: MaterialCullMode = .none,
        timeSource: MaterialAnimationTimeSource = .renderer,
        animationPhase: Float = 0
    ) {
        self.layers = Self.sanitizeLayers(layers)
        self.projection = projection
        self.depthBehavior = depthBehavior
        self.fallbackColor = fallbackColor
        self.colorEncoding = colorEncoding
        self.cullMode = cullMode
        self.timeSource = timeSource
        self.animationPhase = animationPhase
    }

    private static func sanitizeLayers(_ layers: [PortalBackdropLayer]) -> [PortalBackdropLayer] {
        Array(layers.prefix(maximumLayerCount))
    }
}

// atomic-feature: materials.compressed_textures
/// CPU-side pixel format for a renderer-neutral ``TextureAsset``.
public enum TextureAssetPixelFormat: String, Sendable, Hashable, Codable {
    /// Four 8-bit channels in RGBA byte order.
    case rgba8Unorm
    /// Four IEEE-754 binary16 channels in native-endian RGBA order.
    case rgba16Float
    /// Two 8-bit channels (red, green), always linear data. Sampled blue reads 0 and alpha 1.
    case rg8Unorm
    /// One 8-bit channel (red), always linear data. Sampled green and blue read 0 and alpha 1.
    case r8Unorm
    /// BC1 (DXT1): 8-byte 4×4 blocks of colour with 1-bit alpha. sRGB or linear by the reference.
    case bc1RGBA
    /// BC2 (DXT3): 16-byte 4×4 blocks of colour with explicit 4-bit alpha. sRGB or linear.
    case bc2RGBA
    /// BC3 (DXT5): 16-byte 4×4 blocks of colour with interpolated alpha. sRGB or linear.
    case bc3RGBA
    /// BC4: 8-byte 4×4 blocks of one channel (red). Always linear data.
    case bc4R
    /// BC5: 16-byte 4×4 blocks of two channels (red, green). Always linear data; sampled blue reads 0.
    case bc5RG

    /// Number of bytes one texel takes in an uncompressed format; 0 for a block-compressed one (see
    /// ``bytesPerBlock``).
    public var bytesPerPixel: Int {
        switch self {
        case .rgba8Unorm: return 4
        case .rgba16Float: return 8
        case .rg8Unorm: return 2
        case .r8Unorm: return 1
        case .bc1RGBA, .bc2RGBA, .bc3RGBA, .bc4R, .bc5RG: return 0
        }
    }

    /// Whether pixels are stored as 4×4 blocks.
    public var isBlockCompressed: Bool { bytesPerBlock > 0 }

    /// Bytes of one 4×4 block of a block-compressed format; 0 for an uncompressed one.
    public var bytesPerBlock: Int {
        switch self {
        case .bc1RGBA, .bc4R: return 8
        case .bc2RGBA, .bc3RGBA, .bc5RG: return 16
        case .rgba8Unorm, .rgba16Float, .rg8Unorm, .r8Unorm: return 0
        }
    }

    /// Number of channels the format stores (before any ``TextureChannelSwizzle``).
    public var channelCount: Int {
        switch self {
        case .r8Unorm, .bc4R: return 1
        case .rg8Unorm, .bc5RG: return 2
        case .rgba8Unorm, .rgba16Float, .bc1RGBA, .bc2RGBA, .bc3RGBA: return 4
        }
    }

    /// Bytes of one tightly packed row of `width` texels (a row of blocks for a block format).
    public func bytesPerRow(width: Int) -> Int {
        guard width > 0 else { return 0 }
        return isBlockCompressed ? (width + 3) / 4 * bytesPerBlock : width * bytesPerPixel
    }

    /// Bytes of one tightly packed `width` × `height` image.
    public func byteCount(width: Int, height: Int) -> Int {
        guard width > 0, height > 0 else { return 0 }
        let rows = isBlockCompressed ? (height + 3) / 4 : height
        return bytesPerRow(width: width) * rows
    }
}

/// Where a sampled channel of a ``TextureAsset`` comes from.
public enum TextureChannelSource: String, Sendable, Hashable, Codable {
    case zero, one, red, green, blue, alpha
}

/// Which stored channel (or constant) each sampled channel reads. The identity swizzle reads every
/// channel from itself. A swizzle whose blue is ``TextureChannelSource/zero`` marks a two-channel
/// source: used as a normal map, its Z is rebuilt from X and Y.
public struct TextureChannelSwizzle: Sendable, Hashable, Codable, CustomStringConvertible {
    public var red: TextureChannelSource
    public var green: TextureChannelSource
    public var blue: TextureChannelSource
    public var alpha: TextureChannelSource

    public init(red: TextureChannelSource = .red, green: TextureChannelSource = .green,
                blue: TextureChannelSource = .blue, alpha: TextureChannelSource = .alpha) {
        self.red = red
        self.green = green
        self.blue = blue
        self.alpha = alpha
    }

    /// Every channel from itself.
    public static let identity = TextureChannelSwizzle()

    /// A DXT5nm normal map: X in alpha, Y in green, sampled as a two-channel (X, Y) map.
    public static let normalXInAlphaYInGreen = TextureChannelSwizzle(red: .alpha, green: .green, blue: .zero, alpha: .one)

    public var isIdentity: Bool { self == .identity }

    public var description: String { "\(red.rawValue),\(green.rawValue),\(blue.rawValue),\(alpha.rawValue)" }

    /// Applies the swizzle to one texel's stored channels (unstored channels as Metal reads them).
    public func apply<T: Numeric>(_ texel: SIMD4<T>, one: T) -> SIMD4<T> {
        func pick(_ source: TextureChannelSource) -> T {
            switch source {
            case .zero: return 0
            case .one: return one
            case .red: return texel.x
            case .green: return texel.y
            case .blue: return texel.z
            case .alpha: return texel.w
            }
        }
        return SIMD4(pick(red), pick(green), pick(blue), pick(alpha))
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
    /// Texture width in pixels.
    public var width: Int
    /// Texture height in pixels.
    public var height: Int
    /// CPU-side pixel format.
    public var pixelFormat: TextureAssetPixelFormat
    /// Number of source bytes per row of level 0: a row of texels, or a row of 4×4 blocks for a
    /// block-compressed format. Levels after the first are always tightly packed.
    public var bytesPerRow: Int
    /// Source pixel bytes: ``mipmapLevelCount`` levels back to back, level 0 first. Read back through
    /// ``makeReloadable(_:)``'s reader when they were let go (``releaseBytesIfReloadable()``).
    public var bytes: [UInt8] {
        get { storage.bytes }
        set { storage = TextureAssetBytes(newValue) }
    }
    /// Number of mip levels in ``bytes``. With 1 the renderer generates the chain for uncompressed
    /// formats; a block-compressed asset is sampled with exactly the levels it brings, because the GPU
    /// cannot generate compressed mips. More than one level requires a tightly packed level 0.
    public var mipmapLevelCount: Int
    /// Which stored channel each sampled channel reads. A swizzle that sends blue to `zero` (or a
    /// two-channel format) makes a normal map two-channel: its Z is rebuilt from X and Y.
    public var channelSwizzle: TextureChannelSwizzle

    /// The bytes, shared by every copy of the asset, so letting them go frees them for all.
    private var storage: TextureAssetBytes

    /// Creates an in-memory texture asset.
    public init(
        id: UUID = UUID(),
        revision: UInt64 = 0,
        width: Int,
        height: Int,
        pixelFormat: TextureAssetPixelFormat = .rgba8Unorm,
        bytes: [UInt8],
        bytesPerRow: Int? = nil,
        mipmapLevelCount: Int = 1,
        channelSwizzle: TextureChannelSwizzle = .identity
    ) {
        self.id = id
        self.revision = revision
        self.width = width
        self.height = height
        self.pixelFormat = pixelFormat
        self.bytesPerRow = bytesPerRow ?? pixelFormat.bytesPerRow(width: width)
        self.storage = TextureAssetBytes(bytes)
        self.mipmapLevelCount = max(1, mipmapLevelCount)
        self.channelSwizzle = channelSwizzle
    }

    /// Creates an RGBA8 texture asset.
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

    /// Whether a normal map in this asset carries only X and Y (a two-channel format, or a swizzle
    /// whose blue is zero), so its Z must be rebuilt.
    public var isTwoChannelNormalSource: Bool {
        pixelFormat.channelCount == 2 || channelSwizzle.blue == .zero
    }

    /// Width of mip level `level` (at least 1).
    public func levelWidth(_ level: Int) -> Int { max(1, width >> level) }

    /// Height of mip level `level` (at least 1).
    public func levelHeight(_ level: Int) -> Int { max(1, height >> level) }

    /// Tightly packed byte count of mip level `level`.
    public func levelByteCount(_ level: Int) -> Int {
        pixelFormat.byteCount(width: levelWidth(level), height: levelHeight(level))
    }

    /// Offset of mip level `level` in ``bytes`` (level 0 uses ``bytesPerRow``; later levels are tight).
    public func levelByteOffset(_ level: Int) -> Int {
        guard level > 0 else { return 0 }
        var offset = bytesPerRow * levelRowCount(0)
        for index in 1..<level { offset += levelByteCount(index) }
        return offset
    }

    /// Rows of texels (or of blocks) in mip level `level`.
    func levelRowCount(_ level: Int) -> Int {
        pixelFormat.isBlockCompressed ? (levelHeight(level) + 3) / 4 : levelHeight(level)
    }

    /// Minimum tightly packed row stride of level 0 for the texture dimensions and format.
    public var minimumBytesPerRow: Int {
        pixelFormat.bytesPerRow(width: width)
    }

    /// Minimum byte count required by the current dimensions, row stride and level count.
    public var requiredByteCount: Int {
        guard width > 0, height > 0, bytesPerRow >= minimumBytesPerRow else { return 0 }
        return levelByteOffset(mipmapLevelCount)
    }

    /// Whether the dimensions, stride, level count and byte buffer are internally consistent.
    public var hasValidStorage: Bool {
        width > 0
            && height > 0
            && bytesPerRow >= minimumBytesPerRow
            && (mipmapLevelCount == 1 || bytesPerRow == minimumBytesPerRow)
            && mipmapLevelCount <= Self.fullMipmapLevelCount(width: width, height: height)
            && bytes.count >= requiredByteCount
    }

    /// Lets the renderer drop the bytes once it has them on the GPU, `read` giving them back when they are
    /// needed again (another renderer, the path tracer's atlas): for a host that keeps them elsewhere, as a
    /// file. Applies to every copy of the asset.
    public func makeReloadable(_ read: @escaping @Sendable () -> [UInt8]?) {
        storage.setReader(read)
    }

    /// Drops the bytes when ``makeReloadable(_:)`` gave a way to read them back; otherwise keeps them.
    /// The renderer calls it once it has uploaded the asset.
    public func releaseBytesIfReloadable() {
        storage.releaseIfReloadable()
    }

    /// Whether the bytes are in memory now, rather than let go to be read back.
    public var areBytesResident: Bool {
        storage.isResident
    }

    /// Number of levels in a full chain down to 1×1.
    public static func fullMipmapLevelCount(width: Int, height: Int) -> Int {
        var size = max(1, max(width, height))
        var count = 1
        while size > 1 { size >>= 1; count += 1 }
        return count
    }

    /// Returns level 0 tightly packed, copying rows only when `bytesPerRow` contains padding.
    public func makeTightlyPackedBytes() -> [UInt8]? {
        guard hasValidStorage else { return nil }
        let compactBytesPerRow = minimumBytesPerRow
        let rows = levelRowCount(0)
        let compactByteCount = compactBytesPerRow * rows
        if bytesPerRow == compactBytesPerRow {
            return Array(bytes.prefix(compactByteCount))
        }

        var compact = [UInt8](repeating: 0, count: compactByteCount)
        for row in 0..<rows {
            let sourceStart = row * bytesPerRow
            let destinationStart = row * compactBytesPerRow
            compact[destinationStart..<(destinationStart + compactBytesPerRow)] =
                bytes[sourceStart..<(sourceStart + compactBytesPerRow)]
        }
        return compact
    }
}

/// A GPU-resident texture owned by the host and sampled by materials as-is: no CPU pixels, no upload,
/// no renderer cache entry. The backend supplies the concrete type (`ExternalTextureHandle` wraps an
/// `MTLTexture` for the Metal backend); this layer only needs its identity, which is the object itself.
///
/// - Important: Raster-only and runtime-only: the path tracer's material atlas skips external
///   references (the slot falls back to the material's scalar factor) and `.amaterial`/`.ascene`
///   serialization drops them like every other non-file source. A backend that cannot sample the
///   concrete object treats the slot as unbound.
public protocol ExternalTexture: AnyObject, Sendable {
    /// Optional diagnostic name used in renderer logs.
    var sourceLabel: String? { get }
}

/// Texture input with explicit color-space intent.
///
/// Base-color/diffuse maps should normally use `.sRGB`; data maps such as normal, roughness,
/// metallic, ambient occlusion, packed ORM, and displacement/height must use `.linear` so the
/// renderer does not apply hardware sRGB decoding to non-color data.
public struct TextureReference: Hashable, Sendable {
    /// Underlying texture source kind.
    public enum Source: Sendable {
        /// Texture loaded from an image file URL.
        case file(URL)
        /// Texture supplied as in-memory pixels by a host app or procedural generator.
        case generated(TextureAsset)
        /// Persistent in-memory texture with region/slice updates and a stable reference identity.
        case dynamic(DynamicTextureAsset)
        /// A fixed frame set with a mutable selection, resolved at texture-resolution time so cycling
        /// frames is a binding change rather than a material reassignment. See ``AnimatedTextureAsset``.
        case animated(AnimatedTextureAsset)
        /// A host-owned GPU texture sampled directly (raster-only, runtime-only, identity-keyed).
        /// See ``ExternalTexture``.
        case external(any ExternalTexture)
    }

    /// Current source used to resolve texture data.
    public var source: Source {
        didSet {
            dynamicFrameSnapshot = nil
            animatedFrameIndexPin = nil
            updateIdentity()
        }
    }
    /// Encoding intent for this texture reference.
    public var colorEncoding: ColorEncoding {
        didSet { updateIdentity() }
    }

    /// Precomputed cheap identity for Set/dictionary use. Hashing and equality read these instead of
    /// rebuilding and retaining a `Source`-derived key (and comparing `URL`s) on every comparison —
    /// this type is collected into a `Set` for every visible mesh on the per-frame render hot path.
    /// Recomputed only when `source` or `colorEncoding` changes.
    private var cachedHash = 0
    private var comparisonKey = ""
    /// Immutable CPU pixels captured with a render-frame material snapshot. This payload deliberately
    /// does not participate in texture identity: every revision reuses the same renderer-owned MTLTexture
    /// allocation, while preflight uploads exactly these bytes (or their retained change-log delta).
    /// Swift Array copy-on-write makes capture O(1); producer mutation pays at most one copy per published
    /// asset generation rather than one deep copy per rendered frame.
    var dynamicFrameSnapshot: DynamicTextureAsset.FullSnapshot? = nil
    /// Frame selection captured with a render-frame material snapshot, so every consumer of one frame
    /// agrees on which animation frame it is even if the host advances the asset mid-frame. Like
    /// ``dynamicFrameSnapshot`` it deliberately does not participate in texture identity.
    var animatedFrameIndexPin: Int? = nil

    /// Compatibility accessor for file-backed references. Assigning replaces the source with `.file`.
    public var url: URL {
        get {
            switch source {
            case .file(let url):
                return url
            case .generated(let asset):
                return Self.generatedURL(for: asset)
            case .dynamic(let asset):
                return Self.dynamicURL(for: asset)
            case .animated(let asset):
                return asset.currentFrame.url
            case .external(let texture):
                return Self.externalURL(for: texture)
            }
        }
        set {
            source = .file(newValue)
        }
    }

    /// File URL when this reference is file-backed.
    public var fileURL: URL? {
        guard case .file(let url) = source else { return nil }
        return url
    }

    /// Texture asset when this reference is generated in memory.
    public var textureAsset: TextureAsset? {
        guard case .generated(let asset) = source else { return nil }
        return asset
    }

    /// Persistent dynamic texture asset when this reference is dynamically updated.
    public var dynamicTextureAsset: DynamicTextureAsset? {
        guard case .dynamic(let asset) = source else { return nil }
        return asset
    }

    /// Animated texture asset when this reference cycles a frame set.
    public var animatedTextureAsset: AnimatedTextureAsset? {
        guard case .animated(let asset) = source else { return nil }
        return asset
    }

    /// Host-owned GPU texture when this reference samples one directly. See ``ExternalTexture``.
    public var externalTexture: (any ExternalTexture)? {
        guard case .external(let texture) = source else { return nil }
        return texture
    }

    /// The reference a sampler should actually read: an animated reference resolves to its currently
    /// selected frame, everything else to itself.
    ///
    /// - Important: This is the *content* view, not the identity view. Renderer caches and material
    ///   identity keep using the animated reference itself, which is stable across frame changes; only
    ///   texture resolution and atlas slot lookup follow the selection.
    public var resolvedFrame: TextureReference {
        guard case .animated(let asset) = source else { return self }
        return asset.frames[animatedFrameIndexPin ?? asset.frameIndex]
    }

    /// Every reference this one can resolve to — the whole frame set for an animated reference, or just
    /// itself. Renderer caches use this to keep every frame resident, so selecting one is never an upload.
    public var residentFrames: [TextureReference] {
        guard case .animated(let asset) = source else { return [self] }
        return asset.frames
    }

    /// Creates a file-backed texture reference.
    public init(url: URL, colorEncoding: ColorEncoding = .sRGB) {
        self.source = .file(url)
        self.colorEncoding = colorEncoding
        updateIdentity()
    }

    /// Creates a texture reference from an explicit source.
    public init(source: Source, colorEncoding: ColorEncoding = .sRGB) {
        self.source = source
        self.colorEncoding = colorEncoding
        updateIdentity()
    }

    /// Creates a file-backed texture reference.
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

    /// Creates a stable reference to an animated frame set whose selection is resolved when the texture
    /// is resolved. See ``AnimatedTextureAsset`` for why the selection lives on the asset rather than on
    /// the material.
    public static func animated(
        _ asset: AnimatedTextureAsset,
        colorEncoding: ColorEncoding = .sRGB
    ) -> TextureReference {
        TextureReference(source: .animated(asset), colorEncoding: colorEncoding)
    }

    /// Creates a stable reference to persistent, region-updatable texture storage.
    public static func dynamic(
        _ asset: DynamicTextureAsset,
        colorEncoding: ColorEncoding = .sRGB
    ) -> TextureReference {
        TextureReference(source: .dynamic(asset), colorEncoding: colorEncoding)
    }

    /// Creates a reference that samples a host-owned GPU texture directly — for the Metal backend an
    /// `ExternalTextureHandle`, typically wrapping a `RenderViewSurface.colorTexture`.
    ///
    /// The reference's identity is the handle object: rebinding the same handle is a cache-neutral
    /// no-op, while a new handle (even around the same texture) reads as a new texture reference.
    /// `colorEncoding` is informational for this source — the sampler decodes according to the
    /// texture's own pixel format.
    ///
    /// - Important: Raster-only and runtime-only. The path tracer's atlas skips this slot (scalar
    ///   factor fallback), and `.amaterial`/`.ascene` serialization drops it.
    public static func external(
        _ texture: any ExternalTexture,
        colorEncoding: ColorEncoding = .sRGB
    ) -> TextureReference {
        TextureReference(source: .external(texture), colorEncoding: colorEncoding)
    }

    /// Pins a dynamic reference to the revision visible while its owning render snapshot is captured.
    /// An already pinned reference stays pinned so composing snapshots cannot silently advance it.
    func pinDynamicTextureForRenderFrame() -> TextureReference {
        switch source {
        case .dynamic(let asset):
            guard dynamicFrameSnapshot == nil else { return self }
            var pinned = self
            pinned.dynamicFrameSnapshot = asset.fullSnapshot()
            return pinned
        case .animated(let asset):
            guard animatedFrameIndexPin == nil else { return self }
            var pinned = self
            pinned.animatedFrameIndexPin = asset.frameIndex
            return pinned
        case .file, .generated, .external:
            return self
        }
    }

    /// Allocation/cache identity without frame-owned historical pixels.
    ///
    /// ``TextureReference`` equality deliberately ignores ``dynamicFrameSnapshot``. Long-lived maps
    /// must therefore store this normalized form; otherwise a dictionary key can retain a whole old
    /// cloud generation even though every lookup compares equal without it.
    /// The revision (dynamic) or frame (animated) this reference was pinned at; `nil` when unpinned or
    /// frame-invariant.
    var frameStamp: UInt64? {
        if let snapshot = dynamicFrameSnapshot { return snapshot.revision }
        return animatedFrameIndexPin.map { UInt64($0) }
    }

    /// Whether a pinned reference still shows its texture's current revision or frame (always true
    /// for frame-invariant sources).
    var isCurrentFramePin: Bool {
        switch source {
        case .dynamic(let asset): return dynamicFrameSnapshot?.revision == asset.revision
        case .animated(let asset): return animatedFrameIndexPin == asset.frameIndex
        case .file, .generated, .external: return true
        }
    }

    /// Whether a frame capture of this reference is the reference itself: file, generated and external
    /// sources have no frame-varying revision or frame selection to pin (see
    /// ``pinDynamicTextureForRenderFrame()``).
    var isFrameInvariant: Bool {
        switch source {
        case .file, .generated, .external: return true
        case .dynamic, .animated: return false
        }
    }

    var unpinnedIdentity: TextureReference {
        guard dynamicFrameSnapshot != nil || animatedFrameIndexPin != nil else { return self }
        var identity = self
        identity.dynamicFrameSnapshot = nil
        identity.animatedFrameIndexPin = nil
        return identity
    }

    /// Compares references by their precomputed source identity and encoding.
    public static func == (lhs: TextureReference, rhs: TextureReference) -> Bool {
        lhs.cachedHash == rhs.cachedHash
            && lhs.colorEncoding == rhs.colorEncoding
            && lhs.comparisonKey == rhs.comparisonKey
    }

    /// Hashes the precomputed source identity.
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
            comparisonKey = "g:\(asset.id.uuidString):\(asset.revision):\(asset.width)x\(asset.height):\(asset.pixelFormat):\(asset.bytesPerRow):\(asset.mipmapLevelCount):\(asset.channelSwizzle)"
        case .dynamic(let asset):
            comparisonKey = "d:\(asset.id.uuidString):\(asset.width)x\(asset.height)x\(asset.arrayLength):\(asset.pixelFormat):\(asset.mipmapped)"
        case .animated(let asset):
            // Deliberately excludes the selected frame: identity must stay stable while the animation
            // runs, or advancing a frame would read as a material replacement.
            comparisonKey = "a:\(asset.id.uuidString):\(asset.frameCount)"
        case .external(let texture):
            // Identity of the handle object, never of its pixels: the GPU content may change every
            // frame without any CPU-visible revision, and sampling reads it live.
            comparisonKey = "x:" + Self.externalIdentity(for: texture)
        }
        var hasher = Hasher()
        hasher.combine(comparisonKey)
        hasher.combine(colorEncoding)
        cachedHash = hasher.finalize()
    }

    private static func generatedURL(for asset: TextureAsset) -> URL {
        URL(string: "atomic-generated-texture://\(asset.id.uuidString)/\(asset.revision)")!
    }

    private static func dynamicURL(for asset: DynamicTextureAsset) -> URL {
        URL(string: "atomic-dynamic-texture://\(asset.id.uuidString)")!
    }

    private static func externalURL(for texture: any ExternalTexture) -> URL {
        URL(string: "atomic-external-texture://\(externalIdentity(for: texture))")!
    }

    /// Stable, process-local hexadecimal identity of a handle object.
    private static func externalIdentity(for texture: any ExternalTexture) -> String {
        String(UInt(bitPattern: Int(bitPattern: ObjectIdentifier(texture))), radix: 16)
    }
}

/// Snapshot-content identity used by renderers whose cached output must rebuild when dynamic pixels
/// advance. `TextureReference` itself deliberately remains allocation-stable so realtime Metal resource
/// pools reuse their MTLTexture objects across revisions; this parallel key adds the captured revision
/// without changing that allocation contract.
struct TextureReferenceContentKey: Hashable, Sendable {
    let reference: TextureReference
    let dynamicRevision: UInt64?
    /// Selected animation frame for an ``AnimatedTextureAsset`` reference. Carried here rather than in
    /// the reference's identity for the same reason as `dynamicRevision`: the allocation stays stable
    /// while the content it presents advances.
    let animationFrameIndex: Int?

    init(_ reference: TextureReference) {
        self.reference = reference.unpinnedIdentity
        switch reference.source {
        case .dynamic(let asset):
            self.dynamicRevision = reference.dynamicFrameSnapshot?.revision ?? asset.revision
            self.animationFrameIndex = nil
        case .animated(let asset):
            self.dynamicRevision = nil
            self.animationFrameIndex = reference.animatedFrameIndexPin ?? asset.frameIndex
        case .file, .generated, .external:
            self.dynamicRevision = nil
            self.animationFrameIndex = nil
        }
    }
}

extension TextureReference {
    var contentKey: TextureReferenceContentKey { TextureReferenceContentKey(self) }
}

/// A per-material UV remap applied to texture lookups: `uv * scale + offset` (tiling and offset).
public struct MaterialUVTransform: Sendable, Equatable {
    /// UV offset applied after scale.
    public var offset: Vector2
    /// UV scale/tiling factor.
    public var scale: Vector2
    /// Radians the maps of ``MaterialTextureMapping/worldTriplanar`` turn about the vertical on faces that look up
    /// or down: a floor laid at an angle. Their u then runs along `(cos, sin)` of it in world (x, z) instead of
    /// along x, before scale and offset. Faces that look sideways, and the other mappings, ignore it.
    public var horizontalRotation: Float

    /// Creates a UV transform.
    public init(
        offset: Vector2 = .zero,
        scale: Vector2 = Vector2(1, 1),
        horizontalRotation: Float = 0
    ) {
        self.offset = offset
        self.scale = scale
        self.horizontalRotation = horizontalRotation
    }
}

/// Scalar multipliers applied on top of a ``TextureMaterial``'s sampled data maps (roughness,
/// metallic, AO), plus the shader-only displacement height scale.
public struct MaterialTextureFactors: Sendable, Equatable {
    /// Scalar multiplier for sampled or authored roughness.
    public var roughness: Float {
        didSet { roughness = max(0, roughness) }
    }
    /// Scalar multiplier for sampled or authored metallic.
    public var metallic: Float {
        didSet { metallic = max(0, metallic) }
    }
    /// Scalar multiplier for ambient occlusion contribution.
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

    /// Creates sanitized texture-factor settings.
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

/// Fixed-size value block passed to a registered ``ShaderMaterial`` fragment function.
///
/// The Metal ABI mirrors this as `ShaderMaterialParameters` in `ShaderCommon.h`. It is intentionally
/// a small fixed block rather than a dictionary so raster draws can bind it with `setFragmentBytes`
/// without heap work or runtime reflection. Host apps should document their own vector layout per
/// shader ID.
public struct ShaderMaterialParameters: Sendable, Equatable {
    /// Maximum `float4` parameter vectors uploaded for one shader material.
    public static let maximumVectorCount = 16

    /// User-defined vector slot 0.
    public var vector0: SIMD4<Float>
    /// User-defined vector slot 1.
    public var vector1: SIMD4<Float>
    /// User-defined vector slot 2.
    public var vector2: SIMD4<Float>
    /// User-defined vector slot 3.
    public var vector3: SIMD4<Float>
    /// User-defined vector slot 4.
    public var vector4: SIMD4<Float>
    /// User-defined vector slot 5.
    public var vector5: SIMD4<Float>
    /// User-defined vector slot 6.
    public var vector6: SIMD4<Float>
    /// User-defined vector slot 7.
    public var vector7: SIMD4<Float>
    /// User-defined vector slot 8.
    public var vector8: SIMD4<Float>
    /// User-defined vector slot 9.
    public var vector9: SIMD4<Float>
    /// User-defined vector slot 10.
    public var vector10: SIMD4<Float>
    /// User-defined vector slot 11.
    public var vector11: SIMD4<Float>
    /// User-defined vector slot 12.
    public var vector12: SIMD4<Float>
    /// User-defined vector slot 13.
    public var vector13: SIMD4<Float>
    /// User-defined vector slot 14.
    public var vector14: SIMD4<Float>
    /// User-defined vector slot 15.
    public var vector15: SIMD4<Float>

    /// Creates a parameter block from up to ``maximumVectorCount`` `float4` values. Missing slots are
    /// zero-filled; extra values are ignored.
    public init(_ vectors: [SIMD4<Float>] = []) {
        var padded = Array(vectors.prefix(Self.maximumVectorCount))
        while padded.count < Self.maximumVectorCount {
            padded.append(.zero)
        }
        self.vector0 = Self.sanitized(padded[0])
        self.vector1 = Self.sanitized(padded[1])
        self.vector2 = Self.sanitized(padded[2])
        self.vector3 = Self.sanitized(padded[3])
        self.vector4 = Self.sanitized(padded[4])
        self.vector5 = Self.sanitized(padded[5])
        self.vector6 = Self.sanitized(padded[6])
        self.vector7 = Self.sanitized(padded[7])
        self.vector8 = Self.sanitized(padded[8])
        self.vector9 = Self.sanitized(padded[9])
        self.vector10 = Self.sanitized(padded[10])
        self.vector11 = Self.sanitized(padded[11])
        self.vector12 = Self.sanitized(padded[12])
        self.vector13 = Self.sanitized(padded[13])
        self.vector14 = Self.sanitized(padded[14])
        self.vector15 = Self.sanitized(padded[15])
    }

    /// Array view of the fixed parameter slots.
    public var vectors: [SIMD4<Float>] {
        get {
            [vector0, vector1, vector2, vector3, vector4, vector5, vector6, vector7,
             vector8, vector9, vector10, vector11, vector12, vector13, vector14, vector15]
        }
        set { self = ShaderMaterialParameters(newValue) }
    }

    /// Reads or writes a parameter vector by slot. Out-of-range reads return zero; out-of-range writes
    /// are ignored so host-side editor tools can clamp UI dynamically without trapping.
    public subscript(index: Int) -> SIMD4<Float> {
        get {
            switch index {
            case 0: return vector0
            case 1: return vector1
            case 2: return vector2
            case 3: return vector3
            case 4: return vector4
            case 5: return vector5
            case 6: return vector6
            case 7: return vector7
            case 8: return vector8
            case 9: return vector9
            case 10: return vector10
            case 11: return vector11
            case 12: return vector12
            case 13: return vector13
            case 14: return vector14
            case 15: return vector15
            default: return .zero
            }
        }
        set {
            let value = Self.sanitized(newValue)
            switch index {
            case 0: vector0 = value
            case 1: vector1 = value
            case 2: vector2 = value
            case 3: vector3 = value
            case 4: vector4 = value
            case 5: vector5 = value
            case 6: vector6 = value
            case 7: vector7 = value
            case 8: vector8 = value
            case 9: vector9 = value
            case 10: vector10 = value
            case 11: vector11 = value
            case 12: vector12 = value
            case 13: vector13 = value
            case 14: vector14 = value
            case 15: vector15 = value
            default: break
            }
        }
    }

    private static func sanitized(_ value: SIMD4<Float>) -> SIMD4<Float> {
        SIMD4<Float>(
            value.x.isFinite ? value.x : 0,
            value.y.isFinite ? value.y : 0,
            value.z.isFinite ? value.z : 0,
            value.w.isFinite ? value.w : 0
        )
    }
}

/// A shared procedural finish evaluated by a raster fragment and by both GPU path tracers.
/// UV and UV1.y encode a part-space position in metres (depth biased by 8). Vertex colour
/// carries the panel coordinates and tag.
public enum PanelSurface: String, Sendable, Codable {
    /// A normal/height atlas and a woven swatch in the first two linear texture slots.
    case woven
    /// Analytic grain and gathered seams around a diamond lattice.
    case tufted
}

/// Custom raster shader material with an optional shared procedural finish.
///
/// `ShaderMaterial` stores engine-owned data only: a stable shader ID, fixed-size parameter vectors,
/// optional texture references, culling, and a standard fallback surface. The Metal backend executes
/// custom code only after a host registers a matching ``MetalShaderMaterialDefinition`` with
/// ``MetalRenderer/registerShaderMaterial(_:)``. Non-Metal renderers, RT/PT paths, shadow/depth
/// passes, and unregistered shader IDs normally use ``fallbackSurface``. Traced paths prefer
/// ``nonRasterFallback`` and then ``baked``. If both are absent the path tracer evaluates
/// ``panelSurface`` when set. A bake also replaces the fragment in raster rendering.
///
/// - Important: Do not store raw Metal objects or shader source strings in the material. Register
///   compiled Metal functions on the renderer and keep the material as serializable scene data.
public final class ShaderMaterial: Material {
    /// Maximum number of ``textures``, which the fragment function reads at texture slots 18...21. For more,
    /// use ``inputs``.
    public static let maximumTextureCount = 4

    /// Bumped by every stored-property change, so the renderer can reuse this material's captured
    /// raster snapshot across frames until the material changes (see `RasterMaterialCaptureCache`).
    /// A change inside ``baked`` or ``nonRasterFallback`` bumps theirs, not this one.
    private(set) var captureRevision: UInt64 = 0

    /// Stable ID used to look up a renderer-registered shader definition.
    public var shaderID: String {
        didSet { captureRevision &+= 1 }
    }
    /// Fixed parameter payload uploaded to the fragment function at buffer slot 5.
    public var parameters: ShaderMaterialParameters {
        didSet { captureRevision &+= 1 }
    }
    /// Opt in to the matching panel evaluator from AtomicPanelSurface.h at traced hits.
    /// Vector 0 carries linear dye RGB and woven parallax strength. Explicit textured
    /// fallbacks and bakes take precedence. Nil keeps the standard fallback.
    public var panelSurface: PanelSurface? {
        didSet { captureRevision &+= 1 }
    }
    /// Custom texture references uploaded to texture slots 18...21.
    public var textures: [TextureReference] {
        didSet {
            textures = Array(textures.prefix(Self.maximumTextureCount))
            captureRevision &+= 1
        }
    }
    /// Textures and numbers the fragment function reads by name, from its struct at `buffer(6)`. Use them for
    /// more than ``maximumTextureCount`` textures, or when parts of a surface are written apart. Works beside
    /// ``textures`` and ``parameters``. Empty by default. Raster only, like both of them.
    public var inputs: ShaderMaterialInputs {
        didSet { captureRevision &+= 1 }
    }
    /// Standard surface used by RT/PT paths, depth/shadow passes, and unregistered shader IDs.
    public var fallbackSurface: SurfaceProperties {
        didSet { captureRevision &+= 1 }
    }
    /// Whether the fallback surface emits and ignores lighting.
    public var fallbackIsEmissive: Bool {
        didSet { captureRevision &+= 1 }
    }
    /// Whether scene lights affect the fallback surface.
    public var fallbackLightingEnabled: Bool {
        didSet { captureRevision &+= 1 }
    }
    /// Whether vertex colours modulate the fallback surface.
    public var fallbackUsesVertexColor: Bool {
        didSet { captureRevision &+= 1 }
    }
    /// Optional textured stand-in for render paths that cannot run the raster fragment: the path
    /// tracer, ray-traced passes, and CPU acceleration structures snapshot this material instead of
    /// the scalar ``fallbackSurface`` — typically PBR maps baked from the same procedural shader, so a
    /// path-traced frame keeps its pattern instead of a flat colour.
    ///
    /// The realtime raster path ignores it: a registered shader draws its fragment, and an
    /// unregistered shader ID, depth, and shadow passes keep using ``fallbackSurface``. When set, the
    /// non-raster paths also take their cull mode from this material, so keep the two in agreement.
    /// Nil (the default) preserves the scalar-fallback behaviour.
    public var nonRasterFallback: TextureMaterial? {
        didSet { captureRevision &+= 1 }
    }
    /// A textured bake of this material, drawn instead of its fragment wherever it is set: the
    /// realtime raster path and, unless ``nonRasterFallback`` names another, the path tracer and
    /// ray-traced passes. Set it when a bake of the shader lands; the next frame draws it without the
    /// scene changing, and nil goes back to the fragment. Keep its cull mode the material's.
    public var baked: TextureMaterial? {
        didSet { captureRevision &+= 1 }
    }
    /// Raster blending policy used when a registered shader fragment is available.
    public var rasterBlendMode: ShaderMaterialRasterBlendMode {
        didSet { captureRevision &+= 1 }
    }
    /// Face culling mode for raster, depth, and shadow passes.
    public var cullMode: MaterialCullMode {
        didSet { captureRevision &+= 1 }
    }
    /// Opt-in reduced-resolution + temporal reconstruction for this material's raster draw.
    /// `nil` (default) renders at full native resolution, unchanged. Only meaningful for transparent
    /// draws in the first slice. Generic host-flag — see `RendererReducedResolutionSettings`.
    public var reducedResolution: RendererReducedResolutionSettings? {
        didSet { captureRevision &+= 1 }
    }

    /// Creates a custom shader material with a standard fallback surface.
    public init(
        shaderID: String,
        parameters: ShaderMaterialParameters = ShaderMaterialParameters(),
        textures: [TextureReference] = [],
        inputs: ShaderMaterialInputs = ShaderMaterialInputs(),
        fallbackSurface: SurfaceProperties = SurfaceProperties(),
        fallbackIsEmissive: Bool = false,
        fallbackLightingEnabled: Bool = true,
        fallbackUsesVertexColor: Bool = false,
        nonRasterFallback: TextureMaterial? = nil,
        baked: TextureMaterial? = nil,
        rasterBlendMode: ShaderMaterialRasterBlendMode = .fallbackSurface,
        cullMode: MaterialCullMode = .back,
        reducedResolution: RendererReducedResolutionSettings? = nil
    ) {
        self.shaderID = shaderID
        self.parameters = parameters
        self.textures = Array(textures.prefix(Self.maximumTextureCount))
        self.inputs = inputs
        self.fallbackSurface = fallbackSurface
        self.fallbackIsEmissive = fallbackIsEmissive
        self.fallbackLightingEnabled = fallbackLightingEnabled
        self.fallbackUsesVertexColor = fallbackUsesVertexColor
        self.nonRasterFallback = nonRasterFallback
        self.baked = baked
        self.rasterBlendMode = rasterBlendMode
        self.cullMode = cullMode
        self.reducedResolution = reducedResolution
    }

    var rasterTransmission: Float {
        switch rasterBlendMode {
        case .fallbackSurface:
            return fallbackSurface.transmission
        case .opaque:
            return 0
        case .alphaBlend:
            return 1
        }
    }
}

struct MaterialUniforms {
    var color: SIMD4<Float>
    var flags: SIMD4<Float> // x=hasDiffuse, y=hasSpecular, z=hasNormal (2 = two-channel: rebuild Z), w=lightingEnabled
    var extra: SIMD4<Float> // x=isEmissive, y=usesVertexColor, z=hasRoughness, w=hasMetallic
    var surface: SIMD4<Float> // x=roughness, y=metallic, z=specularStrength, w=shininess
    var emission: SIMD4<Float> // rgb=linear emission color, w=strength
    var clearcoat: SIMD4<Float> // x=amount, y=roughness, z=unlit dynamic-light overlay enabled (0/1), w=overlay N·L influence [0,1]
    var sheen: SIMD4<Float> // rgb=linear tint, w=amount
    var anisotropy: SIMD4<Float> // x=amount, y=rotation radians, z=sheen roughness, w=texture mapping (MaterialTextureMapping)
    var subsurface: SIMD4<Float> // rgb=linear scattering color, w=amount
    var transmissionOptions: SIMD4<Float> // x=ior, y=thickness, z=attenuation distance, w=subsurface radius (m)
    var attenuation: SIMD4<Float> // rgb=linear attenuation color, w=the draw's lighting channels (LightingChannels.shaderValue; 0 = every channel)
    var textureOptions: SIMD4<Float> // x=hasAmbientOcclusion, y=hasORM, z=hasDisplacement, w=transmission
    var uvTransform: SIMD4<Float> // xy=offset, zw=scale
    var textureFactors: SIMD4<Float> // x=roughness, y=metallic, z=aoStrength, w=displacementScale
    var procedural: SIMD4<Float> // grid: x=enabled, y=spacing, z=major interval, w=reserved; portal-backdrop draws: projection params (x=up axis, y=up scale, z=uv scale)
    var gridMinorColorAlpha: SIMD4<Float>
    var gridMajorColorAlpha: SIMD4<Float>
    var gridXAxisColorAlpha: SIMD4<Float>
    var gridZAxisColorAlpha: SIMD4<Float>
    var gridLineOptions: SIMD4<Float> // x=minor px, y=major px, z=axis px, w=reserved
    var gridFade: SIMD4<Float> // grid: x=start distance, y=end distance, zw=reserved; portal-backdrop draws: animation clock (x=time source 0 renderer/1 manual, y=manual phase seconds)
    var backdropOptions: SIMD4<Float> // x=enabled, y=projection, z=depth behavior, w=layer count
    var backdropLayer0Transform: SIMD4<Float> // xy=offset, zw=scale
    var backdropLayer0ScrollOpacity: SIMD4<Float> // xy=scroll velocity, z=opacity, w=has texture
    var backdropLayer1Transform: SIMD4<Float> // xy=offset, zw=scale
    var backdropLayer1ScrollOpacity: SIMD4<Float> // xy=scroll velocity, z=opacity, w=has texture
    var emissionTextureOptions: SIMD4<Float> // x=has emission texture, y=baked-lighting layer count [0,4], z=emission daylight suppression, w=diffuse roughness (0 = Lambert; TextureMaterial.diffuseRoughness)
    var lightLayerWeights: SIMD4<Float> // per-layer scalar weights for the baked-lighting layers (x=layer0 … w=layer3)
    // x=opacity cutout threshold (0=off), y=has dedicated opacity map (texture 30, read .r),
    // z=has subsurface mask (texture 31, read .r), w=reserved
    var alphaMask: SIMD4<Float>
    var horizontalTurn: SIMD4<Float> // xy=cos, sin of the turn of world-triplanar maps on up-facing faces (MaterialUVTransform.horizontalRotation), zw=reserved
    /// The draw's place in the scene lightmap: atlas uv = uv1 × xy + zw; zero when it reads none. Set per
    /// draw by the material binder, like the lighting channels. Appended.
    var lightmap: SIMD4<Float> = .zero

    static func surface(
        color: Vector3 = Vector3(1, 1, 1),
        colorEncoding: ColorEncoding = .sRGB,
        roughness: Float? = nil,
        metallic: Float = 0,
        hasDiffuseTexture: Bool = false,
        hasSpecularTexture: Bool = false,
        hasNormalTexture: Bool = false,
        normalTextureIsTwoChannel: Bool = false,
        hasRoughnessTexture: Bool = false,
        hasMetallicTexture: Bool = false,
        hasAmbientOcclusionTexture: Bool = false,
        hasOcclusionRoughnessMetallicTexture: Bool = false,
        hasDisplacementTexture: Bool = false,
        hasEmissionTexture: Bool = false,
        lightmapLayerCount: Int = 0,
        lightLayerWeights: SIMD4<Float> = SIMD4<Float>(repeating: 1),
        uvTransform: MaterialUVTransform = MaterialUVTransform(),
        textureFactors: MaterialTextureFactors = MaterialTextureFactors(),
        lightingEnabled: Bool = true,
        isEmissive: Bool = false,
        usesVertexColor: Bool = false,
        specularStrength: Float = 0.5,
        shininess: Float? = nil,
        emissionColor: Vector3 = Vector3(0, 0, 0),
        emissionStrength: Float = 0,
        emissionKeyLightSuppression: Float = 0,
        dynamicLightOverlay: DynamicLightOverlay = .disabled,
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
        opacityThreshold: Float = 0,
        blendMode: SurfaceBlendMode = .opaque,
        hasOpacityTexture: Bool = false,
        hasSubsurfaceTexture: Bool = false,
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
                hasNormalTexture ? (normalTextureIsTwoChannel ? 2.0 : 1.0) : 0.0,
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
            // Overlay lanes are zero while disabled so a material without the overlay stays
            // byte-identical to the pre-feature uniform encoding (ShaderAlignmentTests pins this).
            clearcoat: SIMD4<Float>(
                max(0, min(1, clearcoat)),
                max(SurfaceProperties.minimumRoughness, min(1, clearcoatRoughness)),
                dynamicLightOverlay.isEnabled ? 1.0 : 0.0,
                dynamicLightOverlay.isEnabled ? max(0, min(1, dynamicLightOverlay.normalInfluence)) : 0.0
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
                subsurfaceRadius.isFinite ? max(subsurfaceRadius, 0) : 0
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
            emissionTextureOptions: SIMD4<Float>(
                hasEmissionTexture ? 1 : 0,
                Float(max(0, min(MaterialUniforms.maximumLightLayerCount, lightmapLayerCount))),
                max(0, min(1, emissionKeyLightSuppression)),
                0
            ),
            lightLayerWeights: lightLayerWeights,
            // Zero while the cutout is off, so a material without a threshold encodes exactly as it
            // did before the channel existed (pinned by ShaderAlignmentTests).
            alphaMask: SIMD4<Float>(
                max(0, min(1, opacityThreshold)),
                hasOpacityTexture ? 1 : 0,
                hasSubsurfaceTexture ? 1 : 0,
                blendMode == .opaque ? 0 : 1
            ),
            horizontalTurn: horizontalTurn(uvTransform.horizontalRotation)
        )
    }

    /// The cosine and sine of `radians`, a turn of none for one that is not finite: worked out once a draw, not
    /// once a pixel.
    private static func horizontalTurn(_ radians: Float) -> SIMD4<Float> {
        guard radians.isFinite, radians != 0 else { return SIMD4<Float>(1, 0, 0, 0) }
        return SIMD4<Float>(cos(radians), sin(radians), 0, 0)
    }

    /// Maximum number of weighted baked-lighting layers a ``TextureMaterial`` composes over its base
    /// colour. Fixed small constant so the weights fit one `float4` GPU register and the fragment
    /// shader can unroll the layer loop.
    static let maximumLightLayerCount = 4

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
            // Portal-backdrop draws reuse the (otherwise grid-only) `procedural` lane for projection
            // parameters — safe because the portal branch returns before the grid is ever evaluated.
            procedural: material.projection.shaderParameters,
            gridMinorColorAlpha: .zero,
            gridMajorColorAlpha: .zero,
            gridXAxisColorAlpha: .zero,
            gridZAxisColorAlpha: .zero,
            gridLineOptions: .zero,
            // Portal-backdrop draws reuse the (otherwise grid-only) `gridFade` lane for the
            // animation clock: x = time source (0 renderer / 1 manual), y = manual phase seconds.
            gridFade: SIMD4<Float>(
                material.timeSource == .manual ? 1 : 0,
                material.animationPhase,
                0,
                0
            ),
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
            emissionTextureOptions: .zero,
            lightLayerWeights: SIMD4<Float>(repeating: 1),
            // A portal backdrop is never alpha-cutout: it returns from the forward shader before the
            // test and has no base-colour alpha of its own.
            alphaMask: .zero,
            horizontalTurn: SIMD4<Float>(1, 0, 0, 0)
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
    /// Bumped by every stored-property change, so the renderer can reuse this material's captured
    /// raster snapshot across frames until the material changes (see `RasterMaterialCaptureCache`).
    private(set) var captureRevision: UInt64 = 0
    /// Complete scalar surface parameter set used by this material.
    public var surface: SurfaceProperties {
        didSet { captureRevision &+= 1 }
    }
    /// Base-colour texture, normally sRGB encoded.
    public var diffuseTexture: TextureReference? {
        didSet { captureRevision &+= 1 }
    }
    /// Specular texture, normally linear encoded.
    public var specularTexture: TextureReference? {
        didSet { captureRevision &+= 1 }
    }
    /// Tangent-space normal map, linear encoded. Realtime raster uses the mesh's authored
    /// ``Vertex/tangent`` where it has one, and elsewhere derives the frame from position/UV
    /// derivatives (mirrored UVs supported). Constant UVs with no finite tangent directions and no
    /// authored tangent retain the geometric normal; they cannot express mapped surface relief.
    public var normalTexture: TextureReference? {
        didSet { captureRevision &+= 1 }
    }
    /// Roughness map, linear encoded.
    public var roughnessTexture: TextureReference? {
        didSet { captureRevision &+= 1 }
    }
    /// Metallic map, linear encoded.
    public var metallicTexture: TextureReference? {
        didSet { captureRevision &+= 1 }
    }
    /// Ambient occlusion map, linear encoded.
    public var ambientOcclusionTexture: TextureReference? {
        didSet { captureRevision &+= 1 }
    }
    /// Packed occlusion/roughness/metallic map (R=AO, G=roughness, B=metallic).
    public var occlusionRoughnessMetallicTexture: TextureReference? {
        didSet { captureRevision &+= 1 }
    }
    /// Linear RGB multiplier for explicit emission. Final emission is
    /// `emissionTexture.rgb * surface.emissionColor * surface.emissionStrength`; when nil, the
    /// multiplier is white and existing uniform emission behavior is preserved.
    public var emissionTexture: TextureReference? {
        didSet { captureRevision &+= 1 }
    }
    /// Base baked-lighting layer (layer 0) sampled by the mesh's secondary UV (`Vertex.uv1`) and
    /// composed onto the albedo. With lighting disabled this gives a baked-lit look (e.g. an imported
    /// baked-lighting atlas) without baking the lighting into the diffuse atlas. `nil` disables all
    /// baked-lighting layers.
    ///
    /// This is layer 0 of the weighted baked-lighting stack: the material composes up to
    /// ``maximumLightLayerCount`` layers (this texture plus ``lightmapLayerTextures``), each scaled by
    /// the matching entry of ``lightLayerWeights`` before the sum modulates the base colour. A single
    /// layer with weight 1 is byte-identical to the pre-layers behaviour.
    ///
    /// - Note: Raster-only (the path tracer resolves the weighted layers at accumulation start; see
    ///   ``lightLayerWeights``). Round-trips through `.ascene`, `.amaterial`, and `.amesh` (with the
    ///   second UV); ModelIO model import does not yet read a second UV set.
    public var lightmapTexture: TextureReference? {
        didSet { captureRevision &+= 1 }
    }
    /// Additional baked-lighting layers (layers 1…``maximumLightLayerCount``-1), sampled by the same
    /// secondary UV as ``lightmapTexture`` and each scaled by the matching ``lightLayerWeights`` entry.
    /// Entries past ``maximumLightLayerCount``-1 are ignored. Empty (default) means a single layer.
    ///
    /// - Note: Layers are only composed when ``lightmapTexture`` (layer 0) is set; a `nil` layer 0
    ///   disables the whole stack regardless of this array.
    /// - Note: Runtime-only. Layer 0 (``lightmapTexture``) round-trips through `.amaterial`/`.ascene`;
    ///   these extra layers and ``lightLayerWeights`` are host-assigned at construction and animated at
    ///   runtime, so they are not serialized.
    public var lightmapLayerTextures: [TextureReference] {
        didSet { captureRevision &+= 1 }
    }
    /// Per-layer scalar weights for the baked-lighting stack (`[0]`=layer0 … `[3]`=layer3). Each weight
    /// multiplies its layer's sampled colour before the layers are summed and modulate the base colour.
    ///
    /// Mutating these weights on a live material is a cheap per-frame uniform update: it does **not**
    /// reassign the material, so it does not bump the owning node's content revision, does not rebuild
    /// the render index, and does not re-upload any texture. Fewer than ``maximumLightLayerCount``
    /// entries leave the remaining layers at weight 1; extra entries are ignored.
    ///
    /// - Important: In the path tracer the weights are resolved at accumulation start; changing a weight
    ///   is an explicit, bounded accumulation invalidation (a new frame key), not a silent no-op.
    public var lightLayerWeights: [Float] {
        didSet { captureRevision &+= 1 }
    }
    /// Height/displacement map used by shader-only parallax/bump effects.
    public var displacementTexture: TextureReference? {
        didSet { captureRevision &+= 1 }
    }
    /// Optional dedicated alpha-cutout mask, linear (non-colour) encoded and sampled from its **red**
    /// channel — the engine's convention for scalar data maps.
    ///
    /// Only consulted when ``SurfaceProperties/opacityThreshold`` is positive. When `nil` (default)
    /// the cutout reads the alpha of ``diffuseTexture`` instead, which is what glTF `MASK` materials
    /// and USD `opacityThreshold` surfaces normally want. Bind this only when the mask lives in a
    /// separate file from the base colour.
    public var opacityTexture: TextureReference? {
        didSet { captureRevision &+= 1 }
    }
    /// Optional subsurface mask, linear (non-colour) encoded and sampled from its **red** channel:
    /// the per-texel weight of ``SurfaceProperties/subsurface``. 0 removes scattering, 1 keeps the
    /// scalar amount.
    ///
    /// Use it when one texture covers both scattering and non-scattering surface — bare skin and
    /// cloth in one outfit texture, say. Only consulted (and only uploaded) when
    /// ``SurfaceProperties/subsurface`` is positive; `nil` (default) scatters uniformly, exactly as
    /// before the map existed.
    public var subsurfaceTexture: TextureReference? {
        didSet { captureRevision &+= 1 }
    }
    /// Tiling/offset applied to all texture lookups.
    public var uvTransform: MaterialUVTransform {
        didSet { captureRevision &+= 1 }
    }
    /// How the maps are laid onto the surface: through UVs (the default) or triplanar in world space.
    public var textureMapping: MaterialTextureMapping = .uv {
        didSet { captureRevision &+= 1 }
    }
    /// How rough the diffuse reflection is, `0...1`: 0 is Lambert; above it the realtime raster scatters light as a
    /// rough surface does (energy-preserving Oren-Nayar, OpenPBR's EON), lighter towards the light and darker
    /// where light grazes, scaled by the sampled roughness. Relief finer than a pixel (cloth's pebbles and loops,
    /// whose normals the mips flatten) keeps its look from afar that way. Ignored by the path tracer.
    public var diffuseRoughness: Float = 0 {
        didSet {
            diffuseRoughness = max(0, min(1, diffuseRoughness))
            captureRevision &+= 1
        }
    }
    /// The linear mean of ``diffuseTexture``, where it is known (a bake knows it): what stands for the map in
    /// tracers that sample none — light probes, the reflections' ray-traced fallback — and in the path tracer
    /// until the map is resident. Nil lets the renderer read the mean from a file-backed map itself (a small
    /// thumbnail, once per file); other sources (generated, dynamic, animated, external) then fall back to the
    /// surface's colour alone. Set it when the mean is known or the map is not a file.
    public var meanDiffuseColor: Vector3? {
        didSet { captureRevision &+= 1 }
    }
    /// Scalar multipliers over the sampled data maps (and displacement height).
    public var textureFactors: MaterialTextureFactors {
        didSet { captureRevision &+= 1 }
    }
    /// Whether scene lights affect this material.
    public var lightingEnabled: Bool {
        didSet { captureRevision &+= 1 }
    }
    /// Whether vertex colours modulate the material.
    public var usesVertexColor: Bool {
        didSet { captureRevision &+= 1 }
    }
    /// Face culling mode for this material.
    public var cullMode: MaterialCullMode {
        didSet { captureRevision &+= 1 }
    }
    /// How the raster path filters every map of this material. ``MaterialTextureFiltering/linear``
    /// (default) is trilinear with mipmaps; ``MaterialTextureFiltering/nearest`` point-samples the
    /// full-resolution texels for a pixel-art look; ``MaterialTextureFiltering/bilinear`` samples the
    /// full-resolution texels bilinearly, for textures authored without mipmaps (packed atlases).
    ///
    /// - Note: Raster-only and runtime-only: the path tracer filters its texture atlas linearly, and
    ///   the value is not serialized to `.ascene` or `.amaterial`. The depth, shadow and velocity
    ///   passes test alpha cutouts with the same filtering as the colour pass.
    public var textureFiltering: MaterialTextureFiltering = .linear {
        didSet { captureRevision &+= 1 }
    }

    /// Convenience access to ``SurfaceProperties/baseColor``.
    public var color: Vector3 {
        get { surface.baseColor }
        set { surface.baseColor = newValue }
    }

    /// Convenience access to ``SurfaceProperties/colorEncoding``.
    public var colorEncoding: ColorEncoding {
        get { surface.colorEncoding }
        set { surface.colorEncoding = newValue }
    }

    /// Convenience access to ``SurfaceProperties/roughness``.
    public var roughness: Float {
        get { surface.roughness }
        set { surface.roughness = newValue }
    }

    /// Convenience access to ``SurfaceProperties/metallic``.
    public var metallic: Float {
        get { surface.metallic }
        set { surface.metallic = newValue }
    }

    /// Convenience access to ``SurfaceProperties/specularStrength``.
    public var specularStrength: Float {
        get { surface.specularStrength }
        set { surface.specularStrength = newValue }
    }

    /// Convenience access to ``SurfaceProperties/emissionColor``.
    public var emissionColor: Vector3 {
        get { surface.emissionColor }
        set { surface.emissionColor = newValue }
    }

    /// Convenience access to ``SurfaceProperties/emissionStrength``.
    public var emissionStrength: Float {
        get { surface.emissionStrength }
        set { surface.emissionStrength = newValue }
    }

    /// Convenience access to ``SurfaceProperties/clearcoat``.
    public var clearcoat: Float {
        get { surface.clearcoat }
        set { surface.clearcoat = newValue }
    }

    /// Convenience access to ``SurfaceProperties/clearcoatRoughness``.
    public var clearcoatRoughness: Float {
        get { surface.clearcoatRoughness }
        set { surface.clearcoatRoughness = newValue }
    }

    /// Convenience access to ``SurfaceProperties/sheen``.
    public var sheen: Float {
        get { surface.sheen }
        set { surface.sheen = newValue }
    }

    /// Convenience access to ``SurfaceProperties/sheenTint``.
    public var sheenTint: Vector3 {
        get { surface.sheenTint }
        set { surface.sheenTint = newValue }
    }

    /// Convenience access to ``SurfaceProperties/sheenRoughness``.
    public var sheenRoughness: Float {
        get { surface.sheenRoughness }
        set { surface.sheenRoughness = newValue }
    }

    /// Convenience access to ``SurfaceProperties/anisotropy``.
    public var anisotropy: Float {
        get { surface.anisotropy }
        set { surface.anisotropy = newValue }
    }

    /// Convenience access to ``SurfaceProperties/anisotropyRotation``.
    public var anisotropyRotation: Float {
        get { surface.anisotropyRotation }
        set { surface.anisotropyRotation = newValue }
    }

    /// Convenience access to ``SurfaceProperties/transmission``.
    public var transmission: Float {
        get { surface.transmission }
        set { surface.transmission = newValue }
    }

    /// Convenience access to ``SurfaceProperties/ior``.
    public var ior: Float {
        get { surface.ior }
        set { surface.ior = newValue }
    }

    /// Convenience access to ``SurfaceProperties/thickness``.
    public var thickness: Float {
        get { surface.thickness }
        set { surface.thickness = newValue }
    }

    /// Convenience access to ``SurfaceProperties/attenuationColor``.
    public var attenuationColor: Vector3 {
        get { surface.attenuationColor }
        set { surface.attenuationColor = newValue }
    }

    /// Convenience access to ``SurfaceProperties/attenuationDistance``.
    public var attenuationDistance: Float {
        get { surface.attenuationDistance }
        set { surface.attenuationDistance = newValue }
    }

    /// Convenience access to ``SurfaceProperties/subsurface``.
    public var subsurface: Float {
        get { surface.subsurface }
        set { surface.subsurface = newValue }
    }

    /// Convenience access to ``SurfaceProperties/subsurfaceColor``.
    public var subsurfaceColor: Vector3 {
        get { surface.subsurfaceColor }
        set { surface.subsurfaceColor = newValue }
    }

    /// Convenience access to ``SurfaceProperties/subsurfaceRadius``.
    public var subsurfaceRadius: Float {
        get { surface.subsurfaceRadius }
        set { surface.subsurfaceRadius = newValue }
    }

    /// Convenience access to ``SurfaceProperties/opacityThreshold``.
    public var opacityThreshold: Float {
        get { surface.opacityThreshold }
        set { surface.opacityThreshold = newValue }
    }

    /// Convenience access to ``SurfaceProperties/blendMode``.
    public var blendMode: SurfaceBlendMode {
        get { surface.blendMode }
        set { surface.blendMode = newValue }
    }

    /// Legacy shininess view that writes through to ``SurfaceProperties/roughness``.
    public var shininess: Float {
        get { surface.shininess }
        set { surface.roughness = SurfaceProperties.roughness(fromShininess: newValue) }
    }

    /// Creates a textured material from texture references and scalar PBR parameters.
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
        lightmapTexture: TextureReference? = nil,
        lightmapLayerTextures: [TextureReference] = [],
        lightLayerWeights: [Float] = [],
        displacementTexture: TextureReference? = nil,
        opacityTexture: TextureReference? = nil,
        subsurfaceTexture: TextureReference? = nil,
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
        opacityThreshold: Float = 0,
        blendMode: SurfaceBlendMode = .opaque,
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
            subsurfaceRadius: subsurfaceRadius,
            opacityThreshold: opacityThreshold,
            blendMode: blendMode
        )
        self.diffuseTexture = diffuse
        self.specularTexture = specular
        self.normalTexture = normal
        self.roughnessTexture = roughnessTexture
        self.metallicTexture = metallicTexture
        self.ambientOcclusionTexture = ambientOcclusionTexture
        self.occlusionRoughnessMetallicTexture = occlusionRoughnessMetallicTexture
        self.emissionTexture = emissionTexture
        self.lightmapTexture = lightmapTexture
        self.lightmapLayerTextures = lightmapLayerTextures
        self.lightLayerWeights = lightLayerWeights
        self.displacementTexture = displacementTexture
        self.opacityTexture = opacityTexture
        self.subsurfaceTexture = subsurfaceTexture
        self.uvTransform = uvTransform
        self.textureFactors = textureFactors
        self.lightingEnabled = lightingEnabled
        self.usesVertexColor = usesVertexColor
        self.cullMode = cullMode
    }

    /// Resolved baked-lighting layer stack for the renderer: the active layer count, the extra layer
    /// textures (layers 1…), and the per-layer weights packed into a `float4`.
    ///
    /// Resolution rules (all clamped to ``MaterialUniforms/maximumLightLayerCount``):
    /// - Layer 0 is ``lightmapTexture``; when it is `nil` the whole stack is disabled (count 0).
    /// - Extra layers come from ``lightmapLayerTextures`` in order.
    /// - ``lightLayerWeights`` fills the `float4` in order; missing entries default to weight 1, so a
    ///   material with one layer and no explicit weights is byte-identical to the pre-layers path.
    ///
    /// - Performance: allocates a small array for the extra textures; called once per material per
    ///   frame during snapshotting, not per draw.
    func resolvedLightLayers() -> (count: Int, extraTextures: [TextureReference], weights: SIMD4<Float>) {
        var weights = SIMD4<Float>(repeating: 1)
        for index in 0..<MaterialUniforms.maximumLightLayerCount where index < lightLayerWeights.count {
            weights[index] = lightLayerWeights[index]
        }
        guard lightmapTexture != nil else {
            return (0, [], weights)
        }
        let extras = Array(lightmapLayerTextures.prefix(MaterialUniforms.maximumLightLayerCount - 1))
        return (1 + extras.count, extras, weights)
    }
}

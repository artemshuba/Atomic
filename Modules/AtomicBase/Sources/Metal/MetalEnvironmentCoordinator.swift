import Foundation
import Metal

/// Owns the renderer's environment lighting state: the current environment texture and its cache
/// identity, the IBL (irradiance/prefiltered/BRDF) and atmospheric-transmittance-LUT preparation
/// passes and their gated preparation, and the scene-driven managed background cubemap.
///
/// `MetalRenderer` keeps thin forwarders for the portable environment reference and its optional
/// native Metal conveniences. This concentrates the
/// "what environment are we lit by, and is its IBL/LUT prepared" bookkeeping the frame path
/// previously kept as ~half a dozen renderer stored properties.
///
/// - Note: `@MainActor`. Unlike `MetalHiZCullingCoordinator`, this state never crosses threads —
///   environment identity is set from host API calls on the main actor and prepared from the frame
///   path on the main actor — so no lock is needed (the Hi-Z coordinator's lock guards worker/main
///   sharing that has no analogue here).
@MainActor
final class MetalEnvironmentCoordinator {
    private let device: MTLDevice
    /// IBL preparation (irradiance + prefiltered specular + BRDF LUT) for the current environment.
    let ibl: MetalEnvironmentIBLPass
    /// Atmospheric transmittance LUT preparation, revision-gated on the atmosphere profile.
    let atmosphere: MetalAtmosphereLUTPass

    /// Loader for a `SceneBackground.cubemap` environment; created lazily on first use.
    private lazy var textureLoader = TextureLoader(device: device)

    /// Portable file-backed source selected by the host. Native texture injection and scene-owned
    /// cubemaps deliberately clear this value because they do not represent the same contract.
    private(set) var reference: RendererEnvironmentReference?

    /// The current HDR/environment texture (equirectangular 2D or `.typeCube`). Setting it clears the
    /// cache identity + IBL state when removed, and marks IBL as preparing when replaced, then
    /// invalidates the prepared environment so the next frame rebuilds.
    var environmentTexture: MTLTexture? {
        didSet {
            let oldIdentifier = oldValue.map(ObjectIdentifier.init)
            let newIdentifier = environmentTexture.map(ObjectIdentifier.init)
            guard oldIdentifier != newIdentifier else { return }
            if environmentTexture == nil {
                sourceURL = nil
                sourceTextureIdentifier = nil
                preparationState = .none
            } else {
                preparationState = .preparing
            }
            ibl.invalidatePreparedEnvironment()
        }
    }

    /// Directory used to cache generated IBL textures for the current environment.
    var cacheDirectory: URL? {
        didSet {
            guard oldValue != cacheDirectory, environmentTexture != nil else { return }
            preparationState = .preparing
            ibl.invalidatePreparedEnvironment()
        }
    }

    /// Whether the current environment's IBL maps are ready, preparing, or absent.
    private(set) var preparationState: RendererEnvironmentIBLPreparationState = .none

    /// Intensity multiplier for environment lighting and background contribution.
    var intensity: Float = 1.0

    /// Source URL retained for the current environment's IBL cache identity.
    private var sourceURL: URL?
    /// Identity of the texture `sourceURL` was recorded for; the cache key is only trusted when the
    /// live texture still matches this identity.
    private var sourceTextureIdentifier: ObjectIdentifier?
    /// The `(url, encoding)` of the cubemap loaded from a `SceneBackground.cubemap` — so it loads
    /// once per reference and only clears the environment it itself set (never an imperative one).
    private var managedCubemap: (url: URL, encoding: ColorEncoding)?

    /// Baseline for the IBL pass's cumulative build count, diffed each frame to publish a per-frame
    /// IBL-recompute count on `RendererStats` (a settled static frame reports 0).
    private var lastIBLPrepareCount = 0

    init(device: MTLDevice) {
        self.device = device
        self.ibl = MetalEnvironmentIBLPass(device: device)
        self.atmosphere = MetalAtmosphereLUTPass(device: device)
    }

    /// Compile the IBL + atmosphere-LUT pipelines from the shared core library.
    func configure(library: MTLLibrary) throws {
        try ibl.configure(library: library)
        try atmosphere.configure(library: library)
    }

    /// Takes over the IBL and atmosphere pipelines made away from the main actor.
    func adopt(ibl: MetalEnvironmentIBLPass.Pipelines, atmosphere: MetalAtmosphereLUTPass.Pipelines) {
        self.ibl.adopt(ibl)
        self.atmosphere.adopt(atmosphere)
    }

    /// Sets the environment texture and its IBL cache identity. Mirrors the historical renderer
    /// behavior: clears IBL state when the texture is removed, and marks it preparing (invalidating
    /// the prepared environment when the underlying texture changed) when a new source arrives.
    func setEnvironmentTexture(_ texture: MTLTexture?, sourceURL: URL?) {
        reference = nil
        setEnvironmentTextureStorage(texture, sourceURL: sourceURL)
    }

    /// Loads the portable environment reference and performs backend-native upload internally.
    func setEnvironment(_ reference: RendererEnvironmentReference?) throws {
        guard let reference else {
            self.reference = nil
            cacheDirectory = nil
            setEnvironmentTextureStorage(nil, sourceURL: nil)
            return
        }

        let texture: MTLTexture
        switch reference.layout {
        case .equirectangular:
            texture = try textureLoader.loadEquirectangularEnvironment(from: reference.url)
        case .cubemap:
            texture = try textureLoader.loadCubemap(
                from: reference.url,
                colorEncoding: reference.colorEncoding
            )
        }
        cacheDirectory = reference.cacheDirectory
        setEnvironmentTextureStorage(texture, sourceURL: reference.url)
        self.reference = reference
    }

    private func setEnvironmentTextureStorage(_ texture: MTLTexture?, sourceURL: URL?) {
        let previousSourceURL = self.sourceURL
        let previousSourceTextureIdentifier = sourceTextureIdentifier
        let newSourceTextureIdentifier = texture.map(ObjectIdentifier.init)
        environmentTexture = texture
        self.sourceURL = sourceURL
        sourceTextureIdentifier = newSourceTextureIdentifier
        if texture == nil {
            preparationState = .none
        } else if previousSourceTextureIdentifier != newSourceTextureIdentifier || previousSourceURL != sourceURL {
            preparationState = .preparing
            if previousSourceTextureIdentifier == newSourceTextureIdentifier {
                ibl.invalidatePreparedEnvironment()
            }
        }
    }

    /// Applies a `SceneBackground.cubemap` as the environment cubemap (skybox + IBL): loads the cube
    /// once per `(url, encoding)`. When the scene switches away from a cubemap the coordinator itself
    /// loaded, it clears that environment — but never an environment set imperatively by the host.
    ///
    /// - Returns: The cube texture and its source URL to set (so the caller routes it through the
    ///   validated cube entry point), or `nil` when nothing changed / the background is not a cubemap.
    func resolveSceneBackground(_ background: SceneBackground) -> (texture: MTLTexture, sourceURL: URL)? {
        if case .cubemap(let url, let encoding) = background {
            guard managedCubemap?.url != url || managedCubemap?.encoding != encoding else {
                return nil
            }
            // Record the attempt before loading so a persistent failure does not retry every frame.
            managedCubemap = (url, encoding)
            if let cube = try? textureLoader.loadCubemap(from: url, colorEncoding: encoding) {
                return (cube, url)
            }
            return nil
        } else if managedCubemap != nil {
            managedCubemap = nil
            environmentTexture = nil
        }
        return nil
    }

    /// Rebuilds or restores the IBL maps if the environment changed (cheap no-op otherwise), updating
    /// the preparation state. The cache identity is only trusted while the live texture still matches
    /// the identity `sourceURL` was recorded for.
    func prepareIBLIfNeeded(commandQueue: MTLCommandQueue) {
        let trustedSourceURL: URL?
        if let environmentTexture,
           let sourceTextureIdentifier,
           ObjectIdentifier(environmentTexture) == sourceTextureIdentifier {
            trustedSourceURL = sourceURL
        } else {
            trustedSourceURL = nil
        }

        preparationState = ibl.build(
            from: environmentTexture,
            sourceURL: trustedSourceURL,
            cacheDirectory: cacheDirectory,
            commandQueue: commandQueue
        )
    }

    /// Builds the optical LUTs and, when a camera/Sun pair is available, the quantized view LUTs.
    func prepareAtmosphereLUTIfNeeded(
        settings: RendererAtmosphereSettings,
        cameraPosition: Vector3? = nil,
        sunDirection: Vector3? = nil,
        commandQueue: MTLCommandQueue
    ) {
        guard settings.isEnabled else { return }
        atmosphere.build(profile: settings.profile, commandQueue: commandQueue)
        if let cameraPosition, let sunDirection {
            atmosphere.buildView(
                profile: settings.profile,
                cameraPosition: cameraPosition,
                sunDirection: sunDirection,
                commandQueue: commandQueue)
        }
    }

    /// The atmospheric transmittance LUT for the current profile, or `nil` when unbuilt.
    var transmittanceLUT: MTLTexture? { atmosphere.transmittanceLUT }
    var multipleScatteringLUT: MTLTexture? { atmosphere.multipleScatteringLUT }
    var skyViewLUT: MTLTexture? { atmosphere.skyViewLUT }
    var aerialRadianceLUT: MTLTexture? { atmosphere.aerialRadianceLUT }
    var aerialTransmittanceLUT: MTLTexture? { atmosphere.aerialTransmittanceLUT }

    /// Forward-pass environment bindings for the current environment + prepared IBL/LUT. A `.typeCube`
    /// environment is sampled directly by the sky pass; any other texture type is treated as an
    /// equirectangular lat-long source. IBL is built from either kind, so the lit-geometry bindings
    /// are identical regardless of source.
    func forwardEnvironmentBindings() -> MetalForwardRenderPass.EnvironmentBindings {
        let isCube = environmentTexture?.textureType == .typeCube
        return MetalForwardRenderPass.EnvironmentBindings(
            equirectTexture: isCube ? nil : environmentTexture,
            environmentCubeTexture: isCube ? environmentTexture : nil,
            environmentIsCube: isCube,
            intensity: intensity,
            irradianceTexture: ibl.irradianceTexture,
            prefilteredTexture: ibl.prefilteredTexture,
            brdfLUTTexture: ibl.brdfLUTTexture,
            hasDiffuseIBL: ibl.hasDiffuseIBL,
            hasSpecularIBL: ibl.hasSpecularIBL,
            maxSpecularMip: ibl.maxSpecularMip,
            atmosphereTransmittanceLUT: atmosphere.transmittanceLUT,
            atmosphereMultipleScatteringLUT: atmosphere.multipleScatteringLUT,
            atmosphereSkyViewLUT: atmosphere.skyViewLUT,
            atmosphereAerialRadianceLUT: atmosphere.aerialRadianceLUT,
            atmosphereAerialTransmittanceLUT: atmosphere.aerialTransmittanceLUT
        )
    }

    /// The per-frame IBL-recompute count: the delta of the IBL pass's cumulative build count against
    /// the previous frame's baseline (advances the baseline). A settled static frame reports 0.
    func consumeIBLPrepareDelta() -> Int {
        let total = ibl.preparedTextureBuildCount
        let delta = max(0, total - lastIBLPrepareCount)
        lastIBLPrepareCount = total
        return delta
    }
}

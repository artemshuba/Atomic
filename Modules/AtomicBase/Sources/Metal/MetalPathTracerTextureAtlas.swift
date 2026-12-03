import CoreGraphics
import Foundation
import ImageIO
import Metal

/// Storage class of one path-tracer material texture atlas page. Every resident tile lives on exactly
/// one page, chosen from its source pixel format and colour encoding, so an 8-bit source costs 4 bytes
/// per texel instead of the 8 that a single half-float atlas used to charge for everything.
///
/// The raw value travels to the shader in `GPUPathTracerTextureRegion.texelSizeAndFlags.w`, where
/// `pt_atlas_sample` (`PathTracer/PathTracerTypes.h`) selects the bound page texture. Keep both sides in
/// sync: the kernels bind the pages in this order.
enum MetalPathTracerTextureAtlasPage: Int, CaseIterable, Sendable {
    /// `.rgba8Unorm_srgb`: authored sRGB bytes stored verbatim and decoded to linear by the sampler —
    /// exact and free, and it keeps the 8-bit precision in the darks that a CPU decode to half spent.
    case srgb8 = 0
    /// `.rgba8Unorm`: 8-bit linear data — normal, roughness/metallic/ORM, masks, `.linear` colour.
    case linear8 = 1
    /// `.rgba16Float`: 16-bit sources. Finite HDR values above one survive only here.
    case half = 2

    var pixelFormat: MTLPixelFormat {
        switch self {
        case .srgb8: return .rgba8Unorm_srgb
        case .linear8: return .rgba8Unorm
        case .half: return .rgba16Float
        }
    }

    var bytesPerTexel: Int {
        self == .half ? MemoryLayout<Half>.stride * 4 : 4
    }

    static func page(for pixelFormat: TextureAssetPixelFormat, colorEncoding: ColorEncoding) -> Self {
        switch pixelFormat {
        case .rgba8Unorm, .bc1RGBA, .bc2RGBA, .bc3RGBA: return colorEncoding == .sRGB ? .srgb8 : .linear8
        case .rg8Unorm, .r8Unorm, .bc4R, .bc5RG: return .linear8
        case .rgba16Float: return .half
        }
    }
}

/// The atlas as one frame binds it: one texture per page (an unused page carries the shared 1×1 white
/// fallback so the kernel binds every slot unconditionally) plus the region table in reference order.
struct MetalPathTracerTextureAtlasFrame {
    var srgb8: MTLTexture
    var linear8: MTLTexture
    var half: MTLTexture
    var regionsBuffer: MTLBuffer
    var regionCount: Int
    var contentRevision: UInt64

    func texture(for page: MetalPathTracerTextureAtlasPage) -> MTLTexture {
        switch page {
        case .srgb8: return srgb8
        case .linear8: return linear8
        case .half: return half
        }
    }

    /// The page a region's tile lives on, decoded from the flag the shader reads.
    static func page(of region: GPUPathTracerTextureRegion) -> MetalPathTracerTextureAtlasPage {
        MetalPathTracerTextureAtlasPage(rawValue: Int(region.texelSizeAndFlags.w.rounded())) ?? .srgb8
    }
}

/// Test-only scheduling controls used to make cross-thread state transitions reproducible without relying
/// on Thread Sanitizer or a probabilistic stress loop.
struct MetalPathTracerTextureAtlasTestHooks: Sendable {
    var acceptedAsyncBuild: (@Sendable () -> Void)?

    init(acceptedAsyncBuild: (@Sendable () -> Void)? = nil) {
        self.acceptedAsyncBuild = acceptedAsyncBuild
    }
}

// `frame(for:)` runs on `MetalRenderWorker`, while an asynchronous build normally completes on the main
// queue. Every mutable field below is therefore protected by `stateLock`; the CPU pack itself stays outside
// the lock and only carries immutable value snapshots across queues.
//
// Memory model: a 65-texture 1K interior used to cost a 16384×8192 rgba16Float atlas —
// 1 GiB of GPU memory for 272 MB of 8-bit source pixels, plus a full-size `[Half]` staging copy on the
// CPU while it was built. Three things bound that now: tiles go to a page whose format matches the
// source (4 bytes per texel for 8-bit sources), the pack chooses a tight non-power-of-two extent, and a
// byte budget halves the largest tiles until the pages fit. Tiles are decoded one at a time straight
// into the page texture, so the build's transient CPU peak is one decoded image plus one bordered tile.
final class MetalPathTracerTextureAtlas: @unchecked Sendable {
    typealias Page = MetalPathTracerTextureAtlasPage
    /// The raster's texture for a reference, if it has made one; never loads.
    typealias ResidentTextureLookup = @Sendable (TextureReference) -> MTLTexture?

    /// What the pack needs to know about a reference before decoding it: the page it belongs on, its
    /// source extent, and the extent it will actually occupy after the byte budget's halving.
    private struct SourceDescriptor: Sendable {
        var sourceIndex: Int
        var page: Page
        var sourceWidth: Int
        var sourceHeight: Int
        var width: Int
        var height: Int
        /// The source carries only X and Y as a normal map (see `TextureAsset.isTwoChannelNormalSource`).
        var isTwoChannel = false

        var isDownscaled: Bool { width < sourceWidth || height < sourceHeight }
    }

    /// One decoded image in its page's texel layout, tightly packed.
    private struct SourceImage: Sendable {
        var sourceIndex: Int
        var page: Page
        var width: Int
        var height: Int
        var bytes: [UInt8]
    }

    /// Where one tile's interior sits on its page, and the source extent it was packed from (equal to
    /// `width`/`height` unless the byte budget halved it).
    private struct Placement: Sendable {
        var sourceIndex: Int
        var page: Page
        var x: Int
        var y: Int
        var width: Int
        var height: Int
        var sourceWidth: Int
        var sourceHeight: Int
        var isTwoChannel = false
    }

    /// A shelf-packer result for one page: its extent and the packing cursor left over at the end. The
    /// cursor is what makes a later *incremental* append possible — new tiles continue the same shelves
    /// instead of forcing a repack of everything already resident.
    private struct PageLayout: Sendable {
        var width: Int
        var height: Int
        var cursorX: Int
        var cursorY: Int
        var rowHeight: Int
    }

    private struct AtlasLayout: Sendable {
        var pages: [Page: PageLayout]
        var placements: [Placement]
    }

    /// A page texture created and filled on the build queue. It is handed to the completion queue exactly
    /// once and never touched by the builder again, which is what makes the hand-over sound.
    private struct BuiltPage: @unchecked Sendable {
        var texture: MTLTexture
        var layout: PageLayout
    }

    /// The product of a full build: page textures already holding every tile, plus the region table.
    private struct PackedAtlas: Sendable {
        var pages: [Page: BuiltPage]
        var placements: [Placement]
        var regions: [GPUPathTracerTextureRegion]
        var downscaledTileCount: Int
    }

    /// One tile resident in the atlas: where it sits, and which content of its (allocation-stable)
    /// reference is currently uploaded there.
    ///
    /// Keying by *reference* rather than by content key is what makes an animated surface cheap: a
    /// `DynamicTextureAsset` advancing a frame keeps its reference identity and its size, so the tile can
    /// be refreshed in place instead of repacking the atlas.
    private struct ResidentTile: Sendable {
        var region: GPUPathTracerTextureRegion
        var contentKey: TextureReferenceContentKey
        var page: Page
        var x: Int
        var y: Int
        var width: Int
        var height: Int
        var sourceWidth: Int
        var sourceHeight: Int

        var isDownscaled: Bool { width < sourceWidth || height < sourceHeight }
    }

    /// The layout currently resident in the page textures, retained so a frame that only *adds*
    /// references, or advances the content of resident ones, can update just those tiles.
    private struct ResidentLayout: Sendable {
        var pages: [Page: PageLayout]
        var tilesByReference: [TextureReference: ResidentTile]
        var byteBudget: Int
    }

    /// One newly packed tile, already bordered, ready for a direct `replace(region:)` into its page.
    private struct AppendedTile: Sendable {
        var page: Page
        var x: Int
        var y: Int
        var width: Int
        var height: Int
        var bytes: [UInt8]
    }

    /// The product of an incremental build: the tiles to upload plus the complete region table for the
    /// requested reference order. Everything already resident is left untouched on the GPU.
    private struct AppendUpdate: Sendable {
        var tiles: [AppendedTile]
        var regions: [GPUPathTracerTextureRegion]
        var layout: ResidentLayout
    }

    private enum BuildProduct: Sendable {
        case full(PackedAtlas)
        case append(AppendUpdate)
    }

    /// Metadata kept while one background build is physically running. Content keys are normalized
    /// and therefore never retain a frame's historical pixel array.
    private struct AsyncBuildMetadata: Sendable {
        var id: UInt64
        var epoch: UInt64
        var key: [TextureReferenceContentKey]
        var byteBudget: Int
    }

    /// The single latest request allowed to wait behind the active build. Its references intentionally
    /// retain exact pinned pixels; replacing this value immediately releases the superseded generation.
    private struct AsyncBuildRequest: Sendable {
        var metadata: AsyncBuildMetadata
        var references: [TextureReference]
        /// Non-nil when the request may be satisfied incrementally: every resident reference is still
        /// present, so only the added ones need decoding, placing, and uploading. The build falls back to
        /// a full repack when the additions do not fit the resident pages.
        var residentLayout: ResidentLayout?
        /// Where the build reads generated 8-bit maps on the GPU; nil keeps every decode on the CPU.
        var gpuTiles: GPUTileSource?
    }

    /// Where a build reads generated 8-bit maps on the GPU: the decoder, and the raster's texture for a
    /// reference when it has made one (``MetalResourceCache/cachedTexture(_:)``).
    struct GPUTileSource: @unchecked Sendable {
        var decoder: MetalPathTracerAtlasTileDecoder
        var residentTexture: ResidentTextureLookup
    }

    private nonisolated static let borderPixels = 1
    private nonisolated static let maxAtlasDimension = 16_384

    private let device: MTLDevice
    private let buildQueue = DispatchQueue(label: "Atomic.MetalPathTracerTextureAtlas", qos: .userInitiated)
    private let completionQueue: DispatchQueue
    private let testHooks: MetalPathTracerTextureAtlasTestHooks
    private let stateLock = NSLock()
    private var requestedReferencesKey: [TextureReferenceContentKey] = []
    private var requestedByteBudget = RendererPathTracerSettings.defaultMaterialTextureAtlasByteBudget
    private var activeBuild: AsyncBuildMetadata?
    private var queuedBuild: AsyncBuildRequest?
    private var buildEpoch: UInt64 = 0
    private var nextAsyncBuildID: UInt64 = 0
    private var referencesKey: [TextureReferenceContentKey]?
    private var residentByteBudget: Int?
    private var pageTextures: [Page: MTLTexture] = [:]
    private var regionsBuffer: MTLBuffer?
    private var regions: [GPUPathTracerTextureRegion] = []
    private var regionCount = 0
    private var contentRevision: UInt64 = 0
    private var fallbackTexture: MTLTexture?
    private var fallbackRegionsBuffer: MTLBuffer?
    private var fallbackRegionCount = -1
    private var partialRegionsKey: [TextureReferenceContentKey]?
    private var partialRegionsBuffer: MTLBuffer?
    private var residentLayout: ResidentLayout?
    private var storedRebuildCount = 0
    private var storedIncrementalUpdateCount = 0
    /// Made on the first build that reads maps on the GPU: compiling its kernel takes a moment.
    private var tileDecoder: MetalPathTracerAtlasTileDecoder?
    private var tileDecoderIsUnavailable = false

    init(
        device: MTLDevice,
        completionQueue: DispatchQueue = .main,
        testHooks: MetalPathTracerTextureAtlasTestHooks = .init()
    ) {
        self.device = device
        self.completionQueue = completionQueue
        self.testHooks = testHooks
    }

    /// Bytes held by the resident page textures and region tables. Page textures report their driver
    /// allocation, so this can exceed `width × height × bytesPerTexel` by the device's tile padding.
    var memoryByteCount: Int {
        withStateLock {
            pageTextures.values.reduce(0) { $0 + $1.allocatedSize }
                + (regionsBuffer?.length ?? 0)
                + (partialRegionsBuffer?.length ?? 0)
        }
    }

    /// Resident tiles stored below their source resolution because the byte budget halved them.
    var downscaledTileCount: Int {
        withStateLock {
            residentLayout?.tilesByReference.values.reduce(0) { $0 + ($1.isDownscaled ? 1 : 0) } ?? 0
        }
    }

    /// The resident page's texture, for tests and diagnostics; `nil` when no tile lives on that page.
    func residentTexture(for page: Page) -> MTLTexture? {
        withStateLock { pageTextures[page] }
    }

    var hasPendingBuild: Bool {
        withStateLock {
            let activeMatches = activeBuild.map {
                $0.epoch == buildEpoch && $0.key == requestedReferencesKey && $0.byteBudget == requestedByteBudget
            } ?? false
            let queuedMatches = queuedBuild.map {
                $0.metadata.epoch == buildEpoch
                    && $0.metadata.key == requestedReferencesKey
                    && $0.metadata.byteBudget == requestedByteBudget
            } ?? false
            return activeMatches || queuedMatches
        }
    }

    var hasScheduledBuild: Bool {
        withStateLock { activeBuild != nil || queuedBuild != nil }
    }

    /// Physical active payload plus the one latest queued payload. Exposed internally for the burst
    /// regression test that guards against accidentally reintroducing unbounded build retention.
    var retainedAsyncBuildRequestCount: Int {
        withStateLock {
            (activeBuild == nil ? 0 : 1) + (queuedBuild == nil ? 0 : 1)
        }
    }

    /// Atlas build tasks started since the last ``reset()``. A static scene whose visible material set
    /// does not change must leave this constant after the first build — a rising value on a settled scene
    /// is a recurring repack, which is invisible in the output and only shows up as a slow first frame and
    /// elevated memory.
    var rebuildCount: Int {
        withStateLock { storedRebuildCount }
    }

    /// How many of the ``rebuildCount`` builds completed as an *incremental append* — new tiles placed in
    /// the resident atlas's free space — rather than a full repack. The difference is the number of full
    /// repacks, so a host can tell "one material came into view" from "everything was packed again".
    var incrementalUpdateCount: Int {
        withStateLock { storedIncrementalUpdateCount }
    }

    func isReady(
        for references: [TextureReference],
        byteBudget: Int = RendererPathTracerSettings.defaultMaterialTextureAtlasByteBudget
    ) -> Bool {
        let key = Self.contentKey(for: references)
        let budget = Self.sanitizedByteBudget(byteBudget)
        return withStateLock {
            referencesKey == key && residentByteBudget == budget && regionsBuffer != nil
        }
    }

    func reset() {
        withStateLock {
            buildEpoch &+= 1
            requestedReferencesKey = []
            queuedBuild = nil
            referencesKey = nil
            residentByteBudget = nil
            pageTextures = [:]
            regionsBuffer = nil
            regions = []
            regionCount = 0
            contentRevision = 0
            fallbackTexture = nil
            fallbackRegionsBuffer = nil
            fallbackRegionCount = -1
            partialRegionsKey = nil
            partialRegionsBuffer = nil
            residentLayout = nil
            storedRebuildCount = 0
            storedIncrementalUpdateCount = 0
        }
    }

    /// The frame to bind for `references`, building (or scheduling a build of) the atlas when the
    /// resident content differs.
    ///
    /// - Parameter byteBudget: upper bound for the resident page textures combined
    ///   (``RendererPathTracerSettings/materialTextureAtlasByteBudget``). A full repack halves the
    ///   largest tiles until the pages fit; a change of budget is a content change and repacks.
    /// - Parameter residentTexture: the raster's texture for a reference, when it has one. Generated 8-bit
    ///   maps are then copied into the atlas on the GPU from it (or from a texture made for the build when
    ///   it has none) instead of being read back from disk and decoded on the CPU.
    func frame(
        for references: [TextureReference],
        byteBudget: Int = RendererPathTracerSettings.defaultMaterialTextureAtlasByteBudget,
        allowsSynchronousBuild: Bool = false,
        residentTexture: ResidentTextureLookup? = nil
    ) -> MetalPathTracerTextureAtlasFrame? {
        withStateLock {
            let key = Self.contentKey(for: references)
            let budget = Self.sanitizedByteBudget(byteBudget)
            requestedReferencesKey = key
            requestedByteBudget = budget
            if referencesKey == key,
               residentByteBudget == budget,
               let frame = residentFrame() {
                // A physically active stale request may finish, but no superseded queued payload should
                // survive once the latest requested content is already resident.
                queuedBuild = nil
                return frame
            }

            if references.isEmpty {
                queuedBuild = nil
                partialRegionsKey = nil
                partialRegionsBuffer = nil
                return fallbackFrame(referenceCount: 0)
            }

            let gpuTiles = gpuTileSource(residentTexture: residentTexture)
            if allowsSynchronousBuild {
                // Invalidate any physically active async result without pretending its task disappeared.
                // The task remains `activeBuild` until its completion callback drains it, preserving the
                // active+one-latest backpressure invariant.
                buildEpoch &+= 1
                queuedBuild = nil
                buildSynchronously(for: references, key: key, byteBudget: budget, gpuTiles: gpuTiles)
                if referencesKey == key,
                   residentByteBudget == budget,
                   let frame = residentFrame() {
                    return frame
                }
                return fallbackFrame(referenceCount: references.count)
            }

            scheduleBuildIfNeeded(for: references, key: key, byteBudget: budget, gpuTiles: gpuTiles)
            if let reusableFrame = partiallyReusableFrame(for: references, key: key) {
                return reusableFrame
            }
            return fallbackFrame(referenceCount: references.count)
        }
    }

    /// The GPU route for this frame's builds. Every build takes it: with no raster lookup the decoder makes
    /// the textures itself, which still spares the CPU decode. Caller holds the lock.
    private func gpuTileSource(residentTexture: ResidentTextureLookup?) -> GPUTileSource? {
        if tileDecoder == nil, !tileDecoderIsUnavailable {
            tileDecoder = MetalPathTracerAtlasTileDecoder(device: device)
            tileDecoderIsUnavailable = tileDecoder == nil
        }
        guard let tileDecoder else { return nil }
        return GPUTileSource(decoder: tileDecoder, residentTexture: residentTexture ?? { _ in nil })
    }

    // MARK: - Frames

    private func residentFrame() -> MetalPathTracerTextureAtlasFrame? {
        guard let regionsBuffer else { return nil }
        return makeFrame(regionsBuffer: regionsBuffer, regionCount: regionCount, contentRevision: contentRevision)
    }

    private func makeFrame(
        regionsBuffer: MTLBuffer,
        regionCount: Int,
        contentRevision: UInt64
    ) -> MetalPathTracerTextureAtlasFrame? {
        if fallbackTexture == nil {
            fallbackTexture = makeFallbackTexture()
        }
        guard let fallbackTexture else { return nil }
        return MetalPathTracerTextureAtlasFrame(
            srgb8: pageTextures[.srgb8] ?? fallbackTexture,
            linear8: pageTextures[.linear8] ?? fallbackTexture,
            half: pageTextures[.half] ?? fallbackTexture,
            regionsBuffer: regionsBuffer,
            regionCount: regionCount,
            contentRevision: contentRevision
        )
    }

    private func partiallyReusableFrame(
        for references: [TextureReference],
        key: [TextureReferenceContentKey]
    ) -> MetalPathTracerTextureAtlasFrame? {
        guard let referencesKey,
              regionsBuffer != nil,
              !regions.isEmpty else {
            return nil
        }

        if partialRegionsKey == key,
           let partialRegionsBuffer {
            return makeFrame(
                regionsBuffer: partialRegionsBuffer,
                regionCount: references.count,
                contentRevision: contentRevision
            )
        }

        var regionsByReference: [TextureReferenceContentKey: GPUPathTracerTextureRegion] = [:]
        regionsByReference.reserveCapacity(min(referencesKey.count, regions.count))
        for (index, reference) in referencesKey.enumerated() where regions.indices.contains(index) {
            let region = regions[index]
            guard Self.isValid(region) else { continue }
            regionsByReference[reference] = region
        }

        var partialRegions = Array(repeating: Self.invalidRegion, count: max(references.count, 1))
        var didReuseRegion = false
        for (index, reference) in key.enumerated() {
            guard let region = regionsByReference[reference] else { continue }
            partialRegions[index] = region
            didReuseRegion = true
        }
        guard didReuseRegion else {
            partialRegionsKey = nil
            partialRegionsBuffer = nil
            return nil
        }
        guard let partialBuffer = makeRegionsBuffer(regions: partialRegions) else {
            return nil
        }

        partialRegionsKey = key
        partialRegionsBuffer = partialBuffer
        return makeFrame(
            regionsBuffer: partialBuffer,
            regionCount: references.count,
            contentRevision: contentRevision
        )
    }

    private func fallbackFrame(referenceCount: Int) -> MetalPathTracerTextureAtlasFrame? {
        if fallbackTexture == nil {
            fallbackTexture = makeFallbackTexture()
        }
        let resolvedRegionCount = max(referenceCount, 1)
        if fallbackRegionsBuffer == nil || fallbackRegionCount != resolvedRegionCount {
            fallbackRegionsBuffer = makeRegionsBuffer(
                regions: Array(repeating: Self.invalidRegion, count: resolvedRegionCount)
            )
            fallbackRegionCount = resolvedRegionCount
        }
        guard let fallbackTexture, let fallbackRegionsBuffer else { return nil }
        return MetalPathTracerTextureAtlasFrame(
            srgb8: fallbackTexture,
            linear8: fallbackTexture,
            half: fallbackTexture,
            regionsBuffer: fallbackRegionsBuffer,
            regionCount: referenceCount,
            contentRevision: 0
        )
    }

    // MARK: - Publication

    private func buildSynchronously(
        for references: [TextureReference],
        key: [TextureReferenceContentKey],
        byteBudget: Int,
        gpuTiles: GPUTileSource?
    ) {
        storedRebuildCount += 1
        guard let atlas = makePackedAtlas(references: references, byteBudget: byteBudget, gpuTiles: gpuTiles),
              installPackedAtlas(atlas, key: key, byteBudget: byteBudget) else {
            installFallbackAtlas(for: references, key: key, byteBudget: byteBudget)
            return
        }
    }

    /// Publishes a full build's pages and region table. Returns `false` when no region buffer could be
    /// made, in which case the caller installs the fallback.
    private func installPackedAtlas(
        _ atlas: PackedAtlas,
        key: [TextureReferenceContentKey],
        byteBudget: Int
    ) -> Bool {
        guard let regionsBuffer = makeRegionsBuffer(regions: atlas.regions) else { return false }
        referencesKey = key
        residentByteBudget = byteBudget
        regionCount = max(key.count, 0)
        contentRevision &+= 1
        pageTextures = atlas.pages.mapValues(\.texture)
        self.regionsBuffer = regionsBuffer
        regions = atlas.regions
        residentLayout = Self.residentLayout(of: atlas, key: key, byteBudget: byteBudget)
        partialRegionsKey = nil
        partialRegionsBuffer = nil
        return true
    }

    /// Uploads an incremental build's new tiles into the resident pages and republishes the region
    /// table. Everything already packed stays exactly where it is, on the GPU and in the table.
    ///
    /// Returns `false` when the resident pages no longer match the layout the build planned against
    /// (a reset or a full build landed in between), so the caller falls back to publishing a full atlas.
    private func applyAppend(_ update: AppendUpdate, request: AsyncBuildRequest) -> Bool {
        for (page, layout) in update.layout.pages {
            guard let texture = pageTextures[page],
                  texture.width == layout.width,
                  texture.height == layout.height else {
                return false
            }
        }
        guard update.tiles.allSatisfy({ update.layout.pages[$0.page] != nil }),
              let regionsBuffer = makeRegionsBuffer(regions: update.regions) else {
            return false
        }
        for tile in update.tiles {
            guard let texture = pageTextures[tile.page] else { return false }
            Self.upload(tile, into: texture)
        }
        referencesKey = request.metadata.key
        residentByteBudget = request.metadata.byteBudget
        regionCount = request.references.count
        contentRevision &+= 1
        self.regionsBuffer = regionsBuffer
        regions = update.regions
        residentLayout = update.layout
        partialRegionsKey = nil
        partialRegionsBuffer = nil
        storedIncrementalUpdateCount += 1
        return true
    }

    private nonisolated static func upload(_ tile: AppendedTile, into texture: MTLTexture) {
        tile.bytes.withUnsafeBytes { raw in
            guard let baseAddress = raw.baseAddress else { return }
            texture.replace(
                region: MTLRegionMake2D(tile.x, tile.y, tile.width, tile.height),
                mipmapLevel: 0,
                withBytes: baseAddress,
                bytesPerRow: tile.width * tile.page.bytesPerTexel
            )
        }
    }

    private nonisolated static func residentLayout(
        of atlas: PackedAtlas,
        key: [TextureReferenceContentKey],
        byteBudget: Int
    ) -> ResidentLayout {
        var placementsByIndex: [Int: Placement] = [:]
        for placement in atlas.placements {
            placementsByIndex[placement.sourceIndex] = placement
        }
        var tilesByReference: [TextureReference: ResidentTile] = [:]
        tilesByReference.reserveCapacity(key.count)
        for (index, contentKey) in key.enumerated() where atlas.regions.indices.contains(index) {
            let region = atlas.regions[index]
            guard isValid(region), let placement = placementsByIndex[index] else { continue }
            tilesByReference[contentKey.reference] = ResidentTile(
                region: region,
                contentKey: contentKey,
                page: placement.page,
                x: placement.x,
                y: placement.y,
                width: placement.width,
                height: placement.height,
                sourceWidth: placement.sourceWidth,
                sourceHeight: placement.sourceHeight
            )
        }
        return ResidentLayout(
            pages: atlas.pages.mapValues(\.layout),
            tilesByReference: tilesByReference,
            byteBudget: byteBudget
        )
    }

    private func installFallbackAtlas(
        for references: [TextureReference],
        key: [TextureReferenceContentKey],
        byteBudget: Int
    ) {
        referencesKey = key
        residentByteBudget = byteBudget
        regionCount = references.count
        contentRevision &+= 1
        residentLayout = nil
        pageTextures = [:]
        guard let fallback = fallbackFrame(referenceCount: references.count) else {
            regionsBuffer = nil
            regions = []
            return
        }
        regionsBuffer = fallback.regionsBuffer
        regions = Array(repeating: Self.invalidRegion, count: max(references.count, 1))
        partialRegionsKey = nil
        partialRegionsBuffer = nil
    }

    private func makeFallbackTexture() -> MTLTexture? {
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .rgba16Float,
            width: 1,
            height: 1,
            mipmapped: false
        )
        descriptor.usage = [MTLTextureUsage.shaderRead]
        descriptor.storageMode = MTLStorageMode.shared
        guard let fallback = device.makeTexture(descriptor: descriptor) else {
            return nil
        }

        let pixel: [Half] = [1, 1, 1, 1]
        pixel.withUnsafeBytes { raw in
            fallback.replace(
                region: MTLRegionMake2D(0, 0, 1, 1),
                mipmapLevel: 0,
                withBytes: raw.baseAddress!,
                bytesPerRow: 4 * MemoryLayout<Half>.stride
            )
        }
        return fallback
    }

    private func makeRegionsBuffer(regions: [GPUPathTracerTextureRegion]) -> MTLBuffer? {
        regions.withUnsafeBytes { bytes in
            guard let baseAddress = bytes.baseAddress else { return nil }
            return device.makeBuffer(bytes: baseAddress, length: bytes.count, options: .storageModeShared)
        }
    }

    // MARK: - Scheduling

    private func scheduleBuildIfNeeded(
        for references: [TextureReference],
        key: [TextureReferenceContentKey],
        byteBudget: Int,
        gpuTiles: GPUTileSource?
    ) {
        precondition(
            key.allSatisfy { $0.reference.dynamicFrameSnapshot == nil },
            "path-tracer content keys must not retain frame-pinned pixels")

        // Returning to the generation already being built makes that active request the latest again;
        // discard any superseded waiter instead of building it afterward.
        if let activeBuild,
           activeBuild.epoch == buildEpoch,
           activeBuild.key == key,
           activeBuild.byteBudget == byteBudget {
            queuedBuild = nil
            return
        }
        if let queuedBuild,
           queuedBuild.metadata.epoch == buildEpoch,
           queuedBuild.metadata.key == key,
           queuedBuild.metadata.byteBudget == byteBudget {
            return
        }

        nextAsyncBuildID &+= 1
        let request = AsyncBuildRequest(
            metadata: AsyncBuildMetadata(
                id: nextAsyncBuildID,
                epoch: buildEpoch,
                key: key,
                byteBudget: byteBudget),
            references: references,
            residentLayout: appendableResidentLayout(for: key, byteBudget: byteBudget),
            gpuTiles: gpuTiles)
        guard activeBuild != nil else {
            startAsyncBuild(request)
            return
        }

        // Latest-wins bounded coalescing: replacing this single value releases the previous queued
        // request and its pinned full snapshots immediately. At most the active request and this one
        // latest waiter can retain historical pixels.
        queuedBuild = request
    }

    /// The resident layout, but only when this request is genuinely *additive*: every reference already
    /// packed is still referenced and the budget is unchanged. A removed or replaced reference (a dynamic
    /// texture advancing a frame, for instance) would leave its tile stranded, and a new budget must
    /// re-plan every tile's resolution, so those keep the full-repack path where the atlas is sized to
    /// what the scene actually uses.
    private func appendableResidentLayout(
        for key: [TextureReferenceContentKey],
        byteBudget: Int
    ) -> ResidentLayout? {
        guard let residentLayout,
              residentLayout.byteBudget == byteBudget,
              !pageTextures.isEmpty,
              !residentLayout.tilesByReference.isEmpty else {
            return nil
        }
        let requested = Set(key.map(\.reference))
        guard residentLayout.tilesByReference.keys.allSatisfy({ requested.contains($0) }) else {
            return nil
        }
        return residentLayout
    }

    private func startAsyncBuild(_ request: AsyncBuildRequest) {
        precondition(activeBuild == nil, "only one texture-atlas build may be active")
        activeBuild = request.metadata
        storedRebuildCount += 1
        let buildQueue = buildQueue
        let completionQueue = completionQueue
        buildQueue.async { [request, weak self] in
            guard let owner = self else { return }
            let product = owner.makeBuildProduct(request: request)
            completionQueue.async { [weak owner] in
                owner?.completeBuild(product, request: request)
            }
        }
    }

    /// Runs on the build queue. Prefers the incremental append — decode and place only the added
    /// references — and falls back to a full repack when the request is not additive or the additions do
    /// not fit the resident pages. Touches no mutable state; `device` is immutable.
    private func makeBuildProduct(request: AsyncBuildRequest) -> BuildProduct? {
        if let resident = request.residentLayout,
           let update = Self.makeAppendUpdate(
               references: request.references,
               key: request.metadata.key,
               resident: resident,
               gpuTiles: request.gpuTiles
           ) {
            return .append(update)
        }
        guard let atlas = makePackedAtlas(
            references: request.references,
            byteBudget: request.metadata.byteBudget,
            gpuTiles: request.gpuTiles
        ) else { return nil }
        return .full(atlas)
    }

    private func completeBuild(
        _ product: BuildProduct?,
        request: AsyncBuildRequest
    ) {
        withStateLock {
            guard activeBuild?.id == request.metadata.id else { return }
            activeBuild = nil

            if request.metadata.epoch == buildEpoch,
               requestedReferencesKey == request.metadata.key,
               requestedByteBudget == request.metadata.byteBudget {
                // Invoked after acceptance and before publication while holding `stateLock`. Tests can
                // deterministically prove that a concurrent reset cannot return and then be overwritten
                // by this older completion.
                testHooks.acceptedAsyncBuild?()
                if case .append(let update) = product, applyAppend(update, request: request) {
                    // Applied in place; nothing else to publish.
                } else if case .full(let atlas) = product,
                          installPackedAtlas(atlas, key: request.metadata.key, byteBudget: request.metadata.byteBudget) {
                    // Published the freshly built pages.
                } else {
                    installFallbackAtlas(
                        for: request.references,
                        key: request.metadata.key,
                        byteBudget: request.metadata.byteBudget)
                }
            }

            startLatestQueuedBuildIfNeeded()
        }
    }

    private func withStateLock<T>(_ body: () throws -> T) rethrows -> T {
        stateLock.lock()
        defer { stateLock.unlock() }
        return try body()
    }

    private func startLatestQueuedBuildIfNeeded() {
        guard activeBuild == nil, let request = queuedBuild else { return }
        queuedBuild = nil
        guard request.metadata.epoch == buildEpoch,
              requestedReferencesKey == request.metadata.key,
              requestedByteBudget == request.metadata.byteBudget else { return }
        if referencesKey == request.metadata.key,
           residentByteBudget == request.metadata.byteBudget,
           regionsBuffer != nil {
            return
        }
        startAsyncBuild(request)
    }

    // MARK: - Incremental append

    /// Runs on the build queue. Decodes only the references the resident atlas does not already hold,
    /// continues the resident shelf packing to place them, and returns their bordered tiles plus the full
    /// region table. Returns `nil` when a new tile cannot fit its resident page — the caller then repacks.
    ///
    /// Appended tiles are placed at source resolution: the pages are already allocated, so filling their
    /// free space never grows the atlas past the budget it was planned under.
    private nonisolated static func makeAppendUpdate(
        references: [TextureReference],
        key: [TextureReferenceContentKey],
        resident: ResidentLayout,
        gpuTiles: GPUTileSource?
    ) -> AppendUpdate? {
        let border = borderPixels
        var layout = resident
        var tiles: [AppendedTile] = []
        var regions = Array(repeating: invalidRegion, count: max(references.count, 1))

        for (index, contentKey) in key.enumerated() {
            let residentTile = layout.tilesByReference[contentKey.reference]
            if let residentTile, residentTile.contentKey == contentKey {
                regions[index] = residentTile.region
                continue
            }
            guard references.indices.contains(index),
                  let descriptor = describeSource(reference: references[index], sourceIndex: index) else {
                continue
            }

            // A resident reference whose *content* advanced (an animated surface) keeps its tile: the
            // pixels are re-uploaded in place at the tile's resident extent, nothing is repacked, and
            // every other region is untouched.
            if let residentTile,
               residentTile.page == descriptor.page,
               residentTile.sourceWidth == descriptor.sourceWidth,
               residentTile.sourceHeight == descriptor.sourceHeight {
                guard let image = loadImage(
                    reference: references[index],
                    descriptor: descriptor,
                    width: residentTile.width,
                    height: residentTile.height,
                    gpuTiles: gpuTiles
                ) else { continue }
                tiles.append(makeTile(
                    image: image,
                    originX: residentTile.x - border,
                    originY: residentTile.y - border,
                    border: border
                ))
                regions[index] = residentTile.region
                layout.tilesByReference[contentKey.reference] = ResidentTile(
                    region: residentTile.region,
                    contentKey: contentKey,
                    page: residentTile.page,
                    x: residentTile.x,
                    y: residentTile.y,
                    width: residentTile.width,
                    height: residentTile.height,
                    sourceWidth: residentTile.sourceWidth,
                    sourceHeight: residentTile.sourceHeight
                )
                continue
            }

            guard var page = layout.pages[descriptor.page] else { return nil }
            let tileWidth = descriptor.sourceWidth + border * 2
            let tileHeight = descriptor.sourceHeight + border * 2
            guard tileWidth <= page.width, tileHeight <= page.height else { return nil }
            if page.cursorX + tileWidth > page.width {
                page.cursorY += page.rowHeight
                page.cursorX = 0
                page.rowHeight = 0
            }
            guard page.cursorY + tileHeight <= page.height else { return nil }
            guard let image = loadImage(
                reference: references[index],
                descriptor: descriptor,
                width: descriptor.sourceWidth,
                height: descriptor.sourceHeight,
                gpuTiles: gpuTiles
            ) else { continue }

            let placement = Placement(
                sourceIndex: index,
                page: descriptor.page,
                x: page.cursorX + border,
                y: page.cursorY + border,
                width: image.width,
                height: image.height,
                sourceWidth: descriptor.sourceWidth,
                sourceHeight: descriptor.sourceHeight,
                isTwoChannel: descriptor.isTwoChannel
            )
            tiles.append(makeTile(
                image: image,
                originX: page.cursorX,
                originY: page.cursorY,
                border: border
            ))
            let region = makeRegion(placement: placement, atlasWidth: page.width, atlasHeight: page.height)
            regions[index] = region
            layout.tilesByReference[contentKey.reference] = ResidentTile(
                region: region,
                contentKey: contentKey,
                page: descriptor.page,
                x: placement.x,
                y: placement.y,
                width: image.width,
                height: image.height,
                sourceWidth: descriptor.sourceWidth,
                sourceHeight: descriptor.sourceHeight
            )
            page.cursorX += tileWidth
            page.rowHeight = max(page.rowHeight, tileHeight)
            layout.pages[descriptor.page] = page
        }

        guard !tiles.isEmpty else { return nil }
        return AppendUpdate(tiles: tiles, regions: regions, layout: layout)
    }

    /// Packs one decoded image into its own bordered scratch buffer, ready to be uploaded as a single
    /// region. Resident atlas pixels are never read back.
    private nonisolated static func makeTile(
        image: SourceImage,
        originX: Int,
        originY: Int,
        border: Int
    ) -> AppendedTile {
        let tileWidth = image.width + border * 2
        let tileHeight = image.height + border * 2
        var tileBytes = [UInt8](repeating: 0, count: tileWidth * tileHeight * image.page.bytesPerTexel)
        copy(
            image: image,
            into: &tileBytes,
            atlasWidth: tileWidth,
            placement: Placement(
                sourceIndex: image.sourceIndex,
                page: image.page,
                x: border,
                y: border,
                width: image.width,
                height: image.height,
                sourceWidth: image.width,
                sourceHeight: image.height
            )
        )
        return AppendedTile(
            page: image.page,
            x: originX,
            y: originY,
            width: tileWidth,
            height: tileHeight,
            bytes: tileBytes
        )
    }

    // MARK: - Full build

    /// Plans the pages under the byte budget, allocates them, and streams every tile into place. Runs on
    /// the build queue (or under the state lock for a synchronous build); the only state it reads is the
    /// immutable device.
    private func makePackedAtlas(
        references: [TextureReference],
        byteBudget: Int,
        gpuTiles: GPUTileSource?
    ) -> PackedAtlas? {
        let descriptors = references.enumerated().compactMap { index, reference in
            Self.describeSource(reference: reference, sourceIndex: index)
        }
        guard !descriptors.isEmpty,
              let plan = plan(descriptors: descriptors, byteBudget: byteBudget) else {
            return nil
        }

        var pages: [Page: BuiltPage] = [:]
        for (page, layout) in plan.layout.pages {
            guard let texture = makePageTexture(page: page, width: layout.width, height: layout.height) else {
                return nil
            }
            pages[page] = BuiltPage(texture: texture, layout: layout)
        }

        let border = Self.borderPixels
        var regions = Array(repeating: Self.invalidRegion, count: max(references.count, 1))
        var placements: [Placement] = []
        placements.reserveCapacity(plan.layout.placements.count)
        var downscaledTileCount = 0
        let descriptorsByIndex = Dictionary(uniqueKeysWithValues: plan.descriptors.map { ($0.sourceIndex, $0) })
        var tileBytes: [UInt8] = []

        for placement in plan.layout.placements {
            guard let descriptor = descriptorsByIndex[placement.sourceIndex],
                  let built = pages[placement.page],
                  references.indices.contains(placement.sourceIndex),
                  let image = Self.loadImage(
                      reference: references[placement.sourceIndex],
                      descriptor: descriptor,
                      width: placement.width,
                      height: placement.height,
                      gpuTiles: gpuTiles
                  ) else {
                // The header promised an extent the decoder could not deliver: the reserved space stays
                // empty and the slot resolves to the material fallback, exactly as an unreadable file did.
                continue
            }
            let tileWidth = image.width + border * 2
            let tileHeight = image.height + border * 2
            let byteCount = tileWidth * tileHeight * image.page.bytesPerTexel
            if tileBytes.count < byteCount {
                tileBytes = [UInt8](repeating: 0, count: byteCount)
            }
            Self.copy(
                image: image,
                into: &tileBytes,
                atlasWidth: tileWidth,
                placement: Placement(
                    sourceIndex: image.sourceIndex,
                    page: image.page,
                    x: border,
                    y: border,
                    width: image.width,
                    height: image.height,
                    sourceWidth: descriptor.sourceWidth,
                    sourceHeight: descriptor.sourceHeight
                )
            )
            tileBytes.withUnsafeBytes { raw in
                guard let baseAddress = raw.baseAddress else { return }
                built.texture.replace(
                    region: MTLRegionMake2D(placement.x - border, placement.y - border, tileWidth, tileHeight),
                    mipmapLevel: 0,
                    withBytes: baseAddress,
                    bytesPerRow: tileWidth * image.page.bytesPerTexel
                )
            }
            regions[placement.sourceIndex] = Self.makeRegion(
                placement: placement,
                atlasWidth: built.layout.width,
                atlasHeight: built.layout.height
            )
            placements.append(placement)
            if descriptor.isDownscaled { downscaledTileCount += 1 }
        }

        return PackedAtlas(
            pages: pages,
            placements: placements,
            regions: regions,
            downscaledTileCount: downscaledTileCount
        )
    }

    private func makePageTexture(page: Page, width: Int, height: Int) -> MTLTexture? {
        let descriptor = Self.pageTextureDescriptor(page: page, width: width, height: height)
        return device.makeTexture(descriptor: descriptor)
    }

    private nonisolated static func pageTextureDescriptor(page: Page, width: Int, height: Int) -> MTLTextureDescriptor {
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: page.pixelFormat,
            width: width,
            height: height,
            mipmapped: false
        )
        descriptor.usage = [MTLTextureUsage.shaderRead]
        descriptor.storageMode = MTLStorageMode.shared
        return descriptor
    }

    // MARK: - Budget planning

    private struct Plan: Sendable {
        var descriptors: [SourceDescriptor]
        var layout: AtlasLayout
    }

    /// Packs every page and, while the pages together exceed `byteBudget` (or a page cannot fit the
    /// device's maximum texture extent), halves the largest tiles and packs again. The largest class
    /// shrinks first and together, so a texture set of equal-sized maps degrades uniformly rather than
    /// leaving one map sharp beside its blurred neighbour.
    private func plan(descriptors: [SourceDescriptor], byteBudget: Int) -> Plan? {
        var descriptors = descriptors
        while true {
            if let layout = Self.pack(descriptors: descriptors, maxDimension: Self.maxAtlasDimension),
               plannedByteCount(of: layout) <= byteBudget {
                return Plan(descriptors: descriptors, layout: layout)
            }
            let largestArea = descriptors.reduce(0) { max($0, $1.width * $1.height) }
            guard largestArea > 1 else {
                // Nothing left to halve. Publish whatever packs (a few 1×1 tiles) rather than nothing.
                return Self.pack(descriptors: descriptors, maxDimension: Self.maxAtlasDimension).map {
                    Plan(descriptors: descriptors, layout: $0)
                }
            }
            let threshold = largestArea / 2
            for index in descriptors.indices where descriptors[index].width * descriptors[index].height > threshold {
                descriptors[index].width = max(1, descriptors[index].width / 2)
                descriptors[index].height = max(1, descriptors[index].height / 2)
            }
        }
    }

    /// The device's own allocation size for the planned pages, so the budget compares against what
    /// `allocatedSize` will report (tile padding included) rather than a flat `width × height × bpp`.
    private func plannedByteCount(of layout: AtlasLayout) -> Int {
        layout.pages.reduce(0) { total, entry in
            let descriptor = Self.pageTextureDescriptor(page: entry.key, width: entry.value.width, height: entry.value.height)
            let planned = device.heapTextureSizeAndAlign(descriptor: descriptor).size
            let flat = entry.value.width * entry.value.height * entry.key.bytesPerTexel
            return total + max(planned, flat)
        }
    }

    // MARK: - Packing

    private nonisolated static func pack(
        descriptors: [SourceDescriptor],
        maxDimension: Int
    ) -> AtlasLayout? {
        var pages: [Page: PageLayout] = [:]
        var placements: [Placement] = []
        placements.reserveCapacity(descriptors.count)
        for page in Page.allCases {
            let pageDescriptors = descriptors.filter { $0.page == page }
            guard !pageDescriptors.isEmpty else { continue }
            guard let (layout, pagePlacements) = packPage(
                page: page,
                descriptors: pageDescriptors,
                maxDimension: maxDimension
            ) else { return nil }
            pages[page] = layout
            placements.append(contentsOf: pagePlacements)
        }
        return AtlasLayout(pages: pages, placements: placements)
    }

    /// Shelf-packs one page, trying a handful of candidate widths around `sqrt(area)` and keeping the
    /// smallest resulting extent. Neither dimension is rounded to a power of two: the old
    /// `nextPowerOfTwo(sqrt(area))` width and power-of-two height rounded a 65-tile 1K set to
    /// 16384 × 8192 for ~68 M texels of content. Sampling is unaffected — regions are normalized against
    /// the actual extent, so the same texels are addressed either way.
    private nonisolated static func packPage(
        page: Page,
        descriptors: [SourceDescriptor],
        maxDimension: Int
    ) -> (PageLayout, [Placement])? {
        let border = borderPixels
        let sortedDescriptors = descriptors.sorted {
            if $0.height == $1.height {
                if $0.width == $1.width { return $0.sourceIndex < $1.sourceIndex }
                return $0.width > $1.width
            }
            return $0.height > $1.height
        }
        let widestTile = sortedDescriptors.reduce(1) { max($0, $1.width + border * 2) }
        guard widestTile <= maxDimension else { return nil }
        let totalArea = sortedDescriptors.reduce(0) {
            $0 + ($1.width + border * 2) * ($1.height + border * 2)
        }
        let base = min(maxDimension, max(widestTile, Int(Double(max(totalArea, 1)).squareRoot().rounded(.up))))

        var candidates: Set<Int> = [base, maxDimension]
        for quarter in 3...8 {
            candidates.insert(min(maxDimension, max(widestTile, base * quarter / 4)))
        }
        var multiple = max(1, base / 2 / widestTile)
        while multiple * widestTile <= min(maxDimension, base * 2) {
            candidates.insert(multiple * widestTile)
            multiple += 1
        }

        var best: (PageLayout, [Placement])?
        var bestArea = Int.max
        for width in candidates.sorted() {
            guard width >= widestTile, width <= maxDimension,
                  let candidate = packPage(page: page, sortedDescriptors: sortedDescriptors, atlasWidth: width, maxDimension: maxDimension) else {
                continue
            }
            let area = candidate.0.width * candidate.0.height
            if area < bestArea {
                bestArea = area
                best = candidate
            }
        }
        return best
    }

    private nonisolated static func packPage(
        page: Page,
        sortedDescriptors: [SourceDescriptor],
        atlasWidth: Int,
        maxDimension: Int
    ) -> (PageLayout, [Placement])? {
        let border = borderPixels
        var x = 0
        var y = 0
        var rowHeight = 0
        var placements: [Placement] = []
        placements.reserveCapacity(sortedDescriptors.count)

        for descriptor in sortedDescriptors {
            let tileWidth = descriptor.width + border * 2
            let tileHeight = descriptor.height + border * 2
            guard tileWidth <= atlasWidth, tileHeight <= maxDimension else { return nil }
            if x + tileWidth > atlasWidth {
                y += rowHeight
                x = 0
                rowHeight = 0
            }
            guard y + tileHeight <= maxDimension else { return nil }

            placements.append(Placement(
                sourceIndex: descriptor.sourceIndex,
                page: page,
                x: x + border,
                y: y + border,
                width: descriptor.width,
                height: descriptor.height,
                sourceWidth: descriptor.sourceWidth,
                sourceHeight: descriptor.sourceHeight,
                isTwoChannel: descriptor.isTwoChannel
            ))
            x += tileWidth
            rowHeight = max(rowHeight, tileHeight)
        }

        // Height leaves room for one more shelf so a later frame that brings a material into view can
        // append into free space instead of repacking every texture. That single shelf is the only
        // headroom: the previous power-of-two rounding could add up to a full atlas of empty rows.
        let tightHeight = max(1, y + rowHeight)
        guard tightHeight <= maxDimension else { return nil }
        let atlasHeight = min(maxDimension, tightHeight + rowHeight)
        return (
            PageLayout(width: atlasWidth, height: atlasHeight, cursorX: x, cursorY: y, rowHeight: rowHeight),
            placements
        )
    }

    private nonisolated static func makeRegion(
        placement: Placement,
        atlasWidth: Int,
        atlasHeight: Int
    ) -> GPUPathTracerTextureRegion {
        GPUPathTracerTextureRegion(
            originAndScale: SIMD4<Float>(
                Float(placement.x) / Float(atlasWidth),
                Float(placement.y) / Float(atlasHeight),
                Float(placement.width) / Float(atlasWidth),
                Float(placement.height) / Float(atlasHeight)
            ),
            // xy = the packed tile's texel size (the extent actually resident, budget halving included);
            // z = 2 for a two-channel normal source (its Z is rebuilt), else 1;
            // w = the page index `pt_atlas_sample` switches on.
            texelSizeAndFlags: SIMD4<Float>(
                1 / Float(max(placement.width, 1)),
                1 / Float(max(placement.height, 1)),
                placement.isTwoChannel ? 2 : 1,
                Float(placement.page.rawValue)
            )
        )
    }

    private nonisolated static var invalidRegion: GPUPathTracerTextureRegion {
        GPUPathTracerTextureRegion(
            originAndScale: SIMD4<Float>(0, 0, 0, 0),
            texelSizeAndFlags: SIMD4<Float>(0, 0, 0, 0)
        )
    }

    private nonisolated static func isValid(_ region: GPUPathTracerTextureRegion) -> Bool {
        region.originAndScale.z > 0 && region.originAndScale.w > 0
    }

    private nonisolated static func contentKey(
        for references: [TextureReference]
    ) -> [TextureReferenceContentKey] {
        references.map(\.contentKey)
    }

    private nonisolated static func sanitizedByteBudget(_ byteBudget: Int) -> Int {
        min(
            max(byteBudget, RendererPathTracerSettings.minimumMaterialTextureAtlasByteBudget),
            RendererPathTracerSettings.maximumMaterialTextureAtlasByteBudget
        )
    }

    // MARK: - Source description

    /// Reads a reference's extent and page without decoding its pixels — an image file's header, or an
    /// in-memory asset's metadata — so the pack and the budget can be planned before any decode.
    private nonisolated static func describeSource(reference: TextureReference, sourceIndex: Int) -> SourceDescriptor? {
        let extent: (width: Int, height: Int, format: TextureAssetPixelFormat)?
        var isTwoChannel = false
        switch reference.source {
        case .file(let url):
            guard let source = CGImageSourceCreateWithURL(url as CFURL, nil),
                  let properties = CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [CFString: Any],
                  let width = (properties[kCGImagePropertyPixelWidth] as? NSNumber)?.intValue,
                  let height = (properties[kCGImagePropertyPixelHeight] as? NSNumber)?.intValue else {
                return nil
            }
            // Files are decoded through an 8-bit sRGB bitmap context (see `loadImage(url:)`).
            extent = (width, height, .rgba8Unorm)
        case .generated(let asset):
            extent = (asset.width, asset.height, asset.pixelFormat)
            isTwoChannel = asset.isTwoChannelNormalSource
        case .dynamic(let asset):
            extent = (asset.width, asset.height, asset.pixelFormat)
            isTwoChannel = asset.pixelFormat.channelCount == 2
        case .animated:
            // Animated references are expanded into their frames before they reach the atlas, so every
            // frame is packed once and selecting one is a slot change.
            return describeSource(reference: reference.resolvedFrame, sourceIndex: sourceIndex)
        case .external:
            // Raster-only: a host GPU texture has no CPU pixels to pack, and its content can change
            // every frame without a revision. `materialTextureReferences` already excludes it; an
            // absent descriptor keeps the region invalid so the sampler uses the material's scalar factor.
            return nil
        }
        guard let extent, extent.width > 0, extent.height > 0 else { return nil }
        return SourceDescriptor(
            sourceIndex: sourceIndex,
            page: Page.page(for: extent.format, colorEncoding: reference.colorEncoding),
            sourceWidth: extent.width,
            sourceHeight: extent.height,
            width: extent.width,
            height: extent.height,
            isTwoChannel: isTwoChannel
        )
    }

    // MARK: - Decoding

    /// Decodes a reference at the requested extent in its page's texel layout. `width`/`height` are the
    /// planned (possibly halved) extent; sources are box-filtered down to it.
    private nonisolated static func loadImage(
        reference: TextureReference,
        descriptor: SourceDescriptor,
        width: Int,
        height: Int,
        gpuTiles: GPUTileSource?
    ) -> SourceImage? {
        switch reference.source {
        case .file(let url):
            return loadImage(url: url, descriptor: descriptor, width: width, height: height)
        case .generated(let asset):
            // An 8-bit map on the GPU: no read back from disk, no CPU block decode or box filter. The CPU
            // decode below stays for what the GPU route cannot do (no mip level at the planned extent).
            if let gpuTiles, descriptor.page != .half,
               let bytes = gpuTiles.decoder.pixels(
                   of: asset,
                   colorEncoding: reference.colorEncoding,
                   residentTexture: gpuTiles.residentTexture(reference),
                   width: width,
                   height: height) {
                return SourceImage(sourceIndex: descriptor.sourceIndex, page: descriptor.page, width: width, height: height, bytes: bytes)
            }
            return loadImage(asset: asset, colorEncoding: reference.colorEncoding, descriptor: descriptor, width: width, height: height)
        case .dynamic(let asset):
            let retained = reference.dynamicFrameSnapshot ?? asset.fullSnapshot()
            guard let snapshot = asset.makeTextureAssetSnapshot(from: retained) else { return nil }
            return loadImage(asset: snapshot, colorEncoding: reference.colorEncoding, descriptor: descriptor, width: width, height: height)
        case .animated:
            return loadImage(
                reference: reference.resolvedFrame, descriptor: descriptor, width: width, height: height, gpuTiles: gpuTiles)
        case .external:
            return nil
        }
    }

    private nonisolated static func loadImage(
        url: URL,
        descriptor: SourceDescriptor,
        width: Int,
        height: Int
    ) -> SourceImage? {
        guard width > 0, height > 0,
              let source = CGImageSourceCreateWithURL(url as CFURL, nil),
              let cgImage = CGImageSourceCreateImageAtIndex(source, 0, nil),
              cgImage.width > 0,
              cgImage.height > 0,
              let colorSpace = CGColorSpace(name: CGColorSpace.sRGB) else {
            return nil
        }

        let bytesPerRow = width * 4
        var pixels = [UInt8](repeating: 0, count: width * height * 4)
        let bitmapInfo = CGImageAlphaInfo.premultipliedLast.rawValue
            | CGImageByteOrderInfo.order32Big.rawValue

        let drew = pixels.withUnsafeMutableBytes { rawBuffer -> Bool in
            guard let context = CGContext(
                data: rawBuffer.baseAddress,
                width: width,
                height: height,
                bitsPerComponent: 8,
                bytesPerRow: bytesPerRow,
                space: colorSpace,
                bitmapInfo: bitmapInfo
            ) else {
                return false
            }
            // Drawing into a smaller context is the budget's downscale; the interpolation only matters then.
            context.interpolationQuality = (width < cgImage.width || height < cgImage.height) ? .high : .none
            context.draw(cgImage, in: CGRect(x: 0, y: 0, width: width, height: height))
            return true
        }
        guard drew else { return nil }
        // The bitmap is authored sRGB bytes; the sRGB page decodes them in hardware and the linear page
        // reads them as data, so neither is converted here.
        return SourceImage(sourceIndex: descriptor.sourceIndex, page: descriptor.page, width: width, height: height, bytes: pixels)
    }

    private nonisolated static func loadImage(
        asset: TextureAsset,
        colorEncoding: ColorEncoding,
        descriptor: SourceDescriptor,
        width: Int,
        height: Int
    ) -> SourceImage? {
        guard width > 0, height > 0, asset.width > 0, asset.height > 0,
              let sourceBytes = asset.makeTightlyPackedBytes() else { return nil }
        switch asset.pixelFormat {
        case .rgba8Unorm where asset.channelSwizzle.isIdentity:
            guard sourceBytes.count >= asset.width * asset.height * 4 else { return nil }
            let bytes = downscaleRGBA8(sourceBytes, width: asset.width, height: asset.height, targetWidth: width, targetHeight: height)
            return SourceImage(sourceIndex: descriptor.sourceIndex, page: descriptor.page, width: width, height: height, bytes: bytes)
        case .rgba8Unorm, .rg8Unorm, .r8Unorm, .bc1RGBA, .bc2RGBA, .bc3RGBA, .bc4R, .bc5RG:
            // Expanded (and swizzled) to RGBA8 as the raster samples it; the 8-bit page stores that.
            guard let decoded = TexturePixelDecoding.rgba8(of: asset) else { return nil }
            let bytes = downscaleRGBA8(decoded, width: asset.width, height: asset.height, targetWidth: width, targetHeight: height)
            return SourceImage(sourceIndex: descriptor.sourceIndex, page: descriptor.page, width: width, height: height, bytes: bytes)
        case .rgba16Float:
            guard var linear = decodeHalfFloatPixels(
                sourceBytes: sourceBytes, width: asset.width, height: asset.height, colorEncoding: colorEncoding
            ) else { return nil }
            if !asset.channelSwizzle.isIdentity {
                for texel in stride(from: 0, to: linear.count - 3, by: 4) {
                    let mapped = asset.channelSwizzle.apply(
                        SIMD4<Float>(linear[texel], linear[texel + 1], linear[texel + 2], linear[texel + 3]), one: 1)
                    linear[texel] = mapped.x; linear[texel + 1] = mapped.y
                    linear[texel + 2] = mapped.z; linear[texel + 3] = mapped.w
                }
            }
            let scaled = downscaleFloatRGBA(linear, width: asset.width, height: asset.height, targetWidth: width, targetHeight: height)
            var halves = [Half](repeating: 0, count: scaled.count)
            for index in scaled.indices {
                halves[index] = Half(scaled[index])
            }
            let bytes = halves.withUnsafeBytes { Array($0) }
            return SourceImage(sourceIndex: descriptor.sourceIndex, page: descriptor.page, width: width, height: height, bytes: bytes)
        }
    }

    /// Converts native-endian IEEE-754 binary16 RGBA pixels to linear floats. Linear references preserve
    /// finite HDR values above one; sRGB references use the same channel decode as RGBA8 assets
    /// (including its authored-space 0...1 clamp). Alpha remains linear data.
    private nonisolated static func decodeHalfFloatPixels(
        sourceBytes: [UInt8],
        width: Int,
        height: Int,
        colorEncoding: ColorEncoding
    ) -> [Float]? {
        let pixelCount = width * height
        let componentCount = pixelCount * 4
        guard sourceBytes.count >= componentCount * MemoryLayout<Half>.stride else { return nil }

        var pixels = [Float](repeating: 0, count: componentCount)
        sourceBytes.withUnsafeBytes { raw in
            for pixelIndex in 0..<pixelCount {
                let componentIndex = pixelIndex * 4
                func value(_ channel: Int) -> Float {
                    let bitPattern = raw.loadUnaligned(
                        fromByteOffset: (componentIndex + channel) * MemoryLayout<Half>.stride,
                        as: UInt16.self)
                    return Float(Half(bitPattern: bitPattern))
                }
                let linear = colorEncoding.decodeToLinear(Vector3(value(0), value(1), value(2)))
                pixels[componentIndex] = clampedFinite(linear.x)
                pixels[componentIndex + 1] = clampedFinite(linear.y)
                pixels[componentIndex + 2] = clampedFinite(linear.z)
                pixels[componentIndex + 3] = clampedFinite(value(3))
            }
        }
        return pixels
    }

    /// Box-filters tightly packed RGBA8 pixels to a smaller extent (identity when the extents match).
    /// Each target texel averages the source block that maps onto it, so odd extents are covered exactly.
    private nonisolated static func downscaleRGBA8(
        _ source: [UInt8],
        width: Int,
        height: Int,
        targetWidth: Int,
        targetHeight: Int
    ) -> [UInt8] {
        if targetWidth == width && targetHeight == height {
            let byteCount = width * height * 4
            return source.count == byteCount ? source : Array(source.prefix(byteCount))
        }
        var result = [UInt8](repeating: 0, count: targetWidth * targetHeight * 4)
        source.withUnsafeBufferPointer { input in
            result.withUnsafeMutableBufferPointer { output in
                for targetY in 0..<targetHeight {
                    let y0 = targetY * height / targetHeight
                    let y1 = max(y0 + 1, (targetY + 1) * height / targetHeight)
                    for targetX in 0..<targetWidth {
                        let x0 = targetX * width / targetWidth
                        let x1 = max(x0 + 1, (targetX + 1) * width / targetWidth)
                        var sums = (0, 0, 0, 0)
                        for y in y0..<y1 {
                            var offset = (y * width + x0) * 4
                            for _ in x0..<x1 {
                                sums.0 += Int(input[offset])
                                sums.1 += Int(input[offset + 1])
                                sums.2 += Int(input[offset + 2])
                                sums.3 += Int(input[offset + 3])
                                offset += 4
                            }
                        }
                        let count = (y1 - y0) * (x1 - x0)
                        let outputOffset = (targetY * targetWidth + targetX) * 4
                        output[outputOffset] = UInt8((sums.0 + count / 2) / count)
                        output[outputOffset + 1] = UInt8((sums.1 + count / 2) / count)
                        output[outputOffset + 2] = UInt8((sums.2 + count / 2) / count)
                        output[outputOffset + 3] = UInt8((sums.3 + count / 2) / count)
                    }
                }
            }
        }
        return result
    }

    private nonisolated static func downscaleFloatRGBA(
        _ source: [Float],
        width: Int,
        height: Int,
        targetWidth: Int,
        targetHeight: Int
    ) -> [Float] {
        if targetWidth == width && targetHeight == height {
            return source
        }
        var result = [Float](repeating: 0, count: targetWidth * targetHeight * 4)
        for targetY in 0..<targetHeight {
            let y0 = targetY * height / targetHeight
            let y1 = max(y0 + 1, (targetY + 1) * height / targetHeight)
            for targetX in 0..<targetWidth {
                let x0 = targetX * width / targetWidth
                let x1 = max(x0 + 1, (targetX + 1) * width / targetWidth)
                var sums = SIMD4<Float>(repeating: 0)
                for y in y0..<y1 {
                    for x in x0..<x1 {
                        let offset = (y * width + x) * 4
                        sums += SIMD4<Float>(source[offset], source[offset + 1], source[offset + 2], source[offset + 3])
                    }
                }
                let average = sums / Float((y1 - y0) * (x1 - x0))
                let outputOffset = (targetY * targetWidth + targetX) * 4
                result[outputOffset] = average.x
                result[outputOffset + 1] = average.y
                result[outputOffset + 2] = average.z
                result[outputOffset + 3] = average.w
            }
        }
        return result
    }

    // MARK: - Tile copy

    /// Blits one decoded image into a bordered tile buffer, plus the clamped border ring that keeps
    /// bilinear sampling from bleeding across tiles. Works on raw bytes with the page's texel stride,
    /// so every page shares one copy.
    ///
    /// - Performance: the interior of every row is one bulk copy of `image.width * bytesPerTexel` bytes.
    ///   A per-texel loop dominated Debug profiles entirely (unspecialized generic iteration and metadata
    ///   instantiation), and a texture atlas copy is a rectangular blit, not a per-texel computation.
    private nonisolated static func copy(
        image: SourceImage,
        into atlasBytes: inout [UInt8],
        atlasWidth: Int,
        placement: Placement
    ) {
        let border = borderPixels
        let bytesPerTexel = image.page.bytesPerTexel
        let rowBytes = image.width * bytesPerTexel
        guard rowBytes > 0, image.height > 0, image.bytes.count >= rowBytes * image.height else { return }

        atlasBytes.withUnsafeMutableBufferPointer { atlas in
            image.bytes.withUnsafeBufferPointer { source in
                guard let atlasBase = atlas.baseAddress, let sourceBase = source.baseAddress else { return }
                // Row range matches the historical loop exactly: `border` rows above, the image, one row
                // below — each clamped to the nearest source row.
                for localY in -border...image.height {
                    let sourceY = min(image.height - 1, max(0, localY))
                    let sourceRow = sourceBase + sourceY * rowBytes
                    let atlasRowStart = ((placement.y + localY) * atlasWidth + placement.x) * bytesPerTexel
                    atlasBase.advanced(by: atlasRowStart).update(from: sourceRow, count: rowBytes)
                    // Left border columns replicate the row's first texel, the trailing column its last.
                    for column in 1...border {
                        atlasBase.advanced(by: atlasRowStart - column * bytesPerTexel)
                            .update(from: sourceRow, count: bytesPerTexel)
                    }
                    atlasBase.advanced(by: atlasRowStart + rowBytes)
                        .update(
                            from: sourceRow + rowBytes - bytesPerTexel,
                            count: bytesPerTexel
                        )
                }
            }
        }
    }

    private nonisolated static func clampedFinite(_ value: Float) -> Float {
        guard value.isFinite else { return 1 }
        return min(max(value, 0), 65504)
    }
}

import CoreGraphics
import Foundation
import ImageIO
import Metal

struct MetalPathTracerTextureAtlasFrame {
    var texture: MTLTexture
    var regionsBuffer: MTLBuffer
    var regionCount: Int
    var contentRevision: UInt64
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
final class MetalPathTracerTextureAtlas: @unchecked Sendable {
    private struct SourceImage: Sendable {
        var sourceIndex: Int
        var width: Int
        var height: Int
        var pixels: [Float16]
    }

    private struct Placement: Sendable {
        var sourceIndex: Int
        var x: Int
        var y: Int
        var width: Int
        var height: Int
    }

    /// A shelf-packer result: the atlas extent, where each source image sits, and the packing cursor left
    /// over at the end. The cursor is what makes a later *incremental* append possible — new tiles
    /// continue the same shelves instead of forcing a repack of everything already resident.
    private struct AtlasLayout: Sendable {
        var width: Int
        var height: Int
        var placements: [Placement]
        var cursorX: Int
        var cursorY: Int
        var rowHeight: Int
    }

    private struct PackedAtlas: Sendable {
        var layout: AtlasLayout
        var pixels: [Float16]
        var regions: [GPUPathTracerTextureRegion]

        var width: Int { layout.width }
        var height: Int { layout.height }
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
        var x: Int
        var y: Int
        var width: Int
        var height: Int
    }

    /// The layout currently resident in ``texture``, retained so a frame that only *adds* references, or
    /// advances the content of resident ones, can update just those tiles.
    private struct ResidentLayout: Sendable {
        var width: Int
        var height: Int
        var cursorX: Int
        var cursorY: Int
        var rowHeight: Int
        var tilesByReference: [TextureReference: ResidentTile]
    }

    /// One newly packed tile, already bordered, ready for a direct `replace(region:)` into the resident
    /// texture.
    private struct AppendedTile: Sendable {
        var x: Int
        var y: Int
        var width: Int
        var height: Int
        var pixels: [Float16]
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
    }

    /// The single latest request allowed to wait behind the active build. Its references intentionally
    /// retain exact pinned pixels; replacing this value immediately releases the superseded generation.
    private struct AsyncBuildRequest: Sendable {
        var metadata: AsyncBuildMetadata
        var references: [TextureReference]
        /// Non-nil when the request may be satisfied incrementally: every resident reference is still
        /// present, so only the added ones need decoding, placing, and uploading. The build falls back to
        /// a full repack when the additions do not fit the resident atlas.
        var residentLayout: ResidentLayout?
    }

    private nonisolated static let borderPixels = 1
    private nonisolated static let maxAtlasDimension = 16_384

    private let device: MTLDevice
    private let buildQueue = DispatchQueue(label: "Atomic.MetalPathTracerTextureAtlas", qos: .userInitiated)
    private let completionQueue: DispatchQueue
    private let testHooks: MetalPathTracerTextureAtlasTestHooks
    private let stateLock = NSLock()
    private var requestedReferencesKey: [TextureReferenceContentKey] = []
    private var activeBuild: AsyncBuildMetadata?
    private var queuedBuild: AsyncBuildRequest?
    private var buildEpoch: UInt64 = 0
    private var nextAsyncBuildID: UInt64 = 0
    private var referencesKey: [TextureReferenceContentKey]?
    private var texture: MTLTexture?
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

    init(
        device: MTLDevice,
        completionQueue: DispatchQueue = .main,
        testHooks: MetalPathTracerTextureAtlasTestHooks = .init()
    ) {
        self.device = device
        self.completionQueue = completionQueue
        self.testHooks = testHooks
    }

    var memoryByteCount: Int {
        withStateLock {
            (texture?.allocatedSize ?? 0)
                + (regionsBuffer?.length ?? 0)
                + (partialRegionsBuffer?.length ?? 0)
        }
    }

    var hasPendingBuild: Bool {
        withStateLock {
            let activeMatches = activeBuild.map {
                $0.epoch == buildEpoch && $0.key == requestedReferencesKey
            } ?? false
            let queuedMatches = queuedBuild.map {
                $0.metadata.epoch == buildEpoch && $0.metadata.key == requestedReferencesKey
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

    func isReady(for references: [TextureReference]) -> Bool {
        let key = Self.contentKey(for: references)
        return withStateLock {
            referencesKey == key && texture != nil && regionsBuffer != nil
        }
    }

    func reset() {
        withStateLock {
            buildEpoch &+= 1
            requestedReferencesKey = []
            queuedBuild = nil
            referencesKey = nil
            texture = nil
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

    func frame(
        for references: [TextureReference],
        allowsSynchronousBuild: Bool = false
    ) -> MetalPathTracerTextureAtlasFrame? {
        withStateLock {
            let key = Self.contentKey(for: references)
            requestedReferencesKey = key
            if referencesKey == key,
               let texture,
               let regionsBuffer {
                // A physically active stale request may finish, but no superseded queued payload should
                // survive once the latest requested content is already resident.
                queuedBuild = nil
                return MetalPathTracerTextureAtlasFrame(
                    texture: texture,
                    regionsBuffer: regionsBuffer,
                    regionCount: regionCount,
                    contentRevision: contentRevision
                )
            }

            if references.isEmpty {
                queuedBuild = nil
                partialRegionsKey = nil
                partialRegionsBuffer = nil
                return fallbackFrame(referenceCount: 0)
            }

            if allowsSynchronousBuild {
                // Invalidate any physically active async result without pretending its task disappeared.
                // The task remains `activeBuild` until its completion callback drains it, preserving the
                // active+one-latest backpressure invariant.
                buildEpoch &+= 1
                queuedBuild = nil
                buildSynchronously(for: references, key: key)
                if referencesKey == key,
                   let texture,
                   let regionsBuffer {
                    return MetalPathTracerTextureAtlasFrame(
                        texture: texture,
                        regionsBuffer: regionsBuffer,
                        regionCount: regionCount,
                        contentRevision: contentRevision
                    )
                }
                return fallbackFrame(referenceCount: references.count)
            }

            scheduleBuildIfNeeded(for: references, key: key)
            if let reusableFrame = partiallyReusableFrame(for: references, key: key) {
                return reusableFrame
            }
            return fallbackFrame(referenceCount: references.count)
        }
    }

    private func partiallyReusableFrame(
        for references: [TextureReference],
        key: [TextureReferenceContentKey]
    ) -> MetalPathTracerTextureAtlasFrame? {
        guard let referencesKey,
              let texture,
              !regions.isEmpty else {
            return nil
        }

        if partialRegionsKey == key,
           let partialRegionsBuffer {
            return MetalPathTracerTextureAtlasFrame(
                texture: texture,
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
        return MetalPathTracerTextureAtlasFrame(
            texture: texture,
            regionsBuffer: partialBuffer,
            regionCount: references.count,
            contentRevision: contentRevision
        )
    }

    private func buildSynchronously(
        for references: [TextureReference],
        key: [TextureReferenceContentKey]
    ) {
        storedRebuildCount += 1
        let atlas = Self.makePackedAtlas(references: references)
        guard let atlas,
              let texture = makeAtlasTexture(atlas),
              let regionsBuffer = makeRegionsBuffer(regions: atlas.regions) else {
            installFallbackAtlas(for: references, key: key)
            return
        }
        referencesKey = key
        regionCount = references.count
        contentRevision &+= 1
        self.texture = texture
        self.regionsBuffer = regionsBuffer
        self.regions = atlas.regions
        self.residentLayout = Self.residentLayout(of: atlas, key: key)
        partialRegionsKey = nil
        partialRegionsBuffer = nil
    }

    /// Uploads an incremental build's new tiles into the resident texture and republishes the region
    /// table. Everything already packed stays exactly where it is, on the GPU and in the table.
    ///
    /// Returns `false` when the resident texture no longer matches the layout the build planned against
    /// (a reset or a full build landed in between), so the caller falls back to publishing a full atlas.
    private func applyAppend(_ update: AppendUpdate, request: AsyncBuildRequest) -> Bool {
        guard let texture,
              texture.width == update.layout.width,
              texture.height == update.layout.height,
              let regionsBuffer = makeRegionsBuffer(regions: update.regions) else {
            return false
        }
        let componentsPerPixel = 4
        for tile in update.tiles {
            tile.pixels.withUnsafeBytes { raw in
                guard let baseAddress = raw.baseAddress else { return }
                texture.replace(
                    region: MTLRegionMake2D(tile.x, tile.y, tile.width, tile.height),
                    mipmapLevel: 0,
                    withBytes: baseAddress,
                    bytesPerRow: tile.width * componentsPerPixel * MemoryLayout<Float16>.stride
                )
            }
        }
        referencesKey = request.metadata.key
        regionCount = request.references.count
        contentRevision &+= 1
        self.regionsBuffer = regionsBuffer
        self.regions = update.regions
        self.residentLayout = update.layout
        partialRegionsKey = nil
        partialRegionsBuffer = nil
        storedIncrementalUpdateCount += 1
        return true
    }

    private nonisolated static func residentLayout(
        of atlas: PackedAtlas,
        key: [TextureReferenceContentKey]
    ) -> ResidentLayout {
        var placementsByIndex: [Int: Placement] = [:]
        for placement in atlas.layout.placements {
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
                x: placement.x,
                y: placement.y,
                width: placement.width,
                height: placement.height
            )
        }
        return ResidentLayout(
            width: atlas.layout.width,
            height: atlas.layout.height,
            cursorX: atlas.layout.cursorX,
            cursorY: atlas.layout.cursorY,
            rowHeight: atlas.layout.rowHeight,
            tilesByReference: tilesByReference
        )
    }

    /// Runs on the build queue. Decodes only the references the resident atlas does not already hold,
    /// continues the resident shelf packing to place them, and returns their bordered tiles plus the full
    /// region table. Returns `nil` when a new tile cannot fit the resident extent — the caller then repacks.
    private nonisolated static func makeAppendUpdate(
        references: [TextureReference],
        key: [TextureReferenceContentKey],
        resident: ResidentLayout
    ) -> AppendUpdate? {
        let border = borderPixels
        var layout = resident
        var tiles: [AppendedTile] = []
        var regions = Array(repeating: invalidRegion, count: max(references.count, 1))

        for (index, contentKey) in key.enumerated() {
            let resident = layout.tilesByReference[contentKey.reference]
            if let resident, resident.contentKey == contentKey {
                regions[index] = resident.region
                continue
            }
            guard references.indices.contains(index),
                  let image = loadImage(reference: references[index], sourceIndex: index) else {
                continue
            }
            let tileWidth = image.width + border * 2
            let tileHeight = image.height + border * 2

            // A resident reference whose *content* advanced (an animated surface) keeps its tile: the
            // pixels are re-uploaded in place, nothing is repacked, and every other region is untouched.
            if let resident, resident.width == image.width, resident.height == image.height {
                tiles.append(makeTile(
                    image: image,
                    originX: resident.x - border,
                    originY: resident.y - border,
                    border: border
                ))
                regions[index] = resident.region
                layout.tilesByReference[contentKey.reference] = ResidentTile(
                    region: resident.region,
                    contentKey: contentKey,
                    x: resident.x,
                    y: resident.y,
                    width: resident.width,
                    height: resident.height
                )
                continue
            }

            guard tileWidth <= layout.width, tileHeight <= layout.height else { return nil }
            if layout.cursorX + tileWidth > layout.width {
                layout.cursorY += layout.rowHeight
                layout.cursorX = 0
                layout.rowHeight = 0
            }
            guard layout.cursorY + tileHeight <= layout.height else { return nil }

            let placement = Placement(
                sourceIndex: index,
                x: layout.cursorX + border,
                y: layout.cursorY + border,
                width: image.width,
                height: image.height
            )
            tiles.append(makeTile(
                image: image,
                originX: layout.cursorX,
                originY: layout.cursorY,
                border: border
            ))
            let region = makeRegion(placement: placement, atlasWidth: layout.width, atlasHeight: layout.height)
            regions[index] = region
            layout.tilesByReference[contentKey.reference] = ResidentTile(
                region: region,
                contentKey: contentKey,
                x: placement.x,
                y: placement.y,
                width: image.width,
                height: image.height
            )
            layout.cursorX += tileWidth
            layout.rowHeight = max(layout.rowHeight, tileHeight)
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
        var tilePixels = [Float16](repeating: 1, count: tileWidth * tileHeight * 4)
        copy(
            image: image,
            into: &tilePixels,
            atlasWidth: tileWidth,
            placement: Placement(
                sourceIndex: image.sourceIndex,
                x: border,
                y: border,
                width: image.width,
                height: image.height
            )
        )
        return AppendedTile(
            x: originX,
            y: originY,
            width: tileWidth,
            height: tileHeight,
            pixels: tilePixels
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
            texelSizeAndFlags: SIMD4<Float>(
                1 / Float(max(placement.width, 1)),
                1 / Float(max(placement.height, 1)),
                1,
                0
            )
        )
    }

    private func scheduleBuildIfNeeded(
        for references: [TextureReference],
        key: [TextureReferenceContentKey]
    ) {
        precondition(
            key.allSatisfy { $0.reference.dynamicFrameSnapshot == nil },
            "path-tracer content keys must not retain frame-pinned pixels")

        // Returning to the generation already being built makes that active request the latest again;
        // discard any superseded waiter instead of building it afterward.
        if let activeBuild,
           activeBuild.epoch == buildEpoch,
           activeBuild.key == key {
            queuedBuild = nil
            return
        }
        if let queuedBuild,
           queuedBuild.metadata.epoch == buildEpoch,
           queuedBuild.metadata.key == key {
            return
        }

        nextAsyncBuildID &+= 1
        let request = AsyncBuildRequest(
            metadata: AsyncBuildMetadata(
                id: nextAsyncBuildID,
                epoch: buildEpoch,
                key: key),
            references: references,
            residentLayout: appendableResidentLayout(for: key))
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
    /// packed is still referenced. A removed or replaced reference (a dynamic texture advancing a frame,
    /// for instance) would leave its tile stranded, so those keep the full-repack path where the atlas is
    /// sized to what the scene actually uses.
    private func appendableResidentLayout(
        for key: [TextureReferenceContentKey]
    ) -> ResidentLayout? {
        guard let residentLayout, texture != nil, !residentLayout.tilesByReference.isEmpty else {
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
            let product = MetalPathTracerTextureAtlas.makeBuildProduct(request: request)
            let owner = self
            completionQueue.async { [owner] in
                owner?.completeBuild(product, request: request)
            }
        }
    }

    /// Runs on the build queue. Prefers the incremental append — decode and place only the added
    /// references — and falls back to a full repack when the request is not additive or the additions do
    /// not fit the resident atlas.
    private nonisolated static func makeBuildProduct(request: AsyncBuildRequest) -> BuildProduct? {
        if let resident = request.residentLayout,
           let update = makeAppendUpdate(
               references: request.references,
               key: request.metadata.key,
               resident: resident
           ) {
            return .append(update)
        }
        guard let atlas = makePackedAtlas(references: request.references) else { return nil }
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
               requestedReferencesKey == request.metadata.key {
                // Invoked after acceptance and before publication while holding `stateLock`. Tests can
                // deterministically prove that a concurrent reset cannot return and then be overwritten
                // by this older completion.
                testHooks.acceptedAsyncBuild?()
                if case .append(let update) = product, applyAppend(update, request: request) {
                    // Applied in place; nothing else to publish.
                } else if case .full(let atlas) = product,
                   let texture = makeAtlasTexture(atlas),
                   let regionsBuffer = makeRegionsBuffer(regions: atlas.regions) {
                    referencesKey = request.metadata.key
                    regionCount = request.references.count
                    contentRevision &+= 1
                    self.texture = texture
                    self.regionsBuffer = regionsBuffer
                    self.regions = atlas.regions
                    self.residentLayout = Self.residentLayout(
                        of: atlas,
                        key: request.metadata.key
                    )
                    partialRegionsKey = nil
                    partialRegionsBuffer = nil
                } else {
                    installFallbackAtlas(
                        for: request.references,
                        key: request.metadata.key)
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
              requestedReferencesKey == request.metadata.key else { return }
        if referencesKey == request.metadata.key,
           texture != nil,
           regionsBuffer != nil {
            return
        }
        startAsyncBuild(request)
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
            texture: fallbackTexture,
            regionsBuffer: fallbackRegionsBuffer,
            regionCount: referenceCount,
            contentRevision: 0
        )
    }

    private func installFallbackAtlas(
        for references: [TextureReference],
        key: [TextureReferenceContentKey]
    ) {
        referencesKey = key
        regionCount = references.count
        contentRevision &+= 1
        residentLayout = nil
        guard let fallback = fallbackFrame(referenceCount: references.count) else {
            texture = nil
            regionsBuffer = nil
            regions = []
            return
        }
        texture = fallback.texture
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

        let pixel: [Float16] = [1, 1, 1, 1]
        pixel.withUnsafeBytes { raw in
            fallback.replace(
                region: MTLRegionMake2D(0, 0, 1, 1),
                mipmapLevel: 0,
                withBytes: raw.baseAddress!,
                bytesPerRow: 4 * MemoryLayout<Float16>.stride
            )
        }
        return fallback
    }

    private nonisolated static func makePackedAtlas(references: [TextureReference]) -> PackedAtlas? {
        let images = references.enumerated().compactMap { index, reference in
            Self.loadImage(reference: reference, sourceIndex: index)
        }
        guard !images.isEmpty else { return nil }
        return makePackedAtlas(images: images, referenceCount: references.count)
    }

    private nonisolated static func contentKey(
        for references: [TextureReference]
    ) -> [TextureReferenceContentKey] {
        references.map(\.contentKey)
    }

    private nonisolated static func makePackedAtlas(
        images: [SourceImage],
        referenceCount: Int
    ) -> PackedAtlas? {
        guard let layout = Self.pack(images: images, maxDimension: Self.maxAtlasDimension) else {
            return nil
        }

        let width = layout.width
        let height = layout.height
        var atlasPixels = [Float16](repeating: 1, count: width * height * 4)
        var regions = Array(repeating: Self.invalidRegion, count: max(referenceCount, 1))
        let imagesByIndex = Dictionary(uniqueKeysWithValues: images.map { ($0.sourceIndex, $0) })

        for placement in layout.placements {
            guard let image = imagesByIndex[placement.sourceIndex] else { continue }
            Self.copy(image: image, into: &atlasPixels, atlasWidth: width, placement: placement)
            regions[placement.sourceIndex] = Self.makeRegion(
                placement: placement,
                atlasWidth: width,
                atlasHeight: height
            )
        }

        return PackedAtlas(layout: layout, pixels: atlasPixels, regions: regions)
    }

    private func makeAtlasTexture(_ atlas: PackedAtlas) -> MTLTexture? {
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .rgba16Float,
            width: atlas.width,
            height: atlas.height,
            mipmapped: false
        )
        descriptor.usage = [MTLTextureUsage.shaderRead]
        descriptor.storageMode = MTLStorageMode.shared
        guard let texture = device.makeTexture(descriptor: descriptor) else { return nil }
        atlas.pixels.withUnsafeBytes { raw in
            texture.replace(
                region: MTLRegionMake2D(0, 0, atlas.width, atlas.height),
                mipmapLevel: 0,
                withBytes: raw.baseAddress!,
                bytesPerRow: atlas.width * 4 * MemoryLayout<Float16>.stride
            )
        }
        return texture
    }

    private func makeRegionsBuffer(regions: [GPUPathTracerTextureRegion]) -> MTLBuffer? {
        regions.withUnsafeBytes { bytes in
            guard let baseAddress = bytes.baseAddress else { return nil }
            return device.makeBuffer(bytes: baseAddress, length: bytes.count, options: .storageModeShared)
        }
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

    private nonisolated static func loadImage(reference: TextureReference, sourceIndex: Int) -> SourceImage? {
        switch reference.source {
        case .file(let url):
            return loadImage(url: url, colorEncoding: reference.colorEncoding, sourceIndex: sourceIndex)
        case .generated(let asset):
            return loadImage(asset: asset, colorEncoding: reference.colorEncoding, sourceIndex: sourceIndex)
        case .dynamic(let asset):
            let retained = reference.dynamicFrameSnapshot ?? asset.fullSnapshot()
            guard let snapshot = asset.makeTextureAssetSnapshot(from: retained) else { return nil }
            return loadImage(asset: snapshot, colorEncoding: reference.colorEncoding, sourceIndex: sourceIndex)
        case .animated:
            // Animated references are expanded into their frames before they reach the atlas, so every
            // frame is packed once and selecting one is a slot change. Loading the *selected* frame here
            // would give the animation a single tile that has to be re-decoded on every advance.
            return loadImage(
                reference: reference.resolvedFrame,
                sourceIndex: sourceIndex
            )
        }
    }

    private nonisolated static func loadImage(
        url: URL,
        colorEncoding: ColorEncoding,
        sourceIndex: Int
    ) -> SourceImage? {
        guard let source = CGImageSourceCreateWithURL(url as CFURL, nil),
              let cgImage = CGImageSourceCreateImageAtIndex(source, 0, nil),
              cgImage.width > 0,
              cgImage.height > 0,
              let colorSpace = CGColorSpace(name: CGColorSpace.sRGB) else {
            return nil
        }

        let width = cgImage.width
        let height = cgImage.height
        let bytesPerRow = width * 4
        var sourcePixels = [UInt8](repeating: 0, count: width * height * 4)
        let bitmapInfo = CGImageAlphaInfo.premultipliedLast.rawValue
            | CGImageByteOrderInfo.order32Big.rawValue

        let drew = sourcePixels.withUnsafeMutableBytes { rawBuffer -> Bool in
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
            context.draw(cgImage, in: CGRect(x: 0, y: 0, width: width, height: height))
            return true
        }
        guard drew else { return nil }

        return makeSourceImage(
            sourcePixels: sourcePixels,
            width: width,
            height: height,
            colorEncoding: colorEncoding,
            sourceIndex: sourceIndex
        )
    }

    private nonisolated static func loadImage(
        asset: TextureAsset,
        colorEncoding: ColorEncoding,
        sourceIndex: Int
    ) -> SourceImage? {
        guard let sourcePixels = asset.makeTightlyPackedBytes() else { return nil }
        switch asset.pixelFormat {
        case .rgba8Unorm:
            return makeSourceImage(
                sourcePixels: sourcePixels,
                width: asset.width,
                height: asset.height,
                colorEncoding: colorEncoding,
                sourceIndex: sourceIndex)
        case .rgba16Float:
            return makeHalfFloatSourceImage(
                sourceBytes: sourcePixels,
                width: asset.width,
                height: asset.height,
                colorEncoding: colorEncoding,
                sourceIndex: sourceIndex)
        }
    }

    private nonisolated static func makeSourceImage(
        sourcePixels: [UInt8],
        width: Int,
        height: Int,
        colorEncoding: ColorEncoding,
        sourceIndex: Int
    ) -> SourceImage? {
        guard width > 0, height > 0, sourcePixels.count >= width * height * 4 else {
            return nil
        }
        var pixels = [Float16](repeating: 0, count: width * height * 4)
        for pixelIndex in 0..<(width * height) {
            let byteIndex = pixelIndex * 4
            let encoded = Vector3(
                Float(sourcePixels[byteIndex]) / 255,
                Float(sourcePixels[byteIndex + 1]) / 255,
                Float(sourcePixels[byteIndex + 2]) / 255
            )
            let linear = colorEncoding.decodeToLinear(encoded)
            let outputIndex = pixelIndex * 4
            pixels[outputIndex] = Float16(clampedFinite(linear.x))
            pixels[outputIndex + 1] = Float16(clampedFinite(linear.y))
            pixels[outputIndex + 2] = Float16(clampedFinite(linear.z))
            pixels[outputIndex + 3] = Float16(Float(sourcePixels[byteIndex + 3]) / 255)
        }

        return SourceImage(sourceIndex: sourceIndex, width: width, height: height, pixels: pixels)
    }

    /// Converts native-endian IEEE-754 binary16 RGBA pixels to the atlas' linear half-float storage.
    /// Linear references preserve finite HDR values above one; sRGB references use the same channel
    /// decode as RGBA8 assets (including its authored-space 0...1 clamp). Alpha remains linear data.
    private nonisolated static func makeHalfFloatSourceImage(
        sourceBytes: [UInt8],
        width: Int,
        height: Int,
        colorEncoding: ColorEncoding,
        sourceIndex: Int
    ) -> SourceImage? {
        let pixelCount = width * height
        let componentCount = pixelCount * 4
        guard width > 0,
              height > 0,
              sourceBytes.count >= componentCount * MemoryLayout<Float16>.stride else {
            return nil
        }

        var pixels = [Float16](repeating: 0, count: componentCount)
        sourceBytes.withUnsafeBytes { raw in
            for pixelIndex in 0..<pixelCount {
                let componentIndex = pixelIndex * 4
                func value(_ channel: Int) -> Float {
                    let bitPattern = raw.loadUnaligned(
                        fromByteOffset: (componentIndex + channel) * MemoryLayout<Float16>.stride,
                        as: UInt16.self)
                    return Float(Float16(bitPattern: bitPattern))
                }
                let linear = colorEncoding.decodeToLinear(Vector3(
                    value(0), value(1), value(2)))
                pixels[componentIndex] = Float16(clampedFinite(linear.x))
                pixels[componentIndex + 1] = Float16(clampedFinite(linear.y))
                pixels[componentIndex + 2] = Float16(clampedFinite(linear.z))
                pixels[componentIndex + 3] = Float16(clampedFinite(value(3)))
            }
        }
        return SourceImage(
            sourceIndex: sourceIndex,
            width: width,
            height: height,
            pixels: pixels)
    }

    private nonisolated static func pack(
        images: [SourceImage],
        maxDimension: Int
    ) -> AtlasLayout? {
        let border = borderPixels
        let sortedImages = images.sorted {
            if $0.height == $1.height { return $0.width > $1.width }
            return $0.height > $1.height
        }
        let widestTile = sortedImages.reduce(1) { max($0, $1.width + border * 2) }
        let totalArea = sortedImages.reduce(0) {
            $0 + ($1.width + border * 2) * ($1.height + border * 2)
        }
        var atlasWidth = nextPowerOfTwo(max(widestTile, Int(sqrt(Double(max(totalArea, 1))))))
        atlasWidth = min(max(atlasWidth, 1), maxDimension)

        while atlasWidth <= maxDimension {
            if let layout = pack(sortedImages: sortedImages, atlasWidth: atlasWidth, maxDimension: maxDimension) {
                return layout
            }
            if atlasWidth == maxDimension {
                break
            }
            atlasWidth = min(atlasWidth * 2, maxDimension)
        }
        return nil
    }

    private nonisolated static func pack(
        sortedImages: [SourceImage],
        atlasWidth: Int,
        maxDimension: Int
    ) -> AtlasLayout? {
        let border = borderPixels
        var x = 0
        var y = 0
        var rowHeight = 0
        var placements: [Placement] = []
        placements.reserveCapacity(sortedImages.count)

        for image in sortedImages {
            let tileWidth = image.width + border * 2
            let tileHeight = image.height + border * 2
            guard tileWidth <= atlasWidth, tileHeight <= maxDimension else { return nil }
            if x + tileWidth > atlasWidth {
                y += rowHeight
                x = 0
                rowHeight = 0
            }
            guard y + tileHeight <= maxDimension else { return nil }

            placements.append(Placement(
                sourceIndex: image.sourceIndex,
                x: x + border,
                y: y + border,
                width: image.width,
                height: image.height
            ))
            x += tileWidth
            rowHeight = max(rowHeight, tileHeight)
        }

        // Height leaves room for one more shelf so a later frame that brings a material into view can
        // append into free space instead of repacking every texture. The power-of-two rounding usually
        // already covers it (a 3000-row pack rounds to 4096); the `max` only matters when the tight fit
        // lands exactly on a power of two and would otherwise leave zero free rows. Sampling is unaffected
        // — regions are normalized against the actual extent, so the same texels are addressed either way.
        let tightHeight = max(1, y + rowHeight)
        let atlasHeight = min(maxDimension, max(nextPowerOfTwo(tightHeight), tightHeight + rowHeight))
        return AtlasLayout(
            width: atlasWidth,
            height: atlasHeight,
            placements: placements,
            cursorX: x,
            cursorY: y,
            rowHeight: rowHeight
        )
    }

    /// Blits one decoded image into the atlas, plus the clamped border ring that keeps bilinear sampling
    /// from bleeding across tiles.
    ///
    /// - Performance: the interior of every row is one bulk copy of `image.width * 4` components. The
    ///   previous per-pixel loop over a `ClosedRange` dominated Debug profiles entirely (unspecialized
    ///   generic iteration and metadata instantiation), and a texture atlas copy is a rectangular blit,
    ///   not a per-texel computation.
    private nonisolated static func copy(
        image: SourceImage,
        into atlasPixels: inout [Float16],
        atlasWidth: Int,
        placement: Placement
    ) {
        let border = borderPixels
        let componentsPerPixel = 4
        let rowComponents = image.width * componentsPerPixel
        guard rowComponents > 0, image.height > 0 else { return }

        atlasPixels.withUnsafeMutableBufferPointer { atlas in
            image.pixels.withUnsafeBufferPointer { source in
                guard let atlasBase = atlas.baseAddress, let sourceBase = source.baseAddress else { return }
                // Row range matches the historical loop exactly: `border` rows above, the image, one row
                // below — each clamped to the nearest source row.
                for localY in -border...image.height {
                    let sourceY = min(image.height - 1, max(0, localY))
                    let sourceRow = sourceBase + sourceY * rowComponents
                    let atlasRowStart = ((placement.y + localY) * atlasWidth + placement.x) * componentsPerPixel
                    atlasBase.advanced(by: atlasRowStart).update(from: sourceRow, count: rowComponents)
                    // Left border columns replicate the row's first texel, the trailing column its last.
                    for column in 1...border {
                        atlasBase.advanced(by: atlasRowStart - column * componentsPerPixel)
                            .update(from: sourceRow, count: componentsPerPixel)
                    }
                    atlasBase.advanced(by: atlasRowStart + rowComponents)
                        .update(
                            from: sourceRow + rowComponents - componentsPerPixel,
                            count: componentsPerPixel
                        )
                }
            }
        }
    }

    private nonisolated static func nextPowerOfTwo(_ value: Int) -> Int {
        var result = 1
        while result < value {
            result <<= 1
        }
        return result
    }

    private nonisolated static func clampedFinite(_ value: Float) -> Float {
        guard value.isFinite else { return 1 }
        return min(max(value, 0), 65504)
    }
}

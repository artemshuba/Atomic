// atomic-feature: materials.shader_materials

import Foundation
import Metal

/// Metal fragment-function binding for a ``ShaderMaterial`` ID.
///
/// Register definitions on ``MetalRenderer`` before rendering a scene that contains matching
/// ``ShaderMaterial`` instances. The fragment function must use Atomic's forward vertex ABI:
/// `VSOut [[stage_in]]`, `ShaderMaterialParameters [[buffer(5)]]`, and optional custom textures at
/// texture slots 18...21. Textures and numbers set by name (``ShaderMaterialInputs``) arrive in one struct at
/// `[[buffer(6)]]`, which the fragment and the weighted-OIT fragment each declare for themselves.
public struct MetalShaderMaterialDefinition: @unchecked Sendable {
    /// Stable shader ID matched against ``ShaderMaterial/shaderID``.
    public var shaderID: String
    /// Fragment function name in ``library`` or in Atomic's default metallib when ``library`` is nil.
    public var fragmentFunctionName: String
    /// Optional fragment function (in the same library) returning `AtomicOITFragmentOut`, so this
    /// material composites through the engine's weighted-OIT transparent pass instead of falling back to
    /// fallback-surface shading. When nil, transparent draws use fallback-surface OIT shading.
    public var oitFragmentFunctionName: String?
    /// Optional vertex function (in the same library as the fragment) replacing Atomic's fixed forward
    /// vertex stage for this material, so the host can displace geometry on the GPU — wind sway, water
    /// surfaces, flags — without turning static instances into per-frame movers.
    ///
    /// Write it with `ATOMIC_SHADER_MATERIAL_VERTEX` from `AtomicVertexShader.h`, which supplies the
    /// engine's vertex ABI and the standard transform so the host writes only the displacement. When
    /// nil, the material keeps Atomic's `v_main`.
    ///
    /// - Important: Displacement is a *raster forward* stage. Shadow maps, the velocity pass used by
    ///   TAA, the SSR G-buffer prepass, and RT/PT all keep the undisplaced geometry, so a large
    ///   displacement detaches its shadow and ghosts under TAA. Culling reads mesh bounds, which know
    ///   nothing about displacement — declare the extra reach with ``MeshComponent/boundsPadding`` or
    ///   swaying geometry pops at the screen edge.
    public var vertexFunctionName: String?
    /// Optional host metallib. When nil, the renderer uses Atomic's default library.
    public var library: MTLLibrary?

    /// Creates a Metal shader-material definition.
    public init(
        shaderID: String,
        fragmentFunctionName: String,
        oitFragmentFunctionName: String? = nil,
        vertexFunctionName: String? = nil,
        library: MTLLibrary? = nil
    ) {
        self.shaderID = shaderID
        self.fragmentFunctionName = fragmentFunctionName
        self.oitFragmentFunctionName = oitFragmentFunctionName
        self.vertexFunctionName = vertexFunctionName
        self.library = library
    }
}

/// A built host shader-material pipeline and the encoder slots its compiled functions read.
struct ShaderMaterialPipeline: @unchecked Sendable {
    /// The render pipeline state a draw of the material binds.
    let state: MTLRenderPipelineState
    /// The slots `state`'s vertex and fragment functions actually read (build-time reflection). The
    /// forward path binds these for the draw — and nothing else, so a procedural fragment that reads
    /// only its parameter block is not handed the shading frame resources it would leave unread.
    let bindingUsage: RenderPipelineBindingUsage
    /// The struct of named inputs the fragment reads, or nil when it reads none. Only a pipeline with a layout
    /// gets the block: the stock pipelines' ``bindingUsage`` also claims the slot.
    var inputLayout: ShaderMaterialInputLayout?
}

/// The host's shader-material definitions and the pipelines built from them.
///
/// A pipeline compiles for up to half a second on a cold Metal cache, and the main thread waits for a frame's
/// encoding, so a live frame never builds one: it asks for it, draws the material's fallback surface, and the
/// pipeline comes into use at the start of a later frame. A still (``beginFrame(waitsForPipelines:)``) builds
/// what it draws on the spot.
final class MetalShaderMaterialRegistry: @unchecked Sendable {
    private struct StoredDefinition: @unchecked Sendable {
        var fragmentFunctionName: String
        var oitFragmentFunctionName: String?
        var vertexFunctionName: String?
        var library: MTLLibrary?
        var inputLayout: ShaderMaterialInputLayout?
        var oitInputLayout: ShaderMaterialInputLayout?
    }

    /// The pass a pipeline draws in.
    private enum Target: Hashable {
        case forward(color: MTLPixelFormat, depth: MTLPixelFormat, sampleCount: Int, isBlendingEnabled: Bool, writesCoverage: Bool)
        /// Its color attachments (rgba16Float accum + r8Unorm reveal) and single sampling are fixed.
        case weightedOIT(depth: MTLPixelFormat)
    }

    private struct PipelineKey: Hashable {
        var shaderID: String
        var target: Target
    }

    /// Everything one build reads, so it needs no lock and no registry.
    private struct Build: @unchecked Sendable {
        var definition: StoredDefinition
        var target: Target
        var device: MTLDevice
        var vertexLibrary: MTLLibrary
        var fragmentLibrary: MTLLibrary

        func run() -> ShaderMaterialPipeline? {
            guard var pipeline = makePipeline() else { return nil }
            guard pipeline.bindingUsage.readsFragmentBuffer(ShaderMaterialInputLayout.bufferIndex) else {
                return pipeline
            }

            if case .weightedOIT = target {
                pipeline.inputLayout = definition.oitInputLayout
            } else {
                pipeline.inputLayout = definition.inputLayout
            }
            return pipeline
        }

        private func makePipeline() -> ShaderMaterialPipeline? {
            switch target {
            case let .forward(color, depth, sampleCount, isBlendingEnabled, writesCoverage):
                return try? MetalPipelineFactory.makeShaderMaterialForwardPipelineState(
                    device: device,
                    vertexLibrary: definition.vertexFunctionName == nil ? vertexLibrary : fragmentLibrary,
                    fragmentLibrary: fragmentLibrary,
                    vertexFunctionName: definition.vertexFunctionName,
                    fragmentFunctionName: definition.fragmentFunctionName,
                    colorPixelFormat: color,
                    depthPixelFormat: depth,
                    sampleCount: sampleCount,
                    isBlendingEnabled: isBlendingEnabled, writesCoverage: writesCoverage
                )
            case let .weightedOIT(depth):
                guard let functionName = definition.oitFragmentFunctionName else { return nil }
                return try? MetalPipelineFactory.makeShaderMaterialWeightedOITPipelineState(
                    device: device,
                    vertexLibrary: vertexLibrary,
                    fragmentLibrary: fragmentLibrary,
                    fragmentFunctionName: functionName,
                    depthPixelFormat: depth
                )
            }
        }
    }

    /// How far a pipeline has come.
    private enum Entry {
        /// Compiling in the background; the number names the build, so one started for a definition replaced
        /// since is dropped when it lands.
        case building(Int)
        /// Built in the background; in use from the next frame, so all of one frame's draws agree.
        case landed(ShaderMaterialPipeline?)
        /// In use; nil when it could not be built.
        case ready(ShaderMaterialPipeline?)
    }

    private let lock = NSLock()
    private var definitions: [String: StoredDefinition] = [:]
    private var entries: [PipelineKey: Entry] = [:]
    /// Entries not in use yet, so a frame with none to take over looks no further.
    private var pendingCount = 0
    private var lastBuild = 0
    private var waitsForPipelines = true

    /// Whether a pipeline a frame asked for is still to come into use: the next frame will look different.
    var hasPendingPipelines: Bool { lock.withLock { pendingCount > 0 } }

    func register(_ definition: MetalShaderMaterialDefinition, defaultLibrary: MTLLibrary?) throws {
        let shaderID = definition.shaderID.trimmingCharacters(in: .whitespacesAndNewlines)
        let functionName = definition.fragmentFunctionName.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !shaderID.isEmpty else {
            throw MetalRendererError.invalidShaderMaterialDefinition("shaderID must not be empty")
        }
        guard !functionName.isEmpty else {
            throw MetalRendererError.invalidShaderMaterialDefinition("fragmentFunctionName must not be empty")
        }
        guard let fragmentLibrary = definition.library ?? defaultLibrary else {
            throw MetalRendererError.invalidShaderMaterialDefinition("renderer default metallib is not loaded")
        }
        guard fragmentLibrary.makeFunction(name: functionName) != nil else {
            throw MetalRendererError.functionNotFound(functionName)
        }

        let trimmedVertexName = definition.vertexFunctionName?.trimmingCharacters(in: .whitespacesAndNewlines)
        let vertexFunctionName = (trimmedVertexName?.isEmpty == false) ? trimmedVertexName : nil
        if let vertexFunctionName {
            guard fragmentLibrary.makeFunction(name: vertexFunctionName) != nil else {
                throw MetalRendererError.functionNotFound(vertexFunctionName)
            }
        }

        let trimmedOITName = definition.oitFragmentFunctionName?.trimmingCharacters(in: .whitespacesAndNewlines)
        let oitFunctionName = (trimmedOITName?.isEmpty == false) ? trimmedOITName : nil
        if let oitFunctionName {
            guard fragmentLibrary.makeFunction(name: oitFunctionName) != nil else {
                throw MetalRendererError.functionNotFound(oitFunctionName)
            }
        }

        let supportsTextureHandles = fragmentLibrary.device.argumentBuffersSupport == .tier2
        let inputLayout = try ShaderMaterialInputLayout.make(
            functionName: functionName, library: fragmentLibrary, supportsTextureHandles: supportsTextureHandles)
        let oitInputLayout = try oitFunctionName.flatMap {
            try ShaderMaterialInputLayout.make(
                functionName: $0, library: fragmentLibrary, supportsTextureHandles: supportsTextureHandles)
        }

        lock.withLock {
            definitions[shaderID] = StoredDefinition(
                fragmentFunctionName: functionName,
                oitFragmentFunctionName: oitFunctionName,
                vertexFunctionName: vertexFunctionName,
                library: definition.library,
                inputLayout: inputLayout,
                oitInputLayout: oitInputLayout
            )
            removeEntries(of: shaderID)
        }
    }

    func unregister(shaderID: String) {
        lock.withLock {
            definitions.removeValue(forKey: shaderID)
            removeEntries(of: shaderID)
        }
    }

    /// Takes over the pipelines built since the last frame. Call before a frame encodes, with no other encoding.
    ///
    /// - Parameter waitsForPipelines: whether the frame builds a missing pipeline on the spot, as a still must,
    ///   or draws the fallback surface while it builds in the background.
    func beginFrame(waitsForPipelines: Bool) {
        lock.withLock {
            self.waitsForPipelines = waitsForPipelines
            guard pendingCount > 0 else { return }

            for (key, entry) in entries {
                guard case let .landed(pipeline) = entry else { continue }
                setEntry(.ready(pipeline), for: key)
            }
        }
    }

    /// Whether `shaderID` registered a weighted-OIT fragment (and so can render in the OIT transparent
    /// pass rather than forcing a frame-wide fallback to the simple transparent pass).
    func hasOITFragment(shaderID: String) -> Bool {
        lock.lock()
        defer { lock.unlock() }
        return definitions[shaderID]?.oitFragmentFunctionName != nil
    }

    func contains(shaderID: String) -> Bool {
        lock.lock()
        let result = definitions[shaderID] != nil
        lock.unlock()
        return result
    }

    /// The pipeline of `shaderID` for the given targets; nil for an unknown shader, one that failed to build, or
    /// one still building (``beginFrame(waitsForPipelines:)``).
    func pipeline(
        for shaderID: String,
        device: MTLDevice,
        defaultLibrary: MTLLibrary?,
        colorPixelFormat: MTLPixelFormat,
        depthPixelFormat: MTLPixelFormat,
        sampleCount: Int,
        isBlendingEnabled: Bool,
        writesCoverage: Bool = false
    ) -> ShaderMaterialPipeline? {
        let target = Target.forward(color: colorPixelFormat, depth: depthPixelFormat, sampleCount: sampleCount,
                                    isBlendingEnabled: isBlendingEnabled, writesCoverage: writesCoverage)
        return pipeline(PipelineKey(shaderID: shaderID, target: target), device: device, defaultLibrary: defaultLibrary)
    }

    /// The weighted-OIT pipeline for `shaderID` (host fragment returning `AtomicOITFragmentOut`), or nil
    /// when the shader has no OIT fragment or it is still building — in which case the caller keeps the engine's
    /// fallback OIT pipeline so the transparent draw still composites (with fallback shading).
    func oitPipeline(
        for shaderID: String,
        device: MTLDevice,
        defaultLibrary: MTLLibrary?,
        depthPixelFormat: MTLPixelFormat
    ) -> ShaderMaterialPipeline? {
        pipeline(PipelineKey(shaderID: shaderID, target: .weightedOIT(depth: depthPixelFormat)),
                 device: device, defaultLibrary: defaultLibrary)
    }

    private func pipeline(_ key: PipelineKey, device: MTLDevice,
                          defaultLibrary: MTLLibrary?) -> ShaderMaterialPipeline? {
        lock.lock()
        defer { lock.unlock() }

        if case let .ready(pipeline) = entries[key] { return pipeline }
        guard waitsForPipelines || entries[key] == nil else { return nil }
        guard let build = makeBuild(of: key, device: device, defaultLibrary: defaultLibrary) else { return nil }

        lastBuild += 1
        let number = lastBuild
        setEntry(.building(number), for: key)
        if waitsForPipelines {
            lock.unlock()
            let pipeline = build.run()
            lock.lock()
            finish(number, of: key, with: .ready(pipeline))
            return pipeline
        }

        DispatchQueue.global(qos: .userInitiated).async { [self] in
            let pipeline = build.run()
            lock.withLock { finish(number, of: key, with: .landed(pipeline)) }
        }
        return nil
    }

    /// The build of `key`'s pipeline, or nil without its shader or libraries. Call with the lock held.
    private func makeBuild(of key: PipelineKey, device: MTLDevice, defaultLibrary: MTLLibrary?) -> Build? {
        guard let definition = definitions[key.shaderID], let vertexLibrary = defaultLibrary else { return nil }
        if case .weightedOIT = key.target, definition.oitFragmentFunctionName == nil { return nil }

        return Build(definition: definition, target: key.target, device: device, vertexLibrary: vertexLibrary,
                     fragmentLibrary: definition.library ?? vertexLibrary)
    }

    /// Stores what build `number` of `key` made, unless the definition it was built from is gone. Call with the
    /// lock held.
    private func finish(_ number: Int, of key: PipelineKey, with entry: Entry) {
        guard case let .building(current) = entries[key], current == number else { return }
        setEntry(entry, for: key)
    }

    private func removeEntries(of shaderID: String) {
        for key in entries.keys where key.shaderID == shaderID {
            setEntry(nil, for: key)
        }
    }

    /// The one place `entries` changes, which keeps ``pendingCount`` true.
    private func setEntry(_ entry: Entry?, for key: PipelineKey) {
        if Self.isPending(entries[key]) { pendingCount -= 1 }
        if Self.isPending(entry) { pendingCount += 1 }
        entries[key] = entry
    }

    private static func isPending(_ entry: Entry?) -> Bool {
        switch entry {
        case .building, .landed: true
        case .ready, nil: false
        }
    }
}

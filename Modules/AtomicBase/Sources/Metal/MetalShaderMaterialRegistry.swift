// atomic-feature: materials.shader_materials

import Foundation
import Metal

/// Metal fragment-function binding for a ``ShaderMaterial`` ID.
///
/// Register definitions on ``MetalRenderer`` before rendering a scene that contains matching
/// ``ShaderMaterial`` instances. The fragment function must use Atomic's forward vertex ABI:
/// `VSOut [[stage_in]]`, `ShaderMaterialParameters [[buffer(5)]]`, and optional custom textures at
/// texture slots 18...21.
public struct MetalShaderMaterialDefinition: @unchecked Sendable {
    /// Stable shader ID matched against ``ShaderMaterial/shaderID``.
    public var shaderID: String
    /// Fragment function name in ``library`` or in Atomic's default metallib when ``library`` is nil.
    public var fragmentFunctionName: String
    /// Optional fragment function (in the same library) returning `AtomicOITFragmentOut`, so this
    /// material composites through the engine's weighted-OIT transparent pass instead of falling back to
    /// fallback-surface shading. When nil, transparent draws use fallback-surface OIT shading.
    public var oitFragmentFunctionName: String?
    /// Optional host metallib. When nil, the renderer uses Atomic's default library.
    public var library: MTLLibrary?

    /// Creates a Metal shader-material definition.
    public init(
        shaderID: String,
        fragmentFunctionName: String,
        oitFragmentFunctionName: String? = nil,
        library: MTLLibrary? = nil
    ) {
        self.shaderID = shaderID
        self.fragmentFunctionName = fragmentFunctionName
        self.oitFragmentFunctionName = oitFragmentFunctionName
        self.library = library
    }
}

final class MetalShaderMaterialRegistry: @unchecked Sendable {
    private struct StoredDefinition: @unchecked Sendable {
        var fragmentFunctionName: String
        var oitFragmentFunctionName: String?
        var library: MTLLibrary?

        func matches(_ other: Self) -> Bool {
            fragmentFunctionName == other.fragmentFunctionName
                && oitFragmentFunctionName == other.oitFragmentFunctionName
                && sameLibrary(as: other)
        }

        private func sameLibrary(as other: Self) -> Bool {
            switch (library, other.library) {
            case (nil, nil):
                return true
            case (.some(let lhs), .some(let rhs)):
                return lhs === rhs
            default:
                return false
            }
        }
    }

    private struct PipelineKey: Hashable {
        var shaderID: String
        var colorPixelFormat: UInt
        var depthPixelFormat: UInt
        var sampleCount: Int
        var isBlendingEnabled: Bool
    }

    /// Weighted-OIT pipelines have fixed color attachment formats (rgba16Float accum + r8Unorm reveal)
    /// and single sampling, so they key only on shader ID + depth format.
    private struct OITPipelineKey: Hashable {
        var shaderID: String
        var depthPixelFormat: UInt
    }

    private let lock = NSLock()
    private var definitions: [String: StoredDefinition] = [:]
    private var pipelineCache: [PipelineKey: MTLRenderPipelineState] = [:]
    private var oitPipelineCache: [OITPipelineKey: MTLRenderPipelineState] = [:]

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

        let trimmedOITName = definition.oitFragmentFunctionName?.trimmingCharacters(in: .whitespacesAndNewlines)
        let oitFunctionName = (trimmedOITName?.isEmpty == false) ? trimmedOITName : nil
        if let oitFunctionName {
            guard fragmentLibrary.makeFunction(name: oitFunctionName) != nil else {
                throw MetalRendererError.functionNotFound(oitFunctionName)
            }
        }

        lock.lock()
        definitions[shaderID] = StoredDefinition(
            fragmentFunctionName: functionName,
            oitFragmentFunctionName: oitFunctionName,
            library: definition.library
        )
        pipelineCache = pipelineCache.filter { $0.key.shaderID != shaderID }
        oitPipelineCache = oitPipelineCache.filter { $0.key.shaderID != shaderID }
        lock.unlock()
    }

    func unregister(shaderID: String) {
        lock.lock()
        definitions.removeValue(forKey: shaderID)
        pipelineCache = pipelineCache.filter { $0.key.shaderID != shaderID }
        oitPipelineCache = oitPipelineCache.filter { $0.key.shaderID != shaderID }
        lock.unlock()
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

    func pipeline(
        for shaderID: String,
        device: MTLDevice,
        defaultLibrary: MTLLibrary?,
        colorPixelFormat: MTLPixelFormat,
        depthPixelFormat: MTLPixelFormat,
        sampleCount: Int,
        isBlendingEnabled: Bool
    ) -> MTLRenderPipelineState? {
        let key = PipelineKey(
            shaderID: shaderID,
            colorPixelFormat: colorPixelFormat.rawValue,
            depthPixelFormat: depthPixelFormat.rawValue,
            sampleCount: sampleCount,
            isBlendingEnabled: isBlendingEnabled
        )

        lock.lock()
        if let cached = pipelineCache[key] {
            lock.unlock()
            return cached
        }
        guard let definition = definitions[shaderID] else {
            lock.unlock()
            return nil
        }
        lock.unlock()

        guard let vertexLibrary = defaultLibrary,
              let fragmentLibrary = definition.library ?? defaultLibrary else {
            return nil
        }

        let pipeline: MTLRenderPipelineState
        do {
            pipeline = try MetalPipelineFactory.makeShaderMaterialForwardPipelineState(
                device: device,
                vertexLibrary: vertexLibrary,
                fragmentLibrary: fragmentLibrary,
                fragmentFunctionName: definition.fragmentFunctionName,
                colorPixelFormat: colorPixelFormat,
                depthPixelFormat: depthPixelFormat,
                sampleCount: sampleCount,
                isBlendingEnabled: isBlendingEnabled
            )
        } catch {
            return nil
        }

        lock.lock()
        if let currentDefinition = definitions[shaderID],
           currentDefinition.matches(definition) {
            pipelineCache[key] = pipeline
        }
        lock.unlock()
        return pipeline
    }

    /// The weighted-OIT pipeline for `shaderID` (host fragment returning `AtomicOITFragmentOut`), or nil
    /// when the shader has no OIT fragment — in which case the caller keeps the engine's fallback OIT
    /// pipeline so the transparent draw still composites (with fallback shading).
    func oitPipeline(
        for shaderID: String,
        device: MTLDevice,
        defaultLibrary: MTLLibrary?,
        depthPixelFormat: MTLPixelFormat
    ) -> MTLRenderPipelineState? {
        let key = OITPipelineKey(shaderID: shaderID, depthPixelFormat: depthPixelFormat.rawValue)

        lock.lock()
        if let cached = oitPipelineCache[key] {
            lock.unlock()
            return cached
        }
        guard let definition = definitions[shaderID],
              let oitFunctionName = definition.oitFragmentFunctionName else {
            lock.unlock()
            return nil
        }
        lock.unlock()

        guard let vertexLibrary = defaultLibrary,
              let fragmentLibrary = definition.library ?? defaultLibrary else {
            return nil
        }

        let pipeline: MTLRenderPipelineState
        do {
            pipeline = try MetalPipelineFactory.makeShaderMaterialWeightedOITPipelineState(
                device: device,
                vertexLibrary: vertexLibrary,
                fragmentLibrary: fragmentLibrary,
                fragmentFunctionName: oitFunctionName,
                depthPixelFormat: depthPixelFormat
            )
        } catch {
            return nil
        }

        lock.lock()
        if let currentDefinition = definitions[shaderID],
           currentDefinition.matches(definition) {
            oitPipelineCache[key] = pipeline
        }
        lock.unlock()
        return pipeline
    }
}

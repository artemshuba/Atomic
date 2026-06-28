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
    /// Optional host metallib. When nil, the renderer uses Atomic's default library.
    public var library: MTLLibrary?

    /// Creates a Metal shader-material definition.
    public init(shaderID: String, fragmentFunctionName: String, library: MTLLibrary? = nil) {
        self.shaderID = shaderID
        self.fragmentFunctionName = fragmentFunctionName
        self.library = library
    }
}

final class MetalShaderMaterialRegistry: @unchecked Sendable {
    private struct StoredDefinition: @unchecked Sendable {
        var fragmentFunctionName: String
        var library: MTLLibrary?

        func matches(_ other: Self) -> Bool {
            fragmentFunctionName == other.fragmentFunctionName && sameLibrary(as: other)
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

    private let lock = NSLock()
    private var definitions: [String: StoredDefinition] = [:]
    private var pipelineCache: [PipelineKey: MTLRenderPipelineState] = [:]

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

        lock.lock()
        definitions[shaderID] = StoredDefinition(
            fragmentFunctionName: functionName,
            library: definition.library
        )
        pipelineCache = pipelineCache.filter { $0.key.shaderID != shaderID }
        lock.unlock()
    }

    func unregister(shaderID: String) {
        lock.lock()
        definitions.removeValue(forKey: shaderID)
        pipelineCache = pipelineCache.filter { $0.key.shaderID != shaderID }
        lock.unlock()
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
}

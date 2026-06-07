//
//  Renderer.swift
//  AtomicFoundation
//
//  Created by Artem Shuba on 31/08/2025.
//

import Metal
import MetalKit

public enum RendererDebugViewMode: Int, CaseIterable, Sendable, Equatable {
    case shaded = 0
    case albedo = 1
    case normals = 2
    case uv = 3
    case lightingOnly = 4
    case shadows = 5
    case roughness = 6
    case metallic = 7
    case specular = 8
}

public enum RendererToneMappingMode: Int, CaseIterable, Sendable, Equatable {
    case none = 0
    case reinhard = 1
    case acesApproximation = 2
}

public struct RendererQualitySettings: Equatable, Sendable {
    public var exposure: Float
    public var toneMappingMode: RendererToneMappingMode
    public var shadowSettings: RendererShadowSettings

    public init(
        exposure: Float,
        toneMappingMode: RendererToneMappingMode,
        shadowSettings: RendererShadowSettings
    ) {
        self.exposure = max(-10, min(10, exposure))
        self.toneMappingMode = toneMappingMode
        self.shadowSettings = shadowSettings.sanitized()
    }
}

public enum RendererQualityPreset: String, CaseIterable, Sendable, Equatable {
    case performance
    case balanced
    case quality

    public var settings: RendererQualitySettings {
        switch self {
        case .performance:
            return RendererQualitySettings(
                exposure: 0,
                toneMappingMode: .reinhard,
                shadowSettings: RendererShadowSettings(
                    isEnabled: true,
                    mapSize: 1024,
                    bias: 0.0035,
                    strength: 0.65
                )
            )
        case .balanced:
            return RendererQualitySettings(
                exposure: 0,
                toneMappingMode: .reinhard,
                shadowSettings: RendererShadowSettings()
            )
        case .quality:
            return RendererQualitySettings(
                exposure: 0,
                toneMappingMode: .acesApproximation,
                shadowSettings: RendererShadowSettings(
                    isEnabled: true,
                    mapSize: 4096,
                    bias: 0.0015,
                    strength: 0.9
                )
            )
        }
    }
}

public struct RendererShadowSettings: Equatable, Sendable {
    public var isEnabled: Bool
    public var mapSize: Int
    public var bias: Float
    public var strength: Float

    public init(
        isEnabled: Bool = true,
        mapSize: Int = 2048,
        bias: Float = 0.0025,
        strength: Float = 0.85
    ) {
        self.isEnabled = isEnabled
        self.mapSize = Self.clampedMapSize(mapSize)
        self.bias = max(0, min(0.05, bias))
        self.strength = max(0, min(1, strength))
    }

    public func sanitized() -> RendererShadowSettings {
        RendererShadowSettings(
            isEnabled: isEnabled,
            mapSize: mapSize,
            bias: bias,
            strength: strength
        )
    }

    private static func clampedMapSize(_ value: Int) -> Int {
        switch value {
        case ..<1024:
            return 1024
        case 1024..<2048:
            return 1024
        case 2048..<4096:
            return 2048
        default:
            return 4096
        }
    }
}

public struct RenderConfiguration {
    public var clearColor: MTLClearColor
    public var colorPixelFormat: MTLPixelFormat
    public var debugViewMode: RendererDebugViewMode
    public var qualityPreset: RendererQualityPreset?
    public var exposure: Float
    public var toneMappingMode: RendererToneMappingMode
    public var shadowSettings: RendererShadowSettings

    public init(
        clearColor: MTLClearColor = MTLClearColor(red: 0.07, green: 0.07, blue: 0.09, alpha: 1),
        clearColorEncoding: ColorEncoding = .sRGB,
        colorPixelFormat: MTLPixelFormat = .bgra8Unorm_srgb,
        debugViewMode: RendererDebugViewMode = .shaded,
        qualityPreset: RendererQualityPreset? = nil,
        exposure: Float = 0,
        toneMappingMode: RendererToneMappingMode = .none,
        shadowSettings: RendererShadowSettings = RendererShadowSettings()
    ) {
        self.clearColor = clearColorEncoding.decodeToLinear(clearColor)
        self.colorPixelFormat = colorPixelFormat
        self.debugViewMode = debugViewMode
        self.qualityPreset = qualityPreset
        if let qualityPreset {
            let settings = qualityPreset.settings
            self.exposure = settings.exposure
            self.toneMappingMode = settings.toneMappingMode
            self.shadowSettings = settings.shadowSettings
        } else {
            self.exposure = exposure
            self.toneMappingMode = toneMappingMode
            self.shadowSettings = shadowSettings.sanitized()
        }
    }
}

public extension ColorEncoding {
    func decodeToLinear(_ color: MTLClearColor) -> MTLClearColor {
        MTLClearColor(
            red: Double(decodeToLinear(Float(color.red))),
            green: Double(decodeToLinear(Float(color.green))),
            blue: Double(decodeToLinear(Float(color.blue))),
            alpha: color.alpha
        )
    }
}

public enum RendererFrameStatus: Equatable, Sendable {
    case idle
    case rendered
    case skippedNoActiveCamera
    case skippedDrawableUnavailable
    case skippedRendererNotReady
}

public struct RendererStats: Equatable, Sendable {
    public var frameIndex: UInt64
    public var frameStatus: RendererFrameStatus
    public var didRenderFrame: Bool
    public var framesPerSecond: Double
    public var cpuFrameTimeSeconds: Double
    public var cpuAverageFrameTimeSeconds: Double
    public var cpuMinimumFrameTimeSeconds: Double
    public var cpuMaximumFrameTimeSeconds: Double
    public var visitedNodeCount: Int
    public var drawCallCount: Int
    public var culledMeshCount: Int
    public var drawnVertexCount: Int
    public var drawnTriangleCount: Int
    public var sceneVertexCount: Int
    public var sceneTriangleCount: Int
    public var meshCacheHitCount: Int
    public var meshCacheMissCount: Int
    public var meshUploadCount: Int
    public var meshBufferCacheCount: Int
    public var meshBufferMemoryByteCount: Int
    public var textureCacheHitCount: Int
    public var textureCacheMissCount: Int
    public var textureUploadCount: Int
    public var textureResourceCacheCount: Int
    public var textureResourceMemoryByteCount: Int
    public var lightCount: Int

    public var totalResourceMemoryByteCount: Int {
        meshBufferMemoryByteCount + textureResourceMemoryByteCount
    }

    public init(
        frameIndex: UInt64 = 0,
        frameStatus: RendererFrameStatus = .idle,
        didRenderFrame: Bool = false,
        framesPerSecond: Double = 0,
        cpuFrameTimeSeconds: Double = 0,
        cpuAverageFrameTimeSeconds: Double = 0,
        cpuMinimumFrameTimeSeconds: Double = 0,
        cpuMaximumFrameTimeSeconds: Double = 0,
        visitedNodeCount: Int = 0,
        drawCallCount: Int = 0,
        culledMeshCount: Int = 0,
        drawnVertexCount: Int = 0,
        drawnTriangleCount: Int = 0,
        sceneVertexCount: Int = 0,
        sceneTriangleCount: Int = 0,
        meshCacheHitCount: Int = 0,
        meshCacheMissCount: Int = 0,
        meshUploadCount: Int = 0,
        meshBufferCacheCount: Int = 0,
        meshBufferMemoryByteCount: Int = 0,
        textureCacheHitCount: Int = 0,
        textureCacheMissCount: Int = 0,
        textureUploadCount: Int = 0,
        textureResourceCacheCount: Int = 0,
        textureResourceMemoryByteCount: Int = 0,
        lightCount: Int = 0
    ) {
        self.frameIndex = frameIndex
        self.frameStatus = frameStatus
        self.didRenderFrame = didRenderFrame
        self.framesPerSecond = framesPerSecond
        self.cpuFrameTimeSeconds = cpuFrameTimeSeconds
        self.cpuAverageFrameTimeSeconds = cpuAverageFrameTimeSeconds
        self.cpuMinimumFrameTimeSeconds = cpuMinimumFrameTimeSeconds
        self.cpuMaximumFrameTimeSeconds = cpuMaximumFrameTimeSeconds
        self.visitedNodeCount = visitedNodeCount
        self.drawCallCount = drawCallCount
        self.culledMeshCount = culledMeshCount
        self.drawnVertexCount = drawnVertexCount
        self.drawnTriangleCount = drawnTriangleCount
        self.sceneVertexCount = sceneVertexCount
        self.sceneTriangleCount = sceneTriangleCount
        self.meshCacheHitCount = meshCacheHitCount
        self.meshCacheMissCount = meshCacheMissCount
        self.meshUploadCount = meshUploadCount
        self.meshBufferCacheCount = meshBufferCacheCount
        self.meshBufferMemoryByteCount = meshBufferMemoryByteCount
        self.textureCacheHitCount = textureCacheHitCount
        self.textureCacheMissCount = textureCacheMissCount
        self.textureUploadCount = textureUploadCount
        self.textureResourceCacheCount = textureResourceCacheCount
        self.textureResourceMemoryByteCount = textureResourceMemoryByteCount
        self.lightCount = lightCount
    }
}
 
@MainActor
public protocol Renderer: AnyObject {
    var device: MTLDevice { get }
    var isWireframeModeEnabled: Bool { get set }
    var debugViewMode: RendererDebugViewMode { get set }
    var qualityPreset: RendererQualityPreset? { get set }
    var exposure: Float { get set }
    var toneMappingMode: RendererToneMappingMode { get set }
    var shadowSettings: RendererShadowSettings { get set }
    var stats: RendererStats { get }
    
    func attachTo(view: MTKView) throws
    func updateDrawableSize(to size: CGSize)
    func clearResourceCache()
    func render(scene: Scene)
}

public extension Renderer {
    var debugViewMode: RendererDebugViewMode {
        get { .shaded }
        set {}
    }

    var qualityPreset: RendererQualityPreset? {
        get { nil }
        set {}
    }

    var exposure: Float {
        get { 0 }
        set {}
    }

    var toneMappingMode: RendererToneMappingMode {
        get { .none }
        set {}
    }

    var shadowSettings: RendererShadowSettings {
        get { RendererShadowSettings(isEnabled: false) }
        set {}
    }

    var stats: RendererStats { RendererStats() }

    func clearResourceCache() {}

    func applyQualityPreset(_ preset: RendererQualityPreset) {
        let settings = preset.settings
        qualityPreset = preset
        exposure = settings.exposure
        toneMappingMode = settings.toneMappingMode
        shadowSettings = settings.shadowSettings
    }
}

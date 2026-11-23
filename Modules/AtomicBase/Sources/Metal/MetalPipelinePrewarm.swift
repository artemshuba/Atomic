import Metal
import Synchronization

extension MetalRenderer {
    /// Builds the forward pass's pipelines on a background thread and throws them away: Metal keeps
    /// their compiled code, so a renderer made afterwards, in this run or a later one, builds them in
    /// milliseconds.
    ///
    /// On a cold Metal cache (an app's first launch, or its first after an update changed the engine's
    /// shaders) those builds compile for about a second and a half on the main thread, when a renderer
    /// first draws and when it attaches to a view. A host calls this at launch, well before its first
    /// scene. Touches no live renderer; safe to call at any time.
    ///
    /// - Parameter viewSampleCount: the MSAA sample count the host's view will draw at
    ///   (``rasterSampleCount``), so the view's own pipelines are built too.
    public static func prewarmPipelines(viewSampleCount: Int = 1) async {
        let colorPixelFormat = RenderConfiguration().metalColorPixelFormat
        await Task.detached(priority: .utility) {
            _ = MetalPipelinePrewarm.run(colorPixelFormat: colorPixelFormat, viewSampleCount: max(1, viewSampleCount))
        }.value
    }

    /// Builds the forward pipelines of a shader material, fragment `fragmentFunctionName` in `library`
    /// (as registered with ``registerShaderMaterial(_:)``), on a background thread and throws them away,
    /// so a renderer's first frame with that material builds them from Metal's cache. Each costs about
    /// a sixth of a second cold, on the frame that first draws the material.
    ///
    /// - Parameter viewSampleCount: as in ``prewarmPipelines(viewSampleCount:)``.
    public static func prewarmShaderMaterialPipelines(library: any MTLLibrary, fragmentFunctionName: String,
                                                      viewSampleCount: Int = 1) async {
        let colorPixelFormat = RenderConfiguration().metalColorPixelFormat
        await Task.detached(priority: .utility) {
            _ = MetalPipelinePrewarm.runShaderMaterial(library: library, fragmentFunctionName: fragmentFunctionName,
                                                       colorPixelFormat: colorPixelFormat,
                                                       viewSampleCount: max(1, viewSampleCount))
        }.value
    }
}

/// The off-main half of ``MetalRenderer/prewarmPipelines(viewSampleCount:)``: the forward pipelines
/// `MetalForwardPipelineStore` builds in `configureCore`, in `configureView`, and on demand in a first
/// frame (the non-discarding twins and the HDR scene-colour variants), with the same descriptors.
///
/// ``MetalRenderer/prepare(forView:)`` builds these side by side ahead of the forward pass's own step. A
/// pipeline missing here is only built later, so keep this list beside the store's when a forward
/// pipeline changes.
nonisolated enum MetalPipelinePrewarm {
    /// The forward pass's depth format.
    private static let depthPixelFormat = MTLPixelFormat.depth32Float
    /// The HDR scene-colour format the first frame draws into.
    private static let sceneColorPixelFormat = MTLPixelFormat.rgba16Float

    /// What one prewarm built.
    struct Outcome: Equatable {
        var built = 0
        var failed = 0
    }

    @discardableResult
    static func run(colorPixelFormat: MTLPixelFormat, viewSampleCount: Int) -> Outcome {
        guard let device = MTLCreateSystemDefaultDevice(),
              let library = try? device.makeDefaultLibrary(bundle: .module) else { return Outcome(failed: 1) }

        let builds = forwardBuilds(device: device, library: library, colorPixelFormat: colorPixelFormat,
                                   viewSampleCount: viewSampleCount)
        return perform(builds.count) { index in _ = try builds[index]() }
    }

    @discardableResult
    static func runShaderMaterial(library: MTLLibrary, fragmentFunctionName: String,
                                  colorPixelFormat: MTLPixelFormat, viewSampleCount: Int) -> Outcome {
        let device = library.device
        guard let vertexLibrary = try? device.makeDefaultLibrary(bundle: .module) else { return Outcome(failed: 1) }

        // The opaque variants `MetalShaderMaterialRegistry` builds for the view and the HDR scene colour.
        let targets = Array(Set([1, viewSampleCount])).sorted().flatMap { sampleCount in
            [colorPixelFormat, sceneColorPixelFormat].map { (format: $0, sampleCount: sampleCount) }
        }
        return perform(targets.count) { index in
            _ = try MetalPipelineFactory.makeShaderMaterialForwardPipelineState(
                device: device, vertexLibrary: vertexLibrary, fragmentLibrary: library,
                fragmentFunctionName: fragmentFunctionName, colorPixelFormat: targets[index].format,
                depthPixelFormat: depthPixelFormat, sampleCount: targets[index].sampleCount)
        }
    }

    /// Runs `count` builds side by side (Metal's compiler compiles them in parallel) and counts them. A
    /// build that fails only leaves its pipeline cold.
    private static func perform(_ count: Int, build: @Sendable (Int) throws -> Void) -> Outcome {
        let outcome = Mutex(Outcome())
        DispatchQueue.concurrentPerform(iterations: count) { index in
            let succeeded = (try? build(index)) != nil
            outcome.withLock { result in
                if succeeded {
                    result.built += 1
                } else {
                    result.failed += 1
                }
            }
        }
        return outcome.withLock { $0 }
    }

    /// The forward pass's pipelines, each to be built and thrown away: Metal keeps their compiled code.
    static func forwardBuilds(device: MTLDevice, library: MTLLibrary, colorPixelFormat: MTLPixelFormat,
                                      viewSampleCount: Int) -> [@Sendable () throws -> MTLRenderPipelineState] {
        let depth = depthPixelFormat
        let scene = sceneColorPixelFormat
        var builds: [@Sendable () throws -> MTLRenderPipelineState] = [
            // configureCore
            { try MetalPipelineFactory.makeForwardWeightedOITPipelineState(device: device, library: library,
                                                                            depthPixelFormat: depth) },
        ]
        for sampleCount in Array(Set([1, viewSampleCount])).sorted() {
            for format in [colorPixelFormat, scene] {
                builds += [
                    // Opaque, transparent, and the opaque twin that cannot discard.
                    { try MetalPipelineFactory.makeForwardPipelineState(device: device, library: library,
                                                                         colorPixelFormat: format,
                                                                         depthPixelFormat: depth,
                                                                         sampleCount: sampleCount) },
                    { try MetalPipelineFactory.makeForwardPipelineState(device: device, library: library,
                                                                         colorPixelFormat: format,
                                                                         depthPixelFormat: depth,
                                                                         sampleCount: sampleCount,
                                                                         isBlendingEnabled: true) },
                    { try MetalPipelineFactory.makeForwardPipelineState(device: device, library: library,
                                                                         colorPixelFormat: format,
                                                                         depthPixelFormat: depth,
                                                                         sampleCount: sampleCount,
                                                                         mayDiscard: false) },
                ]
            }
            // The sky, light visuals and grid, in the view's own format and in the HDR scene colour's.
            for format in [colorPixelFormat, scene] {
                builds += [
                    { try MetalPipelineFactory.makeSkyboxPipelineState(device: device, library: library,
                                                                        colorPixelFormat: format,
                                                                        depthPixelFormat: depth,
                                                                        sampleCount: sampleCount) },
                    { try MetalPipelineFactory.makeLightVisualPipelineState(device: device, library: library,
                                                                             colorPixelFormat: format,
                                                                             depthPixelFormat: depth,
                                                                             sampleCount: sampleCount) },
                    { try MetalPipelineFactory.makeViewportGridPlanePipelineState(device: device, library: library,
                                                                                   colorPixelFormat: format,
                                                                                   depthPixelFormat: depth,
                                                                                   sampleCount: sampleCount) },
                ]
            }
        }
        return builds
    }
}

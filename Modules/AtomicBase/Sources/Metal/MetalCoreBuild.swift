import Metal
import MetalKit

/// The pipelines a ``MetalRenderer`` draws with, built away from the main actor on the renderer's own passes.
///
/// Until the renderer takes the result over it uses none of those passes, so the threads that build have them
/// to themselves.
@MainActor
final class MetalCoreBuild {
    /// What the steps make besides the pipelines inside the passes: each written by one step, and read once
    /// the build has finished.
    final class Products: @unchecked Sendable {
        var downsamplePipeline: MTLRenderPipelineState?
        var reducedResolutionCompositePass: MetalReducedResolutionCompositePass?
        var volumetricPass: MetalVolumetricPass?
        var ambientOcclusionPass: MetalAmbientOcclusionPass?
        var rtShadowPass: MetalRTShadowPass?
        var forwardDepthOnlyPipeline: MTLRenderPipelineState?
        var forwardDepthOnlyCutoutPipeline: MTLRenderPipelineState?
        var iblPipelines: MetalEnvironmentIBLPass.Pipelines?
        var atmospherePipelines: MetalAtmosphereLUTPass.Pipelines?
    }

    let library: MTLLibrary
    /// What the view's own pipelines were built for; nil when only the core ones were.
    let viewFormats: MetalViewFormats?
    let products: Products
    let pipelines: MetalPipelineBuild

    init(library: MTLLibrary, viewFormats: MetalViewFormats?, products: Products, pipelines: MetalPipelineBuild) {
        self.library = library
        self.viewFormats = viewFormats
        self.products = products
        self.pipelines = pipelines
    }
}

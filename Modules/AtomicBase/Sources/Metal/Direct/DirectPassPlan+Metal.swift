import Metal

extension DirectPassPlan {
    /// Plans `graph` for an output of this size and format, its textures described in Metal's own values.
    init(graph: DirectPassGraph, width: Int, height: Int, outputFormat: MTLPixelFormat) throws(DirectPassError) {
        let usage: MTLTextureUsage = [.renderTarget, .shaderRead]
        try self.init(graph: graph, width: width, height: height, usageToken: usage.rawValue) { format in
            format.metalPixelFormat(output: outputFormat).rawValue
        }
    }
}

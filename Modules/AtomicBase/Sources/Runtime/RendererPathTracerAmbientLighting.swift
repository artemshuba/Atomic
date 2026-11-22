import Foundation

/// What the scene's ambient light (``SceneEnvironment/ambientLight``) means to the path tracer.
public enum RendererPathTracerAmbientLighting: String, Sendable, Equatable, Codable {
    /// A uniform fill added at every path vertex, unoccluded: the raster ambient term as the tracer saw it
    /// before. A closed room is as bright as the open air, and the sky the paths reach counts twice.
    case fill
    /// Radiance of the sky: a path that escapes the scene gathers the ambient on top of the environment
    /// light, and nothing else adds it. A room is lit by the sky it sees through its openings, so the
    /// image is a physical reference for raster approximations of the same ambient.
    case sky
}

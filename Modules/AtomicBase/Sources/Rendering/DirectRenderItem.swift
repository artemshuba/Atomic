import Foundation

/// One object of a ``DirectRenderFrame``: a resident mesh drawn with a material value at a transform.
public struct DirectRenderItem: Sendable {
    /// The host's identity for the object, stable across frames; it keys per-object history such as
    /// occlusion. Direct items have no ``RendererObjectID`` of their own yet, so they take no part in
    /// selection outlines.
    public var id: UInt64
    /// The mesh, which must be resident when the frame renders.
    public var mesh: DirectRenderMesh
    /// The material, as a value. Direct frames support ``RasterMaterialSnapshot/basic(_:)`` and
    /// ``RasterMaterialSnapshot/fallback(cullMode:)``; a frame with any other material fails.
    public var material: RasterMaterialSnapshot
    /// The object-to-world transform.
    public var worldMatrix: Matrix4x4
    /// Whether the object casts shadows from the frame's lights.
    public var castsShadows: Bool
    /// A name for diagnostics.
    public var name: String

    /// Creates an item drawing `mesh` with `material` at `worldMatrix`.
    public init(
        id: UInt64,
        mesh: DirectRenderMesh,
        material: RasterMaterialSnapshot,
        worldMatrix: Matrix4x4 = .identity(),
        castsShadows: Bool = true,
        name: String = ""
    ) {
        self.id = id
        self.mesh = mesh
        self.material = material
        self.worldMatrix = worldMatrix
        self.castsShadows = castsShadows
        self.name = name
    }
}

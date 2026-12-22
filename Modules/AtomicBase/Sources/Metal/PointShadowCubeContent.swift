import simd

/// What a point light's shadow cube was drawn from. Two equal ones draw the same cube, whichever light, node or
/// slice they belong to, so a change the light does not reach leaves its cube as it is.
struct PointShadowCubeContent: Equatable {
    /// How far past a cube's far planes a caster still counts as within reach: a share of the reach, and metres.
    private static let reachMargin: (scale: Float, metres: Float) = (1.0001, 0.001)

    private let position: Vector3
    private let range: Float
    private let sourceRadius: Float
    /// The section cut the casters were drawn with: its plane and its bound.
    private let clipPlane: SIMD4<Float>?
    private let clipBound: SIMD4<Float>?
    /// The casters within reach, by what decides their depths. Sorted: their order in the snapshot follows their
    /// materials, which the cube does not show.
    private let casters: [Int]

    /// - Parameter reached: Indices of the casters within the light's reach (``castersReached(by:in:)``).
    init(_ light: MetalPointShadowPass.Light, reached: [Int], in snapshot: RenderFrameSnapshot) {
        position = light.position
        range = light.range
        sourceRadius = light.sourceRadius
        clipPlane = snapshot.clipPlane?.equation
        clipBound = snapshot.clipPlane?.boundEquation
        casters = reached.map { DirectionalShadowCache.Caster(snapshot.shadowItems.hot[$0]).signature }.sorted()
    }

    /// Indices of the shadow items that may draw into `light`'s cube.
    static func castersReached(by light: MetalPointShadowPass.Light, in snapshot: RenderFrameSnapshot) -> [Int] {
        let reach = light.farClip * reachMargin.scale + reachMargin.metres
        let extent = Vector3(reach, reach, reach)
        let cube = AxisAlignedBoundingBox(min: light.position - extent, max: light.position + extent)
        let items = snapshot.shadowItems.hot
        return items.indices.filter { index in
            items[index].castsShadow && items[index].vertexCount > 0 && !isOutside(items[index], of: cube)
        }
    }

    /// Whether `item` is wholly outside `cube`. One without bounds, or whose matrix is not affine and may draw outside
    /// them, never is.
    private static func isOutside(_ item: RasterRenderItemHot, of cube: AxisAlignedBoundingBox) -> Bool {
        guard let box = item.worldBounds,
              box.max.x < cube.min.x || box.min.x > cube.max.x
                || box.max.y < cube.min.y || box.min.y > cube.max.y
                || box.max.z < cube.min.z || box.min.z > cube.max.z else { return false }

        let columns = item.worldMatrix.metalSIMD.columns
        return SIMD4(columns.0.w, columns.1.w, columns.2.w, columns.3.w) == SIMD4(0, 0, 0, 1)
    }
}

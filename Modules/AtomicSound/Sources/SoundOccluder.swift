import AtomicBase

/// Geometry that muffles the sources behind it. Sound bends around its edges. Create it with
/// ``SoundOutput/makeOccluder(_:material:)``.
@MainActor
public final class SoundOccluder {
    /// The occluder's shape.
    public let mesh: SoundMesh
    /// What it is made of.
    public let material: SoundMaterial
    /// World position. ``node`` overrides it.
    public var position = Vector3.zero
    /// A node the occluder follows, for example a door. Its scale is ignored.
    public weak var node: Node?

    private var placed: (pose: SoundPose, obstacle: SoundObstacle)?

    var pose: SoundPose { node.map { SoundPose($0) } ?? SoundPose(position: position) }

    init(mesh: SoundMesh, material: SoundMaterial) {
        self.mesh = mesh
        self.material = material
    }

    /// The occluder where it is now.
    func obstacle() -> SoundObstacle {
        let pose = pose
        if let placed, placed.pose == pose { return placed.obstacle }

        let obstacle = SoundObstacle(mesh, material: material, pose: pose)
        placed = (pose, obstacle)
        return obstacle
    }
}

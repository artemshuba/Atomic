/// Where an ``AnimatorComponent`` computes the vertices of its skinned meshes.
public enum SkinningBackend: Sendable, Equatable {
    /// On the GPU, once per pose, before the frame's first pass. A mesh whose morph targets the skeleton
    /// drives, or that no joint moves, stays on the CPU.
    case gpu
    /// On the CPU, on the main actor, when the pose changes.
    case cpu
}

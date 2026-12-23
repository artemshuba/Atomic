import AtomicAnimationCore
import AtomicBase
import Foundation
import QuartzCore
import simd

/// Plays a ``Skeleton`` on a node and keeps the character's skinned meshes and joint attachments
/// in its pose.
///
/// Attach it to a character's root node. Skinned meshes added with
/// ``addSkinnedMesh(_:template:material:castsShadows:name:)`` become child nodes whose mesh is
/// deformed in place for every new pose, so it keeps its identity and the renderer treats it as deforming
/// geometry, not new content.
/// The skeleton's model space is the root node's local space.
///
/// The component does not tick itself: call ``advance(by:)`` from whatever clock the host uses, or
/// ``drive(from:)`` to advance once per presented frame.
///
/// With the ``SkinningBackend/gpu`` backend a new pose costs the main actor a matrix per joint, and the
/// renderer computes the vertices (`Mesh.deform(with:parameters:bounds:)`). Such a mesh's `vertices` stay in
/// the rest pose; `deformedVertices` computes the posed ones on the CPU, which is also what picking, ray
/// tracing and the path tracer use.
///
/// - Important: With the ``SkinningBackend/cpu`` backend, and for meshes the GPU one leaves to it, skinning
///   runs on the main actor when the pose changes; budget it with the host's vertex counts.
@MainActor
public final class AnimatorComponent: ComponentAttachable {
    public weak var node: Node?
    /// Driven explicitly (``advance(by:)``, ``drive(from:)``), never by the fixed-step tick.
    public var wantsFixedUpdate: Bool { false }

    public let skeleton: Skeleton
    /// Where the skinned meshes' vertices are computed.
    public let skinning: SkinningBackend
    /// The playback state; ``advance(by:)`` moves it on and re-poses.
    public private(set) var player: AnimationPlayer
    /// The pose last evaluated or set. ``setModelTransforms(_:)`` shows joints it does not describe.
    public private(set) var pose: SkeletonPose
    /// Each joint's transform in the root node's local space, as currently shown.
    public private(set) var jointModelTransforms: [simd_float4x4] = []

    private struct Part {
        let node: Node
        let component: MeshComponent
        let deformer: Deformer
        var mesh: Mesh
    }

    private enum Deformer {
        case gpu(GPUSkin)
        case cpu(SkinDeformer)
    }

    private struct Attachment {
        let node: Node
        let joint: Int
        let offset: JointTransform
    }

    private var parts: [Part] = []
    private var attachments: [Attachment] = []
    private var lastFrameTime: CFTimeInterval?

    public init(skeleton: Skeleton, skinning: SkinningBackend = .gpu) {
        self.skeleton = skeleton
        self.skinning = skinning
        pose = skeleton.bindPose
        player = AnimationPlayer(basePose: skeleton.bindPose)
        skeleton.modelTransforms(for: pose, into: &jointModelTransforms)
    }

    public func onAttach() {
        guard let node else { return }
        for part in parts where part.node.parent == nil { node.addChild(part.node) }
        for attachment in attachments where attachment.node.parent == nil { node.addChild(attachment.node) }
    }

    // MARK: Content

    /// Adds a mesh that follows the skeleton and returns its node, a child of the root node.
    ///
    /// - Parameters:
    ///   - geometry: Rest positions, normals, skin and morphs, in the skeleton's model space.
    ///   - template: The rendered mesh: its UVs, colours and indices are kept; positions, normals
    ///     and tangents are replaced by the deformed ones. Its own tangents are deformed when the geometry
    ///     has none. It must have one vertex per geometry position.
    /// - Throws: ``Skin/BindingError`` when the skin names a joint the skeleton lacks.
    @discardableResult
    public func addSkinnedMesh(_ geometry: SkinnedGeometry, template: Mesh, material: any Material,
                               castsShadows: Bool = true, name: String) throws -> Node {
        precondition(template.vertices.count == geometry.positions.count,
                     "the template mesh has \(template.vertices.count) vertices, the geometry \(geometry.positions.count)")
        let deformer = try makeDeformer(geometry, template: template)
        let child = Node(name: name)
        let component = MeshComponent(mesh: template, material: material, castsShadows: castsShadows)
        child.addComponent(component)
        node?.addChild(child)
        var part = Part(node: child, component: component, deformer: deformer, mesh: template)
        publish(&part)
        parts.append(part)
        return child
    }

    /// Makes `attached` follow a joint: it becomes a child of the root node and its local transform is
    /// set to the joint's, followed by `offset` (in the joint's space), for every pose.
    ///
    /// - Returns: Whether the skeleton has the joint.
    @discardableResult
    public func attach(_ attached: Node, toJoint jointName: String, offset: JointTransform = .identity) -> Bool {
        guard let joint = skeleton.index(of: jointName) else { return false }
        attached.removeFromParent()
        node?.addChild(attached)
        let attachment = Attachment(node: attached, joint: joint, offset: offset)
        place(attachment)
        attachments.append(attachment)
        return true
    }

    // MARK: Playback

    /// Plays a pose source (a ``BoundClip``, a blend, a simulation) from its start.
    public func play(_ source: any PoseSource, crossfade: Float = 0) {
        player.play(source, crossfade: crossfade)
        evaluate()
    }

    /// Binds `clip` to the skeleton and plays it. Returns the bound clip, whose
    /// ``BoundClip/unmatchedNames`` lists tracks the skeleton has no joint for.
    @discardableResult
    public func play(_ clip: AnimationClip, crossfade: Float = 0) -> BoundClip {
        let bound = BoundClip(clip, skeleton: skeleton)
        play(bound, crossfade: crossfade)
        return bound
    }

    public var speed: Float {
        get { player.speed }
        set { player.speed = newValue }
    }

    public var loops: Bool {
        get { player.loops }
        set { player.loops = newValue }
    }

    public var isPlaying: Bool {
        get { player.isPlaying }
        set { player.isPlaying = newValue }
    }

    public func seek(to seconds: Float) {
        player.seek(to: seconds)
        evaluate()
    }

    /// Moves playback on by `seconds` and re-poses when the pose changed.
    ///
    /// - Returns: Whether the pose was evaluated again.
    @discardableResult
    public func advance(by seconds: Float) -> Bool {
        guard player.advance(by: seconds) else { return false }
        evaluate()
        return true
    }

    /// Advances once per presented frame by the real time between frames, from a runtime's render
    /// observer. Display-rate driving keeps motion even on high-refresh displays, where a fixed
    /// simulation step would show some poses twice. A gap longer than 0.1 s (a hidden window, a
    /// load) advances by 0.1 s only. Keep the returned subscription alive.
    public func drive(from runtime: SceneRuntime) -> EventSubscription {
        runtime.addRenderObserver { [weak self] in
            guard let self else { return }
            let now = CACurrentMediaTime()
            defer { self.lastFrameTime = now }
            guard let last = self.lastFrameTime else { return }
            self.advance(by: Float(min(now - last, 0.1)))
        }
    }

    /// Shows `newPose` (from any source the host evaluates itself) until playback evaluates again.
    public func setPose(_ newPose: SkeletonPose) {
        precondition(newPose.localTransforms.count == skeleton.joints.count
                     && newPose.morphWeights.count == skeleton.morphChannels.count, "a pose of another skeleton")
        pose = newPose
        apply()
    }

    /// Shows joints the host computed itself: each one's transform in the root node's local space, in the
    /// skeleton's order. For motion that translation, rotation and scale cannot express, or that comes from a
    /// simulation. Lasts until playback or ``setPose(_:)`` poses the skeleton again.
    ///
    /// Meshes take the matrices as they are; nodes attached to joints take their translation, rotation and
    /// scale. Morph weights stay those of ``pose``.
    public func setModelTransforms(_ transforms: [simd_float4x4]) {
        precondition(transforms.count == skeleton.joints.count, "transforms of another skeleton")
        jointModelTransforms = transforms
        publish()
    }

    // MARK: Publishing

    private func makeDeformer(_ geometry: SkinnedGeometry, template: Mesh) throws -> Deformer {
        if skinning == .gpu, let skin = try GPUSkin(geometry: geometry, template: template, skeleton: skeleton) {
            return .gpu(skin)
        }

        var geometry = geometry
        if geometry.tangents.isEmpty { geometry.tangents = SkinnedAttributes.tangents(of: template.vertices) }
        return .cpu(try SkinDeformer(geometry: geometry, skeleton: skeleton))
    }

    private func evaluate() {
        player.evaluate(into: &pose)
        apply()
    }

    private func apply() {
        skeleton.modelTransforms(for: pose, into: &jointModelTransforms)
        publish()
    }

    private func publish() {
        for index in parts.indices { publish(&parts[index]) }
        for attachment in attachments { place(attachment) }
    }

    private func publish(_ part: inout Part) {
        switch part.deformer {
        case .gpu(let skin):
            skin.pose(&part.mesh, modelTransforms: jointModelTransforms)
        case .cpu(let deformer):
            deformer.update(modelTransforms: jointModelTransforms, morphWeights: pose.morphWeights)
            part.mesh.mutateVertices(conservativeBounds: deformer.bounds.map(AxisAlignedBoundingBox.init(corners:))) {
                deformer.deformed.write(to: &$0)
            }
        }
        part.component.mesh = part.mesh
    }

    private func place(_ attachment: Attachment) {
        let matrix = jointModelTransforms[attachment.joint] * attachment.offset.matrix
        let x = SIMD3(matrix.columns.0.x, matrix.columns.0.y, matrix.columns.0.z)
        let y = SIMD3(matrix.columns.1.x, matrix.columns.1.y, matrix.columns.1.z)
        let z = SIMD3(matrix.columns.2.x, matrix.columns.2.y, matrix.columns.2.z)
        let scale = SIMD3(simd_length(x), simd_length(y), simd_length(z))
        let rotation = simd_quatf(simd_float3x3(x / max(scale.x, .leastNonzeroMagnitude),
                                                y / max(scale.y, .leastNonzeroMagnitude),
                                                z / max(scale.z, .leastNonzeroMagnitude))).normalized
        let node = attachment.node
        node.position = Vector3(matrix.columns.3.x, matrix.columns.3.y, matrix.columns.3.z)
        node.orientation = Quaternion(rotation.imag.x, rotation.imag.y, rotation.imag.z, rotation.real)
        node.scale = Vector3(scale.x, scale.y, scale.z)
    }
}

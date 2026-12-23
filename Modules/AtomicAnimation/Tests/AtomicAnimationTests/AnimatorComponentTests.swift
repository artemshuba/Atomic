import AtomicAnimation
import AtomicAnimationCore
import AtomicBase
import simd
import Testing

@MainActor
struct AnimatorComponentTests {
    private let quarterTurnZ = simd_quatf(angle: .pi / 2, axis: SIMD3(0, 0, 1))

    private func chain() throws -> Skeleton {
        try Skeleton(joints: [
            .init(name: "root", parent: nil, bindTransform: .identity),
            .init(name: "child", parent: 0, bindTransform: JointTransform(translation: SIMD3(0, 1, 0)))
        ])
    }

    /// A triangle bound entirely to the child joint, above it.
    private func triangle(_ skeleton: Skeleton) throws -> (SkinnedGeometry, Mesh) {
        let positions: [SIMD3<Float>] = [SIMD3(0, 1, 0), SIMD3(0, 2, 0), SIMD3(0.5, 1, 0)]
        let binding = SkinBinding(vertexCount: 3, influences: (0..<3).map { .init(vertex: $0, joint: 0, weight: 1) })
        let skin = try Skin(jointNames: ["child"], binding: binding, boundTo: skeleton)
        let geometry = SkinnedGeometry(positions: positions, normals: Array(repeating: SIMD3(0, 0, 1), count: 3), skin: skin)
        let template = Mesh(vertices: positions.enumerated().map { index, p in
            Vertex(position: Vector3(p.x, p.y, p.z), color: Vector3(1, 1, 1), normal: Vector3(0, 0, 1),
                   uv: Vector2(Float(index), 0))
        }, indices: [0, 1, 2])
        return (geometry, template)
    }

    private func bend() -> AnimationClip {
        AnimationClip(name: "bend", jointTracks: [
            JointTrack(joint: "child", rotation: AnimationChannel(times: [0, 1], values: [simd_quatf(angle: 0, axis: SIMD3(0, 0, 1)), quarterTurnZ]))
        ])
    }

    @Test func playingRewritesTheMeshInPlaceAndKeepsItsIdentity() throws {
        let skeleton = try chain()
        let root = Node(name: "Character")
        let animator = AnimatorComponent(skeleton: skeleton)
        root.addComponent(animator)
        let (geometry, template) = try triangle(skeleton)
        let child = try animator.addSkinnedMesh(geometry, template: template, material: BasicMaterial(color: Vector3(1, 1, 1)),
                                                name: "Arm")
        #expect(child.parent === root)
        let meshComponent = try #require(child.getComponent(MeshComponent.self))
        let identity = meshComponent.mesh.id
        animator.loops = false
        animator.play(bend())
        #expect(animator.advance(by: 1))
        let mesh = meshComponent.mesh
        #expect(mesh.id == identity)
        // The vertex at (0, 2, 0) is one unit above the child; a quarter turn about Z puts it at (-1, 1, 0).
        let tip = mesh.deformedVertices[1].position
        #expect(abs(tip.x + 1) < 1e-5 && abs(tip.y - 1) < 1e-5)
        // UVs come from the template untouched.
        #expect(mesh.vertices[2].uv == Vector2(2, 0))
        #expect(!animator.advance(by: 1), "a held clip at its end does not re-pose")
    }

    @Test func attachedNodesFollowTheirJoint() throws {
        let skeleton = try chain()
        let root = Node(name: "Character")
        let animator = AnimatorComponent(skeleton: skeleton)
        root.addComponent(animator)
        let prop = Node(name: "Prop")
        #expect(animator.attach(prop, toJoint: "child", offset: JointTransform(translation: SIMD3(0, 1, 0))))
        #expect(!animator.attach(Node(name: "Nothing"), toJoint: "tail"))
        #expect(prop.parent === root)
        #expect(abs(prop.position.y - 2) < 1e-5)
        animator.loops = false
        animator.play(bend())
        animator.advance(by: 1)
        #expect(abs(prop.position.x + 1) < 1e-5 && abs(prop.position.y - 1) < 1e-5)
    }

    @Test func meshesAddedBeforeAttachingJoinTheNodeOnAttach() throws {
        let skeleton = try chain()
        let animator = AnimatorComponent(skeleton: skeleton)
        let (geometry, template) = try triangle(skeleton)
        let child = try animator.addSkinnedMesh(geometry, template: template, material: BasicMaterial(color: Vector3(1, 1, 1)),
                                                name: "Arm")
        #expect(child.parent == nil)
        let root = Node(name: "Character")
        root.addComponent(animator)
        #expect(child.parent === root)
    }
}

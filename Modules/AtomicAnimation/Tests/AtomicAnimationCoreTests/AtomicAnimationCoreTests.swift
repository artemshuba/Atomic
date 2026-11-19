import AtomicAnimationCore
import simd
import Testing

private func close(_ a: SIMD3<Float>, _ b: SIMD3<Float>, _ tolerance: Float = 1e-5) -> Bool {
    simd_length(a - b) <= tolerance
}

private func point(_ matrix: simd_float4x4, _ p: SIMD3<Float>) -> SIMD3<Float> {
    let r = matrix * SIMD4(p, 1)
    return SIMD3(r.x, r.y, r.z)
}

private let quarterTurnZ = simd_quatf(angle: .pi / 2, axis: SIMD3(0, 0, 1))

/// A root at the origin and a child one unit up: the smallest chain that bends.
private func chain(morphChannels: [String] = []) throws -> Skeleton {
    try Skeleton(joints: [
        .init(name: "root", parent: nil, bindTransform: .identity),
        .init(name: "child", parent: 0, bindTransform: JointTransform(translation: SIMD3(0, 1, 0)))
    ], morphChannels: morphChannels)
}

struct JointTransformTests {
    @Test func matrixScalesThenRotatesThenTranslates() {
        let transform = JointTransform(translation: SIMD3(1, 2, 3), rotation: quarterTurnZ, scale: SIMD3(repeating: 2))
        // (1, 0, 0) → scaled (2, 0, 0) → turned (0, 2, 0) → moved (1, 4, 3).
        #expect(close(point(transform.matrix, SIMD3(1, 0, 0)), SIMD3(1, 4, 3)))
    }

    @Test func interpolationTakesTheShorterArc() {
        let a = JointTransform(rotation: simd_quatf(angle: 0.2, axis: SIMD3(0, 1, 0)))
        // The same rotation as 0.4 rad, written as the opposite quaternion.
        let b = JointTransform(rotation: -simd_quatf(angle: 0.4, axis: SIMD3(0, 1, 0)))
        let middle = a.interpolated(to: b, 0.5)
        #expect(abs(abs(middle.rotation.angle) - 0.3) < 1e-4 || abs(abs(middle.rotation.angle) - (2 * .pi - 0.3)) < 1e-4)
        #expect(close(middle.rotation.act(SIMD3(1, 0, 0)), simd_quatf(angle: 0.3, axis: SIMD3(0, 1, 0)).act(SIMD3(1, 0, 0))))
    }
}

struct SkeletonTests {
    @Test func rejectsAParentAfterItsChild() {
        #expect(throws: Skeleton.ValidationError.parentNotBeforeChild(joint: 0)) {
            try Skeleton(joints: [.init(name: "a", parent: 1, bindTransform: .identity),
                                  .init(name: "b", parent: nil, bindTransform: .identity)])
        }
    }

    @Test func rejectsDuplicateNames() {
        #expect(throws: Skeleton.ValidationError.duplicateJointName("a")) {
            try Skeleton(joints: [.init(name: "a", parent: nil, bindTransform: .identity),
                                  .init(name: "a", parent: 0, bindTransform: .identity)])
        }
    }

    @Test func modelTransformsComposeParentFirst() throws {
        let skeleton = try chain()
        var pose = skeleton.bindPose
        pose.localTransforms[0] = JointTransform(translation: SIMD3(0, 1, 0), rotation: quarterTurnZ)
        var model: [simd_float4x4] = []
        skeleton.modelTransforms(for: pose, into: &model)
        // The child's offset (0, 1, 0) turns with the root to (-1, 0, 0), then the root's (0, 1, 0) adds.
        #expect(close(point(model[1], .zero), SIMD3(-1, 1, 0)))
        #expect(skeleton.index(of: "child") == 1)
        #expect(skeleton.index(of: "missing") == nil)
    }

    @Test func maskedBlendLeavesMaskedJointsAlone() throws {
        let skeleton = try chain()
        var target = skeleton.bindPose
        target.localTransforms[0].translation = SIMD3(2, 0, 0)
        target.localTransforms[1].translation = SIMD3(0, 3, 0)
        let blended = skeleton.bindPose.blended(with: target, weight: 0.5, mask: [1, 0])
        #expect(close(blended.localTransforms[0].translation, SIMD3(1, 0, 0)))
        #expect(close(blended.localTransforms[1].translation, SIMD3(0, 1, 0)))
    }
}

struct ChannelAndClipTests {
    @Test func linearChannelsInterpolateAndClamp() {
        let channel = AnimationChannel<Float>(times: [0, 1, 3], values: [0, 10, 30])
        #expect(channel.value(at: 0.5) == 5)
        #expect(channel.value(at: 2) == 20)
        #expect(channel.value(at: -1) == 0)
        #expect(channel.value(at: 9) == 30)
    }

    @Test func stepChannelsHoldUntilTheNextKey() {
        let channel = AnimationChannel<Float>(times: [0, 1], values: [4, 8], interpolation: .step)
        #expect(channel.value(at: 0.99) == 4)
        #expect(channel.value(at: 1) == 8)
    }

    @Test func clipsBindByNameAndLeaveOtherJointsAtTheBase() throws {
        let skeleton = try chain()
        let clip = AnimationClip(name: "bend", jointTracks: [
            JointTrack(joint: "child", rotation: AnimationChannel(times: [0, 2], values: [simd_quatf(angle: 0, axis: SIMD3(0, 0, 1)), quarterTurnZ])),
            JointTrack(joint: "tail", translation: AnimationChannel(constant: SIMD3(9, 9, 9)))
        ])
        #expect(clip.duration == 2)
        let bound = BoundClip(clip, skeleton: skeleton)
        #expect(bound.unmatchedNames == ["tail"])
        var pose = skeleton.bindPose
        bound.sample(at: 2, into: &pose)
        #expect(pose.localTransforms[0] == .identity)
        #expect(close(pose.localTransforms[1].rotation.act(SIMD3(0, 1, 0)), SIMD3(-1, 0, 0)))
        // Translation is not animated, so the bind offset stays.
        #expect(pose.localTransforms[1].translation == SIMD3(0, 1, 0))
    }

    @Test func morphTracksDriveNamedChannels() throws {
        let skeleton = try chain(morphChannels: ["smile"])
        let clip = AnimationClip(name: "smile", jointTracks: [],
                                 morphTracks: [MorphTrack(channel: "smile", weights: AnimationChannel(times: [0, 1], values: [0, 1]))])
        var pose = skeleton.bindPose
        BoundClip(clip, skeleton: skeleton).sample(at: 0.25, into: &pose)
        #expect(pose.morphWeights == [0.25])
    }
}

struct AnimationPlayerTests {
    private func slide(_ name: String, to x: Float) -> AnimationClip {
        AnimationClip(name: name, jointTracks: [
            JointTrack(joint: "root", translation: AnimationChannel(times: [0, 1], values: [.zero, SIMD3(x, 0, 0)]))
        ])
    }

    @Test func loopingWrapsAndHoldingStopsAtTheEnd() throws {
        let skeleton = try chain()
        var player = AnimationPlayer(basePose: skeleton.bindPose)
        player.play(BoundClip(slide("a", to: 4), skeleton: skeleton))
        player.advance(by: 1.25)
        #expect(abs(player.time - 0.25) < 1e-5)
        player.loops = false
        player.advance(by: 5)
        #expect(player.time == 1)
        var pose = skeleton.bindPose
        player.evaluate(into: &pose)
        #expect(close(pose.localTransforms[0].translation, SIMD3(4, 0, 0)))
    }

    @Test func crossfadeBlendsTheOutgoingSourceOut() throws {
        let skeleton = try chain()
        var player = AnimationPlayer(basePose: skeleton.bindPose)
        player.loops = false
        player.play(BoundClip(slide("right", to: 2), skeleton: skeleton))
        player.advance(by: 1)  // the first clip now holds x = 2
        player.play(BoundClip(AnimationClip(name: "still", duration: 1, jointTracks: []), skeleton: skeleton), crossfade: 0.5)
        player.advance(by: 0.25)
        var pose = skeleton.bindPose
        player.evaluate(into: &pose)
        // Halfway through the fade between x = 2 (outgoing) and the base pose's x = 0.
        #expect(close(pose.localTransforms[0].translation, SIMD3(1, 0, 0)))
        player.advance(by: 0.5)
        #expect(!player.isCrossfading)
        player.evaluate(into: &pose)
        #expect(close(pose.localTransforms[0].translation, .zero))
    }
}

struct SkinningTests {
    /// One vertex shared half and half between the joints, 0.5 above the child.
    private func shared(_ skeleton: Skeleton, morphs: [MorphTarget] = []) throws -> SkinnedGeometry {
        let binding = SkinBinding(vertexCount: 1, influences: [.init(vertex: 0, joint: 0, weight: 2),
                                                               .init(vertex: 0, joint: 1, weight: 2)])
        let skin = try Skin(jointNames: ["root", "child"], binding: binding, boundTo: skeleton)
        return SkinnedGeometry(positions: [SIMD3(0, 1.5, 0)], normals: [SIMD3(1, 0, 0)], skin: skin, morphs: morphs)
    }

    @Test func bindingDropsTinyWeightsAndNormalises() {
        let binding = SkinBinding(vertexCount: 2, influences: [
            .init(vertex: 0, joint: 3, weight: 3), .init(vertex: 0, joint: 1, weight: 1),
            .init(vertex: 0, joint: 2, weight: 1e-6), .init(vertex: 1, joint: 0, weight: 0)
        ])
        #expect(binding.offsets == [0, 2, 2])
        #expect(binding.joints == [1, 3])
        #expect(binding.weights == [0.25, 0.75])
    }

    @Test func theBindPoseLeavesVerticesInPlace() throws {
        let skeleton = try Skeleton(joints: [
            .init(name: "root", parent: nil, bindTransform: JointTransform(translation: SIMD3(0.3, 0, 0), rotation: quarterTurnZ)),
            .init(name: "child", parent: 0, bindTransform: JointTransform(translation: SIMD3(0, 1, 0), scale: SIMD3(repeating: 2)))
        ])
        let deformer = try SkinDeformer(geometry: shared(skeleton), skeleton: skeleton)
        #expect(close(deformer.positions[0], SIMD3(0, 1.5, 0)))
        #expect(close(deformer.normals[0], SIMD3(1, 0, 0)))
    }

    @Test func linearBlendSkinningAveragesTheJointTransforms() throws {
        let skeleton = try chain()
        let deformer = try SkinDeformer(geometry: shared(skeleton), skeleton: skeleton)
        var pose = skeleton.bindPose
        pose.localTransforms[1].rotation = quarterTurnZ
        deformer.update(pose: pose)
        // Root: (0, 1.5, 0). Child, turned about its origin at y = 1: (-0.5, 1, 0). Half of each:
        #expect(close(deformer.positions[0], SIMD3(-0.25, 1.25, 0)))
        // Normals: (1, 0, 0) and (0, 1, 0), averaged and renormalised.
        #expect(close(deformer.normals[0], simd_normalize(SIMD3(1, 1, 0))))
        let bounds = try #require(deformer.bounds)
        #expect(close(bounds.min, SIMD3(-0.25, 1.25, 0)) && close(bounds.max, SIMD3(-0.25, 1.25, 0)))
    }

    @Test func tangentsTurnWithTheJointsAndKeepTheirSign() throws {
        let skeleton = try chain()
        let plain = try shared(skeleton)
        let geometry = SkinnedGeometry(positions: plain.positions, normals: plain.normals,
                                       tangents: [SIMD4(0, 1, 0, -1)], skin: plain.skin)
        let deformer = try SkinDeformer(geometry: geometry, skeleton: skeleton)
        var pose = skeleton.bindPose
        pose.localTransforms[1].rotation = quarterTurnZ
        deformer.update(pose: pose)
        // (0, 1, 0) from the root and (-1, 0, 0) from the turned child, averaged and renormalised.
        let tangent = deformer.tangents[0]
        #expect(close(SIMD3(tangent.x, tangent.y, tangent.z), simd_normalize(SIMD3(-1, 1, 0))))
        #expect(tangent.w == -1)
        #expect(try SkinDeformer(geometry: plain, skeleton: skeleton).tangents.isEmpty)
    }

    @Test func morphsApplyBeforeSkinningAndUnknownChannelsAreReported() throws {
        let skeleton = try chain(morphChannels: ["bulge"])
        let morphs = [MorphTarget(channel: "bulge", vertices: [0], positionDeltas: [SIMD3(0, 0, 1)]),
                      MorphTarget(channel: "frown", vertices: [0], positionDeltas: [SIMD3(5, 5, 5)])]
        let deformer = try SkinDeformer(geometry: shared(skeleton, morphs: morphs), skeleton: skeleton)
        #expect(deformer.unmatchedMorphChannels == ["frown"])
        var pose = skeleton.bindPose
        pose.morphWeights = [0.5]
        deformer.update(pose: pose)
        #expect(close(deformer.positions[0], SIMD3(0, 1.5, 0.5)))
    }

    @Test func aSkinNamingAMissingJointFails() throws {
        let skeleton = try chain()
        let binding = SkinBinding(vertexCount: 1, influences: [.init(vertex: 0, joint: 0, weight: 1)])
        #expect(throws: Skin.BindingError.missingJoint("hand")) {
            try Skin(jointNames: ["hand"], binding: binding, boundTo: skeleton)
        }
    }
}

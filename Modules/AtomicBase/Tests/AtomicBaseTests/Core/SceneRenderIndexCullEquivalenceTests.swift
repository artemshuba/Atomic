//
//  SceneRenderIndexCullEquivalenceTests.swift
//  AtomicBaseTests
//
//  The
//  incremental index-update + BVH-refit path must produce frustum-cull results *identical* to a full
//  rebuild for moved occluders/occludees. This drives a scene of random movers over many frames and
//  compares the incrementally-updated collector's visible set against a fresh-per-frame collector
//  (which rebuilds the index from scratch each frame — the ground truth).
//

import XCTest
@testable import AtomicBase

@MainActor
final class SceneRenderIndexCullEquivalenceTests: XCTestCase {

    /// SplitMix64 — deterministic movers so a failure reproduces.
    private struct RNG: RandomNumberGenerator {
        var state: UInt64
        mutating func next() -> UInt64 {
            state &+= 0x9E37_79B9_7F4A_7C15
            var z = state
            z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
            z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
            return z ^ (z >> 31)
        }
    }

    private func unit(_ rng: inout RNG) -> Float {
        Float(rng.next() >> 11) * (1.0 / Float(1 << 53))
    }

    private func range(_ lo: Float, _ hi: Float, _ rng: inout RNG) -> Float {
        lo + unit(&rng) * (hi - lo)
    }

    private func visible(_ submission: SceneRenderSubmission) -> Set<ObjectIdentifier> {
        Set(submission.renderItems.map { ObjectIdentifier($0.node) })
    }

    func testIncrementalCullMatchesFullRebuildAcrossManyMoverFrames() throws {
        var rng = RNG(state: 0xC0FFEE_1234)

        let scene = Scene()
        // Camera looks down +Z; a mix of always-in-view, sometimes-in-view, and far objects so movers
        // cross the frustum boundary in both directions.
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 40), lookAt: .zero, fov: 60, far: 300)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))

        let total = 120
        var nodes: [Node] = []
        for i in 0..<total {
            nodes.append(scene.addMesh(
                name: "obj\(i)", mesh: Primitives.cube(), material: BasicMaterial(),
                position: Vector3(range(-30, 30, &rng), range(-30, 30, &rng), range(-40, 40, &rng))))
        }

        // Persistent collector: reuses its index, so it takes the incremental transform-update path.
        let incremental = SceneRenderCollector()
        incremental.useSpatialIndex = true

        for frame in 0..<60 {
            // Move a random subset each frame — some near, some flung far behind/ahead so they cross
            // the frustum plane and the moved-occludee cull path is genuinely exercised.
            let moverCount = 5 + Int(rng.next() % 15)
            for _ in 0..<moverCount {
                let node = nodes[Int(rng.next() % UInt64(total))]
                if rng.next() % 4 == 0 {
                    node.position = Vector3(range(-30, 30, &rng), range(-30, 30, &rng), range(200, 260, &rng)) // fling far
                } else {
                    node.position = Vector3(range(-30, 30, &rng), range(-30, 30, &rng), range(-40, 40, &rng))
                }
            }

            let incrementalVisible = visible(incremental.collect(scene: scene, camera: camera))

            // Ground truth: a brand-new collector rebuilds the index from the *current* scene state.
            let reference = SceneRenderCollector()
            reference.useSpatialIndex = true
            let referenceVisible = visible(reference.collect(scene: scene, camera: camera))

            XCTAssertEqual(incrementalVisible, referenceVisible,
                           "frame \(frame): incremental cull set diverged from a full rebuild")
        }
    }

    func testIncrementalMatchesGraphWalkAcrossMoverFrames() throws {
        // Cross-check against the non-index graph walk too, so a refit bug can't hide behind a shared
        // index code path.
        var rng = RNG(state: 0xA11CE_9999)
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 35), lookAt: .zero, fov: 70, far: 250)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))

        var nodes: [Node] = []
        for i in 0..<80 {
            nodes.append(scene.addMesh(
                name: "n\(i)", mesh: Primitives.cube(), material: BasicMaterial(),
                position: Vector3(range(-25, 25, &rng), range(-25, 25, &rng), range(-30, 30, &rng))))
        }

        let incremental = SceneRenderCollector()
        incremental.useSpatialIndex = true
        let graphWalk = SceneRenderCollector()
        graphWalk.useSpatialIndex = false

        for frame in 0..<40 {
            for _ in 0..<8 {
                let node = nodes[Int(rng.next() % UInt64(nodes.count))]
                node.position = Vector3(range(-25, 25, &rng), range(-25, 25, &rng), range(-30, 220, &rng))
            }
            let a = visible(incremental.collect(scene: scene, camera: camera))
            let b = visible(graphWalk.collect(scene: scene, camera: camera))
            XCTAssertEqual(a, b, "frame \(frame): incremental index cull set diverged from the graph walk")
        }
    }
}

//
//  MetalHiZLargeSceneTests.swift
//  AtomicBaseTests
//
//  A/B perf harness on a large room-grid scene: measures the per-frame CPU candidate fill and GPU
//  classify cost at scale (hundreds of meshes). The occlusion *win* ratio is read from the in-editor
//  `Hi-Z Vis` overlay against real rendered depth; this harness bounds the *cost* side automatically.
//

import XCTest
import Metal
@testable import AtomicBase

@MainActor
final class MetalHiZLargeSceneTests: XCTestCase {
    private func buildRoomGrid(_ scene: Scene, rooms: Int) {
        for i in 0 ..< rooms {
            for j in 0 ..< rooms {
                let ox = Float(i) * 6, oz = Float(j) * 6
                _ = scene.addMesh(name: "Floor\(i)_\(j)", mesh: Primitives.plane(width: 6, depth: 6),
                                  material: BasicMaterial(), position: Vector3(ox, 0, oz))
                _ = scene.addMesh(name: "WallX\(i)_\(j)", mesh: Primitives.cube(), material: BasicMaterial(),
                                  position: Vector3(ox - 3, 1.5, oz), scale: Vector3(0.2, 3, 6))
                _ = scene.addMesh(name: "WallZ\(i)_\(j)", mesh: Primitives.cube(), material: BasicMaterial(),
                                  position: Vector3(ox, 1.5, oz - 3), scale: Vector3(6, 3, 0.2))
                _ = scene.addMesh(name: "Prop\(i)_\(j)", mesh: Primitives.cube(), material: BasicMaterial(),
                                  position: Vector3(ox, 0.5, oz))
            }
        }
    }

    func testLargeSceneCandidateFillAndClassifyCost() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal device unavailable") }
        let queue = try XCTUnwrap(device.makeCommandQueue())
        let library = try makeAtomicBaseLibrary(device: device)
        let pyramidPass = MetalHiZPyramidPass(device: device, storageMode: .private)
        try pyramidPass.configure(library: library)
        let visibilityPass = MetalHiZVisibilityPass(device: device, frameSlotCount: 1)
        try visibilityPass.configure(library: library)

        let rooms = 8                       // 8x8 rooms x 4 meshes = 256 meshes
        let scene = Scene()
        buildRoomGrid(scene, rooms: rooms)
        let center = Float(rooms) * 3
        let cameraNode = scene.addCamera(position: Vector3(center, Float(rooms) * 4, center),
                                         lookAt: Vector3(center, 0, center), fov: 70, far: 2000)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))

        let width = 1920, height = 1080
        let submission = SceneRenderCollector().collect(scene: scene, camera: camera)
        let projector = ScreenSpaceProjector(
            viewProjectionMatrix: camera.projectionMatrix * camera.viewMatrix, width: width, height: height)

        // CPU candidate fill cost.
        let cpuStart = CACurrentMediaTime()
        let candidates = MetalHiZVisibilityPass.makeCandidates(
            renderItems: submission.renderItems, projector: projector, width: width, height: height)
        let cpuMilliseconds = (CACurrentMediaTime() - cpuStart) * 1000

        // GPU build + classify cost.
        let source = makeUniformDepth(device, width: width, height: height, value: 0.3)
        let cmd = try XCTUnwrap(queue.makeCommandBuffer())
        pyramidPass.build(source: source, commandBuffer: cmd)
        let pyramid = try XCTUnwrap(pyramidPass.pyramidTexture)
        visibilityPass.classify(candidates: candidates, pyramid: pyramid,
                                mip0Width: width, mip0Height: height, mipCount: pyramidPass.mipCount,
                                frameSlot: 0, commandBuffer: cmd)
        cmd.commit()
        cmd.waitUntilCompleted()
        let gpuMilliseconds = (cmd.gpuEndTime - cmd.gpuStartTime) * 1000

        print("""
        Hi-Z large-scene harness: \(rooms)x\(rooms) rooms, \(submission.renderItems.count) frustum-visible \
        (\(submission.culledMeshCount) culled), \(candidates.count) candidates @ \(width)x\(height) → \
        CPU fill \(String(format: "%.3f", cpuMilliseconds)) ms, GPU build+classify \(String(format: "%.3f", gpuMilliseconds)) ms
        """)

        XCTAssertEqual(candidates.count, submission.renderItems.count)
        XCTAssertLessThan(cpuMilliseconds, 50, "candidate fill regressed badly")
        if gpuMilliseconds > 0 { XCTAssertLessThan(gpuMilliseconds, 20, "GPU classify regressed badly") }
    }

    private func makeUniformDepth(_ device: MTLDevice, width: Int, height: Int, value: Float) -> MTLTexture {
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .r32Float, width: width, height: height, mipmapped: false)
        descriptor.storageMode = .shared
        descriptor.usage = [.shaderRead]
        let texture = device.makeTexture(descriptor: descriptor)!
        let values = [Float](repeating: value, count: width * height)
        values.withUnsafeBytes { raw in
            texture.replace(region: MTLRegionMake2D(0, 0, width, height),
                            mipmapLevel: 0, withBytes: raw.baseAddress!, bytesPerRow: width * 4)
        }
        return texture
    }

    private func makeAtomicBaseLibrary(device: MTLDevice) throws -> MTLLibrary {
        let testBundle = Bundle(for: MetalHiZLargeSceneTests.self)
        for bundle in [testBundle, Bundle.main] {
            if let url = bundle.url(forResource: "Atomic_AtomicBase", withExtension: "bundle"),
               let resourceBundle = Bundle(url: url),
               let library = try? device.makeDefaultLibrary(bundle: resourceBundle) {
                return library
            }
            if let library = try? device.makeDefaultLibrary(bundle: bundle) {
                return library
            }
        }
        throw XCTSkip("AtomicBase Metal library unavailable")
    }
}

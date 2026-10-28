import XCTest
import Metal
import simd
import Synchronization
import ImageIO
@testable import AtomicBase

@MainActor
final class ForwardLightCapacityTests: XCTestCase {
    private func makeAtomicBaseLibrary(device: MTLDevice) throws -> MTLLibrary {
        for bundle in [Bundle(for: ForwardLightCapacityTests.self), Bundle.main] {
            if let url = bundle.url(forResource: "Atomic_AtomicBase", withExtension: "bundle"),
               let resources = Bundle(url: url),
               let library = try? device.makeDefaultLibrary(bundle: resources) { return library }
        }
        throw XCTSkip("AtomicBase Metal library bundle unavailable")
    }

    func testFullRegisteredAndWorstCaseListsRetainEverySubmittedIntersection() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let queue = try XCTUnwrap(device.makeCommandQueue())
        let tiling = MetalForwardLightTiling(device: device, frameSlotCount: 2)
        try tiling.configure(library: makeAtomicBaseLibrary(device: device))
        let fixture = StressSceneFactory.make(.lights512, scale: .full)
        let camera = try XCTUnwrap(fixture.scene.activeCamera?.getComponent(CameraComponent.self))
        camera.setAspect(width: 2560, height: 1440)
        let collector = SceneRenderCollector()
        collector.maxLights = 512
        let registered = collector.collect(scene: fixture.scene, camera: camera).lights
        let worst = (0..<512).map { _ in RenderLight(type: .directional, position: .zero,
            direction: Vector3(0, -1, 0), color: Vector3(1, 1, 1), intensity: 1, range: 1) }
        let vp = (camera.projectionMatrix * camera.viewMatrix).metalSIMD
        for lights in [registered, worst] {
            XCTAssertEqual(lights.count, 512)
            let cpu = try XCTUnwrap(tiling.updateTiles(lights: lights, viewProjection: vp,
                viewportSize: CGSize(width: 2560, height: 1440), frameSlot: 0))
            let latest = Mutex<Int?>(nil)
            let observation = MetalLightTilingObservation(frameIndex: 1) { sample in
                latest.withLock { $0 = sample.gpuOverflowCount }
            }
            let command = try XCTUnwrap(queue.makeCommandBuffer())
            let gpu = try XCTUnwrap(tiling.computeTilesGPU(lights: lights, viewProjection: vp,
                viewportSize: CGSize(width: 2560, height: 1440), frameSlot: 1,
                commandBuffer: command, overflowObservation: observation))
            command.commit()
            command.waitUntilCompleted()
            observation.readCompleted(command)
            observation.publish()
            XCTAssertEqual(command.status, .completed)
            XCTAssertEqual(latest.withLock { $0 }, 0)
            XCTAssertEqual(gpu.options.w, 512)
            let cpuHeaders = cpu.headerBuffer.contents().assumingMemoryBound(to: SIMD4<UInt32>.self)
            let gpuHeaders = gpu.headerBuffer.contents().assumingMemoryBound(to: SIMD4<UInt32>.self)
            let cpuIndices = cpu.indexBuffer.contents().assumingMemoryBound(to: UInt32.self)
            let gpuIndices = gpu.indexBuffer.contents().assumingMemoryBound(to: UInt32.self)
            var expected = [[UInt32]](repeating: [], count: 3600)
            for (index, light) in lights.enumerated() {
                guard let bounds = tiling.tileBounds(for: light, viewProjection: vp,
                    width: 2560, height: 1440, columns: 80, rows: 45) else { continue }
                for y in bounds.minY...bounds.maxY {
                    for x in bounds.minX...bounds.maxX { expected[y * 80 + x].append(UInt32(index)) }
                }
            }
            func lists(_ headers: UnsafeMutablePointer<SIMD4<UInt32>>,
                       _ indices: UnsafeMutablePointer<UInt32>) -> [[UInt32]] {
                (0..<3600).map { tile in
                    let header = headers[tile]
                    return Array(UnsafeBufferPointer(start: indices + Int(header.x), count: Int(header.y)))
                }
            }
            XCTAssertTrue(lists(cpuHeaders, cpuIndices) == expected, "CPU must retain the complete ordered overlap list")
            XCTAssertTrue(lists(gpuHeaders, gpuIndices) == expected, "GPU must retain the complete ordered overlap list")
        }
    }

    func testGPUCapacityGrowthRetainsOtherSlotsAndReusesHighWaterStorage() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let queue = try XCTUnwrap(device.makeCommandQueue())
        let tiling = MetalForwardLightTiling(device: device, frameSlotCount: 2)
        try tiling.configure(library: makeAtomicBaseLibrary(device: device))
        func encode(count: Int, slot: Int) throws -> MetalForwardLightTiling.Bindings {
            let lights = (0..<count).map { _ in RenderLight(type: .directional, position: .zero,
                direction: Vector3(0, -1, 0), color: Vector3(1, 1, 1), intensity: 1, range: 1) }
            let command = try XCTUnwrap(queue.makeCommandBuffer())
            let result = try XCTUnwrap(tiling.computeTilesGPU(lights: lights, viewProjection: matrix_identity_float4x4,
                viewportSize: CGSize(width: 128, height: 128), frameSlot: slot, commandBuffer: command))
            command.commit()
            command.waitUntilCompleted()
            XCTAssertEqual(command.status, .completed)
            XCTAssertEqual(result.options.w, Float(max(64, count)))
            let headers = result.headerBuffer.contents().assumingMemoryBound(to: SIMD4<UInt32>.self)
            XCTAssertTrue((0..<16).allSatisfy { headers[$0].y == UInt32(count) })
            return result
        }
        let small = try encode(count: 1, slot: 0)
        XCTAssertEqual(small.indexBuffer.length, 16 * 64 * 4)
        let other = try encode(count: 70, slot: 1)
        let saved = Data(bytes: other.indexBuffer.contents(), count: other.indexBuffer.length)
        let large = try encode(count: 512, slot: 0)
        XCTAssertEqual(large.indexBuffer.length, 16 * 512 * 4)
        XCTAssertFalse(small.indexBuffer === large.indexBuffer)
        XCTAssertEqual(Data(bytes: other.indexBuffer.contents(), count: other.indexBuffer.length), saved)
        let sparse = try encode(count: 1, slot: 0)
        XCTAssertTrue(sparse.indexBuffer === large.indexBuffer)
        let denseAgain = try encode(count: 512, slot: 0)
        XCTAssertTrue(denseAgain.indexBuffer === large.indexBuffer)
    }

    func test512OverlappingLightsMatchCombinedRadianceInBothForwardLoops() async throws {
        let renderer = try MetalRenderer()
        defer { renderer.teardown() }
        for overlay in [false, true] {
            func render(count: Int) async throws -> [UInt8] {
                let scene = Scene(environment: SceneEnvironment(background: .color(.zero), ambientLight: .none))
                let camera = scene.addCamera(position: Vector3(0, 0, 4), lookAt: .zero, fov: 50)
                let material = BasicMaterial(color: Vector3(0.3, 0.3, 0.3), lightingEnabled: !overlay)
                if overlay { material.surface.dynamicLightOverlay = DynamicLightOverlay(isEnabled: true) }
                scene.addMesh(name: "receiver", mesh: Primitives.sphere(radius: 1), material: material,
                    castsShadows: false)
                for _ in 0..<count {
                    scene.addLight(type: .point, intensity: 3 / Float(count), range: 10,
                        position: Vector3(0, 0, 3))
                }
                let result = await renderer.renderImage(scene: scene, camera: camera,
                    size: CGSize(width: 64, height: 64), supersampleFactor: 1)
                let image = try XCTUnwrap(result)
                if let directory = ProcessInfo.processInfo.environment["ATOMIC_LIGHT_CAPACITY_IMAGES"] {
                    let url = URL(fileURLWithPath: directory).appendingPathComponent("\(overlay ? "overlay" : "standard")-\(count).png")
                    let provider = try XCTUnwrap(CGDataProvider(data: Data(image.rgba8Pixels) as CFData))
                    let cgImage = try XCTUnwrap(CGImage(width: image.width, height: image.height,
                        bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: image.width * 4,
                        space: CGColorSpace(name: CGColorSpace.sRGB)!, bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.last.rawValue),
                        provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent))
                    let destination = try XCTUnwrap(CGImageDestinationCreateWithURL(url as CFURL, "public.png" as CFString, 1, nil))
                    CGImageDestinationAddImage(destination, cgImage, nil)
                    XCTAssertTrue(CGImageDestinationFinalize(destination))
                }
                let collector = SceneRenderCollector()
                collector.maxLights = 512
                XCTAssertEqual(collector.collect(scene: scene, camera: try XCTUnwrap(camera.getComponent(CameraComponent.self))).lights.count, count)
                return image.rgba8Pixels
            }
            let combined = try await render(count: 1)
            let split = try await render(count: 512)
            let maxDifference = zip(combined, split).map { abs(Int($0) - Int($1)) }.max() ?? 255
            XCTAssertLessThanOrEqual(maxDifference, 1, "All 512 contributions must reach the \(overlay ? "overlay" : "standard") shader")
        }
    }
}

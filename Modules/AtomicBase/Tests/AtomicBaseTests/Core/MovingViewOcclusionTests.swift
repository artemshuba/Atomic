import QuartzCore
import XCTest
@testable import AtomicBase

/// Ambient occlusion of a view that is drawn smaller while it moves (``MetalRenderer/adaptsRasterResolution``): it must
/// look as it does at rest, or the shadows in every corner blink as the camera starts and stops.
@MainActor
final class MovingViewOcclusionTests: XCTestCase {
    /// Where the camera stands, metres along its own axis: a crease falls on the pixels differently from each.
    private static let cameraOffsets: [Float] = [0, 0.011, 0.022, 0.033, 0.044]
    /// The drawable, pixels.
    private static let viewSize = CGSize(width: 960, height: 640)
    /// Frames the temporal accumulation has settled after.
    private static let settlingFrames = 40
    /// Side of the squares brightness is compared in, pixels: the occlusion is soft, edges are not.
    private static let blockSide = 8
    /// Brightness of the open floor, which nothing occludes, less a little.
    private static let openBrightness: Float = 160

    func testOcclusionStaysAsTheResolutionOfAMovingViewDrops() throws {
        var differences: [Float] = []
        for level in 1..<RasterResolutionGovernor.levels.count {
            for offset in Self.cameraOffsets {
                differences.append(try differenceWhileMoving(level: level, cameraOffset: offset))
            }
        }

        // 0.95 with an occlusion that shrank with the frame, 0.62 with one that does not.
        XCTAssertLessThan(differences.reduce(0, +) / Float(differences.count), 0.78)
    }

    /// How much the shaded floor by a box changes its brightness, 0...255, once the view moves at step `level` of the
    /// resolution.
    private func differenceWhileMoving(level: Int, cameraOffset: Float) throws -> Float {
        let view = try MovingView(scene: makeScene(cameraOffset: cameraOffset), size: Self.viewSize)
        view.renderer.ambientOcclusion = RendererAmbientOcclusionSettings(
            isEnabled: true, intensity: 1, radiusMode: .world, worldRadius: 0.5, resolutionScale: 0.5,
            denoiseStrength: 0.5, technique: .gtao)

        let resting = try blocks(of: view.rest(frames: Self.settlingFrames))
        XCTAssertEqual(view.renderer.stats.rasterRenderWidth, Int(Self.viewSize.width))
        let moving = try blocks(of: view.move(frames: Self.settlingFrames, level: level))
        XCTAssertLessThan(view.renderer.stats.rasterRenderWidth, Int(Self.viewSize.width))

        let shaded = zip(resting, moving).filter { $0.0 < Self.openBrightness }
        XCTAssertFalse(shaded.isEmpty)
        return shaded.map { abs($0 - $1) }.reduce(0, +) / Float(shaded.count)
    }

    /// A floor lit by the sky alone, and a box on it behind the upper edge of the part that is compared.
    private func makeScene(cameraOffset: Float) -> Scene {
        let scene = Scene(environment: SceneEnvironment(background: .color(Vector3(0.5, 0.5, 0.5)),
                                                        ambientLight: .color(Vector3(0.8, 0.8, 0.8))))
        _ = scene.addCamera(position: Vector3(0, 15, 20 + cameraOffset), lookAt: Vector3(0, 0, cameraOffset), fov: 30)
        let material = BasicMaterial(color: Vector3(0.7, 0.7, 0.7))
        scene.addMesh(name: "Floor", mesh: Primitives.cube(size: 1), material: material,
                      position: Vector3(0, -0.05, 0), scale: Vector3(40, 0.1, 40))
        scene.addMesh(name: "Box", mesh: Primitives.cube(size: 1), material: material,
                      position: Vector3(0, 0.5, -0.5), scale: Vector3(12, 1, 1))
        return scene
    }

    /// Mean brightness of each block of `drawable`'s floor in front of the box, the box's own edge left out.
    private func blocks(of drawable: any CAMetalDrawable) throws -> [Float] {
        let texture = drawable.texture
        let bytesPerRow = texture.width * 4
        let pixels = try MovingView.pixels(of: drawable)

        let side = Self.blockSide
        var means: [Float] = []
        for top in stride(from: side * 2, to: texture.height - side * 2, by: side) {
            for left in stride(from: texture.width / 4, to: texture.width * 3 / 4, by: side) {
                var sum: Float = 0
                for y in top..<(top + side) {
                    for x in left..<(left + side) {
                        sum += Float(pixels[y * bytesPerRow + x * 4 + 1])
                    }
                }
                means.append(sum / Float(side * side))
            }
        }
        return means
    }
}

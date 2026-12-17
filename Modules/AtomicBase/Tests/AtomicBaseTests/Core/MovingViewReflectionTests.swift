import QuartzCore
import XCTest
@testable import AtomicBase

/// What a frame takes over from the last one, reflections and bounced light, where the resolution of a moving view has
/// changed in between (``MetalRenderer/adaptsRasterResolution``): starting over shows as a blink at each change.
@MainActor
final class MovingViewReflectionTests: XCTestCase {
    /// The drawable, pixels.
    private static let viewSize = CGSize(width: 640, height: 480)
    /// Frames the temporal accumulation has settled after.
    private static let settlingFrames = 40
    /// The steps of the resolution one after the other, down and up again.
    private static let levels = [1, 2, 3, 2, 1]

    /// A lacquered floor mirrors a glowing red cube. A frame without reflections shows the grey sky there instead.
    func testReflectionsStayAsTheResolutionOfAMovingViewChanges() throws {
        let view = try MovingView(scene: makeScene(), size: Self.viewSize)
        view.renderer.screenSpaceReflection = RendererScreenSpaceReflectionSettings(
            isEnabled: true, intensity: 1, maxRayDistance: 12, thickness: 0.5, maxRoughness: 0.3,
            replacesEnvironment: true)

        _ = try view.rest(frames: Self.settlingFrames)
        var before = try redness(of: view.move(frames: Self.settlingFrames, level: 0))
        for level in Self.levels {
            let after = try redness(of: view.move(frames: 1, level: level))
            XCTAssertEqual(after, before, accuracy: before * 0.1)
            before = try redness(of: view.move(frames: Self.settlingFrames, level: level))
        }
    }

    /// The cube's light on a matt floor. Starting over leaves the noise of one frame's rays.
    func testBouncedLightStaysSmoothAsTheResolutionOfAMovingViewChanges() throws {
        let view = try MovingView(scene: makeScene(lacquer: 0), size: Self.viewSize)
        view.renderer.globalIllumination.screenSpaceGI = RendererScreenSpaceGISettings(isEnabled: true)

        _ = try view.rest(frames: Self.settlingFrames)
        for level in Self.levels {
            _ = try view.move(frames: 1, level: level)
            let first = try grainOfBouncedLight(in: view)
            _ = try view.move(frames: Self.settlingFrames, level: level)
            let settled = try grainOfBouncedLight(in: view)
            XCTAssertLessThan(first, settled * 1.5)
        }
    }

    private func makeScene(lacquer: Float = 1) -> Scene {
        let scene = Scene(environment: SceneEnvironment(
            background: .color(Vector3(0.1, 0.1, 0.1), colorEncoding: .linear),
            ambientLight: .color(Vector3(0.1, 0.1, 0.1))))
        scene.addMesh(name: "Floor", mesh: Primitives.plane(width: 20, depth: 20),
                      material: BasicMaterial(color: Vector3(0.3, 0.3, 0.3), roughness: 0.9, clearcoat: lacquer,
                                              clearcoatRoughness: 0.05))
        scene.addMesh(name: "Cube", mesh: Primitives.cube(size: 1.6),
                      material: BasicMaterial(color: Vector3(1, 0, 0), isEmissive: true, lightingEnabled: false),
                      position: Vector3(0, 0.85, -2))
        _ = scene.addCamera(position: Vector3(0, 1.4, 4), lookAt: Vector3(0, 0.4, -2), fov: 50)
        return scene
    }

    /// The mean red over green of the floor just before the cube, where its mirror image lies.
    private func redness(of drawable: any CAMetalDrawable) throws -> Float {
        let (width, height) = (drawable.texture.width, drawable.texture.height)
        let pixels = try MovingView.pixels(of: drawable)
        var sum = 0
        var count = 0
        for y in (height * 62 / 100)..<(height * 74 / 100) {
            for x in (width * 45 / 100)..<(width * 55 / 100) {
                let i = (y * width + x) * 4
                sum += Int(pixels[i + 2]) - Int(pixels[i + 1])
                count += 1
            }
        }
        return Float(sum) / Float(count)
    }

    /// How far the red of the light bounced to a pixel of the floor before the cube lies from that to its neighbours,
    /// as a share of it.
    private func grainOfBouncedLight(in view: MovingView) throws -> Float {
        let texture = try XCTUnwrap(view.renderer.screenSpaceGIInjectionTextureForTesting())
        let (width, height) = (texture.width, texture.height)
        let values: [Float16] = try MovingView.values(of: texture, bytesPerPixel: 8)
        func red(_ x: Int, _ y: Int) -> Float { Float(values[(y * width + x) * 4]) }

        var grain: Float = 0
        var light: Float = 0
        for y in (height * 66 / 100)..<(height * 90 / 100) {
            for x in (width * 30 / 100)..<(width * 70 / 100) {
                grain += abs(red(x, y) - (red(x - 4, y) + red(x + 4, y) + red(x, y - 4) + red(x, y + 4)) / 4)
                light += red(x, y)
            }
        }
        return grain / light
    }
}

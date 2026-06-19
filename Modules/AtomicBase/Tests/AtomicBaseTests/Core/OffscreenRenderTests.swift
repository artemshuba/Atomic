import MetalKit
import XCTest
@testable import AtomicBase

@MainActor
final class OffscreenRenderTests: XCTestCase {
    private func makeRenderer() throws -> MetalRenderer {
        let renderer = try MetalRenderer()
        // Build the offscreen pipelines without a window; renderImage does not
        // require an attached view, so no MTKView is needed.
        return renderer
    }

    func testRendersImageAtRequestedSizeWithKnownPixels() throws {
        let renderer = try makeRenderer()

        let scene = Scene(environment: SceneEnvironment(
            background: .color(Vector3(0, 0, 0), colorEncoding: .linear)
        ))
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 4), lookAt: Vector3(0, 0, 0), fov: 60)
        // Unlit emissive red cube centered in front of the camera.
        scene.addMesh(
            name: "Cube",
            mesh: Primitives.cube(size: 1.4),
            material: BasicMaterial(color: Vector3(1, 0, 0), isEmissive: true, lightingEnabled: false)
        )

        let image = try XCTUnwrap(renderer.renderImage(
            scene: scene,
            camera: cameraNode,
            size: CGSize(width: 64, height: 64),
            supersampleFactor: 2
        ))

        XCTAssertEqual(image.width, 64)
        XCTAssertEqual(image.height, 64)
        XCTAssertEqual(image.rgba8Pixels.count, 64 * 64 * 4)

        // Center pixel sits on the cube: strong red, little green/blue.
        let center = pixel(in: image, x: 32, y: 32)
        XCTAssertGreaterThan(center.r, 180)
        XCTAssertLessThan(center.g, 60)
        XCTAssertLessThan(center.b, 60)

        // Corner pixel is the black background.
        let corner = pixel(in: image, x: 2, y: 2)
        XCTAssertLessThan(corner.r, 30)
        XCTAssertLessThan(corner.g, 30)
        XCTAssertLessThan(corner.b, 30)
    }

    func testImageOrientationIsNotFlippedOrMirrored() throws {
        let renderer = try makeRenderer()

        let scene = Scene(environment: SceneEnvironment(
            background: .color(Vector3(0, 0, 0), colorEncoding: .linear)
        ))
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 5), lookAt: Vector3(0, 0, 0), fov: 60)
        // Place a small bright cube up and to the right of the world origin.
        scene.addMesh(
            name: "Marker",
            mesh: Primitives.cube(size: 0.6),
            material: BasicMaterial(color: Vector3(1, 1, 1), isEmissive: true, lightingEnabled: false),
            position: Vector3(1.4, 1.0, 0)
        )

        let image = try XCTUnwrap(renderer.renderImage(
            scene: scene,
            camera: cameraNode,
            size: CGSize(width: 80, height: 80),
            supersampleFactor: 1
        ))

        // The marker is up-right in the world, so its bright pixels must fall in
        // the top-right quadrant of the image (row 0 = top). A vertical flip or
        // horizontal mirror would move the bright region to another quadrant.
        let topRight = quadrantBrightness(image, xRange: 40..<80, yRange: 0..<40)
        let topLeft = quadrantBrightness(image, xRange: 0..<40, yRange: 0..<40)
        let bottomRight = quadrantBrightness(image, xRange: 40..<80, yRange: 40..<80)
        let bottomLeft = quadrantBrightness(image, xRange: 0..<40, yRange: 40..<80)

        XCTAssertGreaterThan(topRight, topLeft)
        XCTAssertGreaterThan(topRight, bottomRight)
        XCTAssertGreaterThan(topRight, bottomLeft)
    }

    func testRealisticPreviewModeRendersStillImageThroughPreviewPath() throws {
        let renderer = try makeRenderer()
        renderer.renderMode = .realisticPreview
        renderer.realisticPreviewBackend = .cpuBVH

        let scene = Scene(environment: SceneEnvironment(
            background: .color(Vector3(0, 0, 0), colorEncoding: .linear)
        ))
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 4), lookAt: Vector3(0, 0, 0), fov: 60)
        scene.addMesh(
            name: "Realistic Still Cube",
            mesh: Primitives.cube(size: 1.4),
            material: BasicMaterial(color: Vector3(1, 0, 0), isEmissive: true, lightingEnabled: false)
        )

        let image = try XCTUnwrap(renderer.renderImage(
            scene: scene,
            camera: cameraNode,
            size: CGSize(width: 64, height: 64),
            supersampleFactor: 2
        ))

        XCTAssertEqual(image.width, 64)
        XCTAssertEqual(image.height, 64)

        let center = pixel(in: image, x: 32, y: 32)
        XCTAssertGreaterThan(center.r, 180)
        XCTAssertLessThan(center.g, 60)
        XCTAssertLessThan(center.b, 60)
    }

    func testPortalBackdropMaterialRendersStableFallbackInRasterPath() throws {
        let renderer = try makeRenderer()

        let scene = Scene(environment: SceneEnvironment(
            background: .color(Vector3(0, 0, 0), colorEncoding: .linear)
        ))
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 4), lookAt: Vector3(0, 0, 0), fov: 60)
        scene.addMesh(
            name: "Backdrop",
            mesh: Primitives.quad(size: 2),
            material: PortalBackdropMaterial(
                layers: [],
                fallbackColor: Vector3(0.05, 0.2, 1.0),
                colorEncoding: .linear
            )
        )

        let image = try XCTUnwrap(renderer.renderImage(
            scene: scene,
            camera: cameraNode,
            size: CGSize(width: 64, height: 64),
            supersampleFactor: 1
        ))

        let center = pixel(in: image, x: 32, y: 32)
        XCTAssertGreaterThan(center.b, center.r)
        XCTAssertGreaterThan(center.b, center.g)
        XCTAssertGreaterThan(center.b, 120)
    }

    private func quadrantBrightness(_ image: RenderedImage, xRange: Range<Int>, yRange: Range<Int>) -> Int {
        var total = 0
        for y in yRange {
            for x in xRange {
                total += brightness(of: pixel(in: image, x: x, y: y))
            }
        }
        return total
    }

    func testSupersampleReducesEdgeAliasing() throws {
        let renderer = try makeRenderer()

        func renderMarker(supersample: Int) throws -> RenderedImage {
            let scene = Scene(environment: SceneEnvironment(
                background: .color(Vector3(0, 0, 0), colorEncoding: .linear)
            ))
            let cameraNode = scene.addCamera(position: Vector3(0, 0, 4), lookAt: Vector3(0, 0, 0), fov: 60)
            // A rotated cube produces diagonal silhouette edges that alias badly at 1x.
            scene.addMesh(
                name: "Rotated",
                mesh: Primitives.cube(size: 1.6),
                material: BasicMaterial(color: Vector3(1, 1, 1), isEmissive: true, lightingEnabled: false),
                rotation: Vector3(0, 0, 0.5)
            )
            return try XCTUnwrap(renderer.renderImage(
                scene: scene,
                camera: cameraNode,
                size: CGSize(width: 96, height: 96),
                supersampleFactor: supersample
            ))
        }

        // Count intermediate (anti-aliased) pixels along edges: a supersampled
        // image has more partial-coverage gray pixels than a hard-aliased one.
        func intermediatePixelCount(_ image: RenderedImage) -> Int {
            var count = 0
            var index = 0
            while index + 3 < image.rgba8Pixels.count {
                let r = image.rgba8Pixels[index]
                if r > 30 && r < 225 {
                    count += 1
                }
                index += 4
            }
            return count
        }

        let aliased = try renderMarker(supersample: 1)
        let supersampled = try renderMarker(supersample: 4)

        XCTAssertGreaterThan(intermediatePixelCount(supersampled), intermediatePixelCount(aliased))
    }

    // MARK: - Helpers

    private func pixel(in image: RenderedImage, x: Int, y: Int) -> (r: UInt8, g: UInt8, b: UInt8, a: UInt8) {
        let index = (y * image.width + x) * 4
        return (
            image.rgba8Pixels[index],
            image.rgba8Pixels[index + 1],
            image.rgba8Pixels[index + 2],
            image.rgba8Pixels[index + 3]
        )
    }

    private func brightness(of pixel: (r: UInt8, g: UInt8, b: UInt8, a: UInt8)) -> Int {
        Int(pixel.r) + Int(pixel.g) + Int(pixel.b)
    }
}

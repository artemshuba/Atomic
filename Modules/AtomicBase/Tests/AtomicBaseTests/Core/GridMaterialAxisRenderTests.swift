import CoreGraphics
import XCTest
@testable import AtomicBase

/// The material-shader procedural grid draws its X/Z axis highlights only at the world origin.
///
/// Regression: the axis terms in `apply_procedural_grid` (Shaders.metal) used the periodic
/// `grid_line_alpha` helper, which repeats at every multiple of `spacing` — so the red X / blue Z
/// axis tint covered every grid line instead of the two actual axes. The fix routes the axis terms
/// through the non-periodic `grid_axis_alpha`, matching the renderer's viewport overlay grid.
@MainActor
final class GridMaterialAxisRenderTests: XCTestCase {
    /// Renders a large grid-material ground plane top-down. The camera sits (almost) directly above
    /// the origin, so the world X = 0 line (blue Z axis) projects to the image's center column and
    /// the world Z = 0 line (red X axis) to the center row, while the neighboring grid lines at
    /// x/z = ±1, ±2 world units land ~22 px per unit away from center.
    private func renderTopDownGrid(dimension: Int) async throws -> RenderedImage {
        let scene = Scene(environment: SceneEnvironment(
            background: .color(Vector3(0, 0, 0), colorEncoding: .linear),
            ambientLight: .none))
        // Minor/major lines fully transparent: only the two axis highlights should produce color.
        let grid = MaterialGridSettings(
            spacing: 1,
            minorAlpha: 0,
            majorAlpha: 0,
            xAxisColor: Vector3(1, 0, 0),
            zAxisColor: Vector3(0, 0, 1),
            axisAlpha: 1,
            axisLineWidthPixels: 2,
            colorEncoding: .linear)
        let material = GridMaterial(
            color: Vector3(1, 1, 1),
            colorEncoding: .linear,
            grid: grid,
            lightingEnabled: false)
        scene.addMesh(name: "Ground", mesh: Primitives.plane(width: 40, depth: 40), material: material)

        // A tiny Z offset keeps the straight-down look-at away from the degenerate up-vector case;
        // it shifts the projected axes by well under a pixel at this height.
        let camera = scene.addCamera(position: Vector3(0, 10, 0.01), lookAt: Vector3(0, 0, 0), fov: 60)

        let renderer = try MetalRenderer()
        let __pt22 = await renderer.renderImage(
            scene: scene,
            camera: camera,
            size: CGSize(width: dimension, height: dimension),
            options: RenderImageOptions(supersampleFactor: 1, includesPostProcessing: false))
        return try XCTUnwrap(__pt22)
    }

    /// Pixel coordinates whose color is dominated by the given channel (0 = red, 2 = blue) — the
    /// strongly tinted core of an axis line over the white base surface.
    private func dominantPixels(in image: RenderedImage, channel: Int) -> [(x: Int, y: Int)] {
        var result: [(x: Int, y: Int)] = []
        let others = [0, 1, 2].filter { $0 != channel }
        for y in 0..<image.height {
            for x in 0..<image.width {
                let base = (y * image.width + x) * 4
                let value = Int(image.rgba8Pixels[base + channel])
                if others.allSatisfy({ value > Int(image.rgba8Pixels[base + $0]) + 60 }) {
                    result.append((x, y))
                }
            }
        }
        return result
    }

    /// Both axis highlights appear at the world origin and nowhere else: every red pixel hugs the
    /// image's center row (world Z = 0), every blue pixel hugs the center column (world X = 0). The
    /// grid lines one spacing away sit ~22 px from center, far outside the allowed band — with the
    /// periodic-axis bug every grid line is tinted and this fails.
    func testAxisHighlightsAppearOnlyAtWorldOrigin() async throws {
        let dimension = 256
        let image = try await renderTopDownGrid(dimension: dimension)
        let center = dimension / 2
        // Axis core (2 px line + AA edge) plus the sub-pixel camera offset stays well inside 6 px.
        let tolerance = 6

        let bluePixels = dominantPixels(in: image, channel: 2)
        XCTAssertFalse(bluePixels.isEmpty, "the blue Z-axis line at world x = 0 must be visible")
        for pixel in bluePixels {
            XCTAssertLessThanOrEqual(
                abs(pixel.x - center), tolerance,
                "blue Z-axis tint must only appear at the world origin column, found at x=\(pixel.x)")
        }

        let redPixels = dominantPixels(in: image, channel: 0)
        XCTAssertFalse(redPixels.isEmpty, "the red X-axis line at world z = 0 must be visible")
        for pixel in redPixels {
            XCTAssertLessThanOrEqual(
                abs(pixel.y - center), tolerance,
                "red X-axis tint must only appear at the world origin row, found at y=\(pixel.y)")
        }
    }
}

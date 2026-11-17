import CoreGraphics
import Foundation
import simd

/// A far stand-in for a model: crossed vertical cards that show the model as seen from around it.
///
/// Thousands of trees cost what their crowns' overlapping alpha-tested cards cost: every layer of
/// every card is rasterized and shaded wherever it covers a pixel, whether or not a nearer leaf hides
/// it (a fragment function that may discard keeps the GPU from removing hidden surfaces first). An
/// impostor has a few cards per model, so a distant forest costs a few layers instead of tens. Draw
/// it beyond the distance where the model's own detail no longer shows (for an instance set, a second
/// set with ``InstanceSetComponent/minimumDrawDistance`` where the model's sets stop drawing).
public struct Impostor {
    /// The cards, in the model's own space: `sides` vertical quads through its vertical axis, each
    /// covering the model's extent as seen from one side, both faces one-sided. Normals point up, so
    /// the cards light alike from every direction and on both faces.
    public let mesh: Mesh
    /// The cards' material: the model's albedo from each side in one atlas, alpha-tested where the
    /// model is not.
    public let material: TextureMaterial
}

/// One part of a model to render into an impostor.
public struct ImpostorPart {
    public var mesh: Mesh
    public var material: (any Material)?

    public init(mesh: Mesh, material: (any Material)?) {
        self.mesh = mesh
        self.material = material
    }
}

extension MetalRenderer {
    /// Renders a model (its `parts`, in one local space, y up) from `sides` horizontal directions into
    /// an impostor: one atlas tile of `resolution` pixels a side per direction, and a card for each.
    ///
    /// Each side is rendered as albedo (``RendererDebugViewMode/albedo``, so lighting comes from where
    /// the impostor is drawn) from far away through a narrow field of view, nearly orthographic, once
    /// over black and once over white: the difference between the two is the coverage, which becomes
    /// the cards' alpha test. Uses this renderer's offscreen path; render with a renderer that is not
    /// presenting (it changes the debug view mode for the duration). `nil` when the parts have no
    /// bounds or a render fails.
    @MainActor
    public func renderImpostor(of parts: [ImpostorPart], sides: Int = 2, resolution: Int = 128) async -> Impostor? {
        let sides = max(1, sides), resolution = max(8, resolution)
        var bounds: AxisAlignedBoundingBox?
        for part in parts {
            guard let partBounds = part.mesh.bounds else { continue }
            bounds = bounds.map { $0.union(partBounds) } ?? partBounds
        }
        guard let bounds else { return nil }
        let center = SIMD3<Float>((bounds.min.x + bounds.max.x) / 2, (bounds.min.y + bounds.max.y) / 2,
                                  (bounds.min.z + bounds.max.z) / 2)
        let halfWidth = max(bounds.max.x - bounds.min.x, bounds.max.z - bounds.min.z) * 0.5 * Float(2).squareRoot()
        let halfHeight = (bounds.max.y - bounds.min.y) * 0.5
        // One square tile per side, wide and tall enough for the model seen from any direction.
        let half = max(halfWidth, halfHeight, 0.01) * 1.02
        let distance = half * 400
        let fieldOfView = 2 * atan(half / distance) * 180 / .pi

        let previousMode = debugViewMode
        debugViewMode = .albedo
        defer { debugViewMode = previousMode }

        let atlasWidth = resolution * sides
        var color = [UInt8](repeating: 0, count: atlasWidth * resolution * 4)
        var coverage = [UInt8](repeating: 0, count: atlasWidth * resolution * 4)
        for side in 0..<sides {
            let angle = Float.pi * Float(side) / Float(sides)
            let toward = SIMD3<Float>(sin(angle), 0, cos(angle))
            var renders: [RenderedImage] = []
            for background in [Vector3(0, 0, 0), Vector3(1, 1, 1)] {
                let scene = Scene(environment: SceneEnvironment(background: .color(background, colorEncoding: .linear),
                                                                ambientLight: .color(Vector3(1, 1, 1))))
                for (index, part) in parts.enumerated() {
                    scene.addMesh(name: "Part \(index)", mesh: part.mesh, material: part.material, castsShadows: false)
                }
                let eye = center + toward * distance
                let camera = scene.addCamera(position: Vector3(eye.x, eye.y, eye.z),
                                             lookAt: Vector3(center.x, center.y, center.z),
                                             fov: fieldOfView, near: distance - half * 2, far: distance + half * 2)
                camera.getComponent(CameraComponent.self)?.fieldOfViewAxis = .vertical
                guard let image = await renderImage(
                    scene: scene, camera: camera, size: CGSize(width: resolution, height: resolution),
                    options: RenderImageOptions(includesPostProcessing: false)) else { return nil }
                renders.append(image)
            }
            let overBlack = renders[0].rgba8Pixels, overWhite = renders[1].rgba8Pixels
            var colorSum = SIMD3<Int>(0, 0, 0), covered = 0
            for y in 0..<resolution {
                for x in 0..<resolution {
                    let source = (y * resolution + x) * 4
                    let target = (y * atlasWidth + side * resolution + x) * 4
                    // white − black = 1 − alpha in every channel; average them.
                    var gap = 0
                    for channel in 0..<3 { gap += Int(overWhite[source + channel]) - Int(overBlack[source + channel]) }
                    let alpha = max(0, min(255, 255 - gap / 3))
                    for channel in 0..<3 {
                        let premultiplied = Int(overBlack[source + channel])
                        color[target + channel] = alpha > 0 ? UInt8(min(255, premultiplied * 255 / alpha)) : 0
                        // Coverage a little thicker than rendered: mip levels average it toward
                        // the background, which would thin a far impostor below its alpha test.
                        coverage[target + channel] = UInt8(min(255, alpha * 3 / 2))
                    }
                    if alpha > 127 {
                        colorSum &+= SIMD3(Int(color[target]), Int(color[target + 1]), Int(color[target + 2]))
                        covered += 1
                    }
                    color[target + 3] = 255
                    coverage[target + 3] = 255
                }
            }
            // Empty texels take the tile's mean colour, so filtering and mip levels do not darken the
            // model's edges toward black.
            if covered > 0 {
                let mean = colorSum / covered
                for y in 0..<resolution {
                    for x in 0..<resolution {
                        let target = (y * atlasWidth + side * resolution + x) * 4
                        guard coverage[target] < 128 else { continue }
                        color[target] = UInt8(mean.x); color[target + 1] = UInt8(mean.y); color[target + 2] = UInt8(mean.z)
                    }
                }
            }
        }

        // The cards: one vertical quad per side through the model's axis, facing that side.
        var vertices: [Vertex] = []
        var indices: [UInt32] = []
        for side in 0..<sides {
            let angle = Float.pi * Float(side) / Float(sides)
            // Across the view: the camera looked along −toward, so its right is (cos, 0, −sin).
            let across = SIMD3<Float>(cos(angle), 0, -sin(angle))
            let u0 = Float(side) / Float(sides), u1 = Float(side + 1) / Float(sides)
            let corners: [(SIMD3<Float>, SIMD2<Float>)] = [
                (center - across * half - SIMD3(0, half, 0), SIMD2(u0, 1)),
                (center + across * half - SIMD3(0, half, 0), SIMD2(u1, 1)),
                (center + across * half + SIMD3(0, half, 0), SIMD2(u1, 0)),
                (center - across * half + SIMD3(0, half, 0), SIMD2(u0, 0))
            ]
            let base = UInt32(vertices.count)
            for (position, uv) in corners {
                vertices.append(Vertex(position: Vector3(position.x, position.y, position.z), color: Vector3(1, 1, 1),
                                       normal: Vector3(0, 1, 0), uv: Vector2(uv.x, uv.y)))
            }
            // Both faces, each one-sided with the same up normal: a two-sided card would flip its
            // normal on the back face and light that side from below.
            indices += [base, base + 1, base + 2, base, base + 2, base + 3,
                        base, base + 2, base + 1, base, base + 3, base + 2]
        }
        let atlas = TextureReference(source: .generated(.rgba8Unorm(width: atlasWidth, height: resolution, bytes: color)),
                                     colorEncoding: .sRGB)
        let alpha = TextureReference(source: .generated(.rgba8Unorm(width: atlasWidth, height: resolution, bytes: coverage)),
                                     colorEncoding: .linear)
        let material = TextureMaterial(diffuse: atlas, opacityTexture: alpha, roughness: 0.9, opacityThreshold: 0.4,
                                       cullMode: .back)
        return Impostor(mesh: Mesh(vertices: vertices, indices: indices), material: material)
    }
}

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
    /// covering the model's extent as seen from one side.
    ///
    /// A normal-mapped impostor has both faces of each card one-sided, the front facing its side and
    /// the back the opposite way, with authored tangents, so the atlas's normals light the cards as the
    /// model is lit (the back shows the front's normals mirrored through the card). Without normals
    /// both faces point up, so the cards light alike from every direction.
    public let mesh: Mesh
    /// The cards' material: the model's albedo from each side in one atlas, alpha-tested where the
    /// model is not, and its normals in the cards' tangent space when the impostor is normal-mapped.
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
    /// the cards' alpha test. With `normalMapped`, each side is rendered once more as world normals
    /// (``RendererDebugViewMode/normals``), turned into the card's tangent space. Uses this renderer's
    /// offscreen path; render with a renderer that is not presenting (it changes the debug view mode
    /// for the duration). `nil` when the parts have no bounds or a render fails.
    @MainActor
    public func renderImpostor(
        of parts: [ImpostorPart], sides: Int = 2, resolution: Int = 128, normalMapped: Bool = true
    ) async -> Impostor? {
        guard let framing = ImpostorFraming(parts: parts) else { return nil }

        let sides = max(1, sides)
        let resolution = max(8, resolution)
        var atlas = ImpostorAtlas(sides: sides, resolution: resolution)
        let previousMode = debugViewMode
        defer { debugViewMode = previousMode }

        for side in 0..<sides {
            let view = ImpostorSide(index: side, of: sides)
            debugViewMode = .albedo
            guard let overBlack = await renderSide(parts, from: view, framing: framing, resolution: resolution,
                                                   background: Vector3(0, 0, 0)),
                  let overWhite = await renderSide(parts, from: view, framing: framing, resolution: resolution,
                                                   background: Vector3(1, 1, 1))
            else { return nil }

            atlas.fillAlbedo(side: side, overBlack: overBlack.rgba8Pixels, overWhite: overWhite.rgba8Pixels)
            guard normalMapped else { continue }

            debugViewMode = .normals
            guard let normals = await renderSide(parts, from: view, framing: framing, resolution: resolution,
                                                 background: Vector3(0, 0, 0))
            else { return nil }

            atlas.fillNormals(side: side, view: view, worldNormals: normals.rgba8Pixels)
        }

        let mesh = normalMapped
            ? ImpostorCards.normalMapped(sides: sides, framing: framing)
            : ImpostorCards.litFromAbove(sides: sides, framing: framing)
        return Impostor(mesh: mesh, material: atlas.material(normalMapped: normalMapped))
    }

    /// One side of the model, from far away along `view.toward`, over a plain `background`.
    @MainActor
    private func renderSide(
        _ parts: [ImpostorPart], from view: ImpostorSide, framing: ImpostorFraming, resolution: Int,
        background: Vector3
    ) async -> RenderedImage? {
        let scene = Scene(environment: SceneEnvironment(background: .color(background, colorEncoding: .linear),
                                                        ambientLight: .color(Vector3(1, 1, 1))))
        for (index, part) in parts.enumerated() {
            scene.addMesh(name: "Part \(index)", mesh: part.mesh, material: part.material, castsShadows: false)
        }

        let eye = framing.center + view.toward * framing.distance
        let camera = scene.addCamera(position: Vector3(eye.x, eye.y, eye.z),
                                     lookAt: Vector3(framing.center.x, framing.center.y, framing.center.z),
                                     fov: framing.fieldOfViewDegrees, near: framing.distance - framing.half * 2,
                                     far: framing.distance + framing.half * 2)
        camera.getComponent(CameraComponent.self)?.fieldOfViewAxis = .vertical
        return await renderImage(scene: scene, camera: camera, size: CGSize(width: resolution, height: resolution),
                                 options: RenderImageOptions(includesPostProcessing: false))
    }
}

/// Where the impostor's camera stands: a square tile around the model, wide and tall enough for it
/// seen from any horizontal direction, looked at from far away.
private struct ImpostorFraming {
    /// Margin around the model, so its silhouette does not touch the tile's edge.
    private static let margin: Float = 1.02
    /// Camera distance in tile half-sizes: far enough that the view is nearly orthographic.
    private static let distanceInHalves: Float = 400

    let center: SIMD3<Float>
    /// Half the tile's side, in model units.
    let half: Float
    let distance: Float

    var fieldOfViewDegrees: Float {
        2 * atan(half / distance) * 180 / .pi
    }

    init?(parts: [ImpostorPart]) {
        var bounds: AxisAlignedBoundingBox?
        for part in parts {
            guard let partBounds = part.mesh.bounds else { continue }
            bounds = bounds.map { $0.union(partBounds) } ?? partBounds
        }
        guard let bounds else { return nil }

        center = SIMD3((bounds.min.x + bounds.max.x) / 2, (bounds.min.y + bounds.max.y) / 2,
                       (bounds.min.z + bounds.max.z) / 2)
        let halfWidth = max(bounds.max.x - bounds.min.x, bounds.max.z - bounds.min.z) * 0.5 * Float(2).squareRoot()
        let halfHeight = (bounds.max.y - bounds.min.y) * 0.5
        half = max(halfWidth, halfHeight, 0.01) * Self.margin
        distance = half * Self.distanceInHalves
    }
}

/// One of the horizontal directions the model is seen from, and its card's frame.
private struct ImpostorSide {
    /// From the model toward the camera.
    let toward: SIMD3<Float>
    /// Across the view, the camera's right: the card's +u.
    let across: SIMD3<Float>
    /// The atlas's u range for this side.
    let u: ClosedRange<Float>

    init(index: Int, of sides: Int) {
        let angle = Float.pi * Float(index) / Float(sides)
        toward = SIMD3(sin(angle), 0, cos(angle))
        across = SIMD3(cos(angle), 0, -sin(angle))
        u = (Float(index) / Float(sides))...(Float(index + 1) / Float(sides))
    }
}

/// The impostor's atlas being filled: albedo, coverage and tangent-space normals, one tile per side.
private struct ImpostorAtlas {
    /// The coverage that counts as the model when averaging its colour and reading its normals.
    private static let coveredAlpha = 127
    /// A tangent-space normal facing straight out of the card, for texels the model does not cover.
    private static let flatNormal: [UInt8] = [128, 128, 255, 255]
    /// The cards' alpha test, and how much coverage is thickened before it so mip levels, which
    /// average coverage toward the background, do not thin a far impostor below the test.
    private static let opacityThreshold: Float = 0.4
    private static let coverageThickening = 3.0 / 2.0
    private static let roughness: Float = 0.9

    private let resolution: Int
    private let width: Int
    private var color: [UInt8]
    private var coverage: [UInt8]
    private var normals: [UInt8]

    init(sides: Int, resolution: Int) {
        self.resolution = resolution
        width = resolution * sides
        color = [UInt8](repeating: 0, count: width * resolution * 4)
        coverage = [UInt8](repeating: 0, count: width * resolution * 4)
        normals = Array([[UInt8]](repeating: Self.flatNormal, count: width * resolution).joined())
    }

    /// The side's albedo and coverage from its renders over black and over white. Empty texels take the
    /// tile's mean colour, so filtering and mip levels do not darken the model's edges toward black.
    mutating func fillAlbedo(side: Int, overBlack: [UInt8], overWhite: [UInt8]) {
        var colorSum = SIMD3<Int>(0, 0, 0)
        var covered = 0

        for y in 0..<resolution {
            for x in 0..<resolution {
                let source = (y * resolution + x) * 4
                let target = (y * width + side * resolution + x) * 4
                // white − black = 1 − alpha in every channel; average them.
                var gap = 0
                for channel in 0..<3 { gap += Int(overWhite[source + channel]) - Int(overBlack[source + channel]) }
                let alpha = max(0, min(255, 255 - gap / 3))

                for channel in 0..<3 {
                    let premultiplied = Int(overBlack[source + channel])
                    color[target + channel] = alpha > 0 ? UInt8(min(255, premultiplied * 255 / alpha)) : 0
                    coverage[target + channel] = UInt8(min(255.0, Double(alpha) * Self.coverageThickening))
                }
                if alpha > Self.coveredAlpha {
                    colorSum &+= SIMD3(Int(color[target]), Int(color[target + 1]), Int(color[target + 2]))
                    covered += 1
                }
                color[target + 3] = 255
                coverage[target + 3] = 255
            }
        }
        guard covered > 0 else { return }

        let mean = colorSum / covered
        for y in 0..<resolution {
            for x in 0..<resolution {
                let target = (y * width + side * resolution + x) * 4
                guard coverage[target] <= Self.coveredAlpha else { continue }

                color[target] = UInt8(mean.x)
                color[target + 1] = UInt8(mean.y)
                color[target + 2] = UInt8(mean.z)
            }
        }
    }

    /// The side's world normals (the normals view's `N × 0.5 + 0.5`, stored sRGB-encoded) in the card's
    /// tangent space: x along `across`, y down the card (+v), z toward the camera. Texels the model does
    /// not cover keep a flat normal.
    mutating func fillNormals(side: Int, view: ImpostorSide, worldNormals: [UInt8]) {
        let down = SIMD3<Float>(0, -1, 0)

        for y in 0..<resolution {
            for x in 0..<resolution {
                let source = (y * resolution + x) * 4
                let target = (y * width + side * resolution + x) * 4
                guard Int(coverage[target]) > Self.coveredAlpha else { continue }

                let encoded = SIMD3<Float>((0..<3).map {
                    ColorEncoding.sRGB.decodeToLinear(Float(worldNormals[source + $0]) / 255)
                })
                let world = encoded * 2 - 1
                guard simd_length(world) > 0.5 else { continue }

                let normal = simd_normalize(world)
                let local = SIMD3(simd_dot(normal, view.across), simd_dot(normal, down), simd_dot(normal, view.toward))
                for channel in 0..<3 {
                    normals[target + channel] = UInt8(max(0, min(255, ((local[channel] * 0.5 + 0.5) * 255).rounded())))
                }
            }
        }
    }

    func material(normalMapped: Bool) -> TextureMaterial {
        let albedo = TextureReference(
            source: .generated(.rgba8Unorm(width: width, height: resolution, bytes: color)), colorEncoding: .sRGB)
        let alpha = TextureReference(
            source: .generated(.rgba8Unorm(width: width, height: resolution, bytes: coverage)), colorEncoding: .linear)
        let normal = normalMapped
            ? TextureReference(
                source: .generated(.rgba8Unorm(width: width, height: resolution, bytes: normals)),
                colorEncoding: .linear)
            : nil
        return TextureMaterial(diffuse: albedo, normal: normal, opacityTexture: alpha, roughness: Self.roughness,
                               opacityThreshold: Self.opacityThreshold, cullMode: .back)
    }
}

/// The impostor's cards: one vertical quad per side through the model's axis, facing that side.
private enum ImpostorCards {
    /// Both faces share the card's corners, each one-sided with the same up normal: a two-sided card
    /// would flip its normal on the back face and light that side from below.
    static func litFromAbove(sides: Int, framing: ImpostorFraming) -> Mesh {
        var vertices: [Vertex] = []
        var indices: [UInt32] = []

        for side in 0..<sides {
            let view = ImpostorSide(index: side, of: sides)
            let base = UInt32(vertices.count)
            vertices += corners(of: view, framing: framing).map { position, uv in
                Vertex(position: position, color: Vector3(1, 1, 1), normal: Vector3(0, 1, 0), uv: uv)
            }
            indices += front(base) + back(base)
        }

        return Mesh(vertices: vertices, indices: indices)
    }

    /// Each face has its own corners: the front's normal faces its side, the back's the opposite way,
    /// and both carry the card's tangent (along `across`) with the bitangent down the card, so the
    /// back face reads the front's normals mirrored through the card.
    static func normalMapped(sides: Int, framing: ImpostorFraming) -> Mesh {
        var vertices: [Vertex] = []
        var indices: [UInt32] = []

        for side in 0..<sides {
            let view = ImpostorSide(index: side, of: sides)
            let tangent = Vector3(view.across.x, view.across.y, view.across.z)
            // cross(toward, across) is up, and +v runs down the card: −1 on the front, +1 on the back.
            for (facing, sign) in [(view.toward, Float(-1)), (-view.toward, Float(1))] {
                let base = UInt32(vertices.count)
                vertices += corners(of: view, framing: framing).map { position, uv in
                    Vertex(position: position, color: Vector3(1, 1, 1), normal: Vector3(facing.x, facing.y, facing.z),
                           uv: uv, tangent: VertexTangent(tangent, bitangentSign: sign))
                }
                indices += sign < 0 ? front(base) : back(base)
            }
        }

        return Mesh(vertices: vertices, indices: indices)
    }

    /// Bottom-left, bottom-right, top-right, top-left as seen from the side, with the atlas's v down.
    private static func corners(of view: ImpostorSide, framing: ImpostorFraming) -> [(Vector3, Vector2)] {
        let across = view.across * framing.half
        let up = SIMD3<Float>(0, framing.half, 0)
        let points: [(SIMD3<Float>, SIMD2<Float>)] = [
            (framing.center - across - up, SIMD2(view.u.lowerBound, 1)),
            (framing.center + across - up, SIMD2(view.u.upperBound, 1)),
            (framing.center + across + up, SIMD2(view.u.upperBound, 0)),
            (framing.center - across + up, SIMD2(view.u.lowerBound, 0)),
        ]
        return points.map { (Vector3($0.0.x, $0.0.y, $0.0.z), Vector2($0.1.x, $0.1.y)) }
    }

    /// The face toward the side, counter-clockwise as seen from it.
    private static func front(_ base: UInt32) -> [UInt32] {
        [base, base + 1, base + 2, base, base + 2, base + 3]
    }

    /// The face away from the side.
    private static func back(_ base: UInt32) -> [UInt32] {
        [base, base + 2, base + 1, base, base + 3, base + 2]
    }
}

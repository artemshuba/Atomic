import Foundation

/// The positive axes of Atomic's Y-up authoring space. Distances are metres.
public enum AssetAxis: Int, Sendable, CaseIterable {
    case x, y, z
}

/// Keeps each expression as one layout item, even when its body contains several recipe nodes.
/// Loops and conditionals contribute their individual expressions in source order.
@resultBuilder
public enum AssetLayoutBuilder {
    public static func buildExpression<A: Asset>(_ asset: A) -> [AssetGroup] { [.init(nodes: asset.assetNodes())] }
    public static func buildBlock(_ items: [AssetGroup]...) -> [AssetGroup] { items.flatMap { $0 } }
    public static func buildOptional(_ items: [AssetGroup]?) -> [AssetGroup] { items ?? [] }
    public static func buildEither(first: [AssetGroup]) -> [AssetGroup] { first }
    public static func buildEither(second: [AssetGroup]) -> [AssetGroup] { second }
    public static func buildArray(_ items: [[AssetGroup]]) -> [AssetGroup] { items.flatMap { $0 } }
    public static func buildLimitedAvailability(_ items: [AssetGroup]) -> [AssetGroup] { items }
}

/// Measures and arranges components along an axis, then centres the assembled extent on that axis.
/// Spacing is the gap between successive bounds in metres; negative values permit overlap.
/// Perpendicular offsets are preserved. Empty components occupy no space and add no gap.
///
/// Measurement uses Box/Cylinder/Disk geometry with composed transforms, including custom assets
/// made from those primitives. Unsupported or invalid geometry reports an error when the recipe is
/// evaluated or encoded. It never silently receives a zero-size layout slot.
/// - Performance: Evaluates and measures content during authoring, not on the renderer's frame path.
public struct AssetStack: Asset {
    private let content: AssetGroup

    public init(along axis: AssetAxis, spacing: Float = 0,
                @AssetLayoutBuilder content: () -> [AssetGroup]) {
        do {
            guard spacing.isFinite else { throw AssetPreviewError.invalid("Stack spacing must be finite") }
            let items = content()
            var nodes: [AssetNode] = []
            var cursor: Float = 0
            var extent: ClosedRange<Float>?
            for item in items {
                guard let bounds = try AssetMeasurement.bounds(of: item.nodes) else {
                    nodes += item.nodes
                    continue
                }
                let offset = cursor - bounds.minimum[axis.rawValue]
                var position = SIMD3<Float>.zero
                position[axis.rawValue] = offset
                nodes.append(AssetNode(position: [position.x, position.y, position.z], children: item.nodes))
                let end = cursor + bounds.maximum[axis.rawValue] - bounds.minimum[axis.rawValue]
                guard offset.isFinite, end.isFinite else {
                    throw AssetPreviewError.invalid("Stack placement overflowed")
                }
                extent = min(extent?.lowerBound ?? cursor, cursor)...max(extent?.upperBound ?? end, end)
                cursor = end + spacing
            }
            if let extent {
                var position = SIMD3<Float>.zero
                position[axis.rawValue] = -(extent.lowerBound / 2 + extent.upperBound / 2)
                self.content = AssetGroup(nodes: [AssetNode(position: [position.x, position.y, position.z], children: nodes)])
            } else {
                self.content = AssetGroup(nodes: nodes)
            }
        } catch {
            self.content = .failure(String(describing: error))
        }
    }

    public var body: AssetGroup { content }
}

public extension Asset {
    /// Translates the measured bottom to Y = 0, preserving X/Z placement. Empty content is unchanged.
    /// Has the same measurement support and error behavior as `AssetStack`.
    func grounded() -> AssetGroup {
        let nodes = assetNodes()
        do {
            guard let bounds = try AssetMeasurement.bounds(of: nodes) else { return .init(nodes: nodes) }
            return AssetGroup(nodes: nodes).offset(y: -bounds.minimum.y)
        } catch {
            return .failure(String(describing: error))
        }
    }
}

extension AssetGroup {
    static func failure(_ message: String) -> Self {
        var node = AssetNode()
        node.authoringError = message
        return .init(nodes: [node])
    }
}

/// Authoring-only measurement mirrors the native primitives' vertex positions. Applying the entire
/// transform before reducing bounds avoids AABB inflation from nested/inverse rotations.
enum AssetMeasurement {
    struct Bounds {
        var minimum: SIMD3<Float>
        var maximum: SIMD3<Float>
    }

    private struct Transform {
        var x = SIMD3<Float>(1, 0, 0)
        var y = SIMD3<Float>(0, 1, 0)
        var z = SIMD3<Float>(0, 0, 1)
        var position = SIMD3<Float>.zero
        func direction(_ v: SIMD3<Float>) -> SIMD3<Float> { x * v.x + y * v.y + z * v.z }
        func point(_ v: SIMD3<Float>) -> SIMD3<Float> { position + direction(v) }
        func appending(_ node: AssetNode) throws -> Self {
            func vector(_ values: [Float]?) throws -> SIMD3<Float> {
                guard let values else { return .zero }
                guard values.count == 3, values.allSatisfy(\.isFinite) else {
                    throw AssetPreviewError.invalid("Layout requires finite three-component transforms")
                }
                return SIMD3(values[0], values[1], values[2])
            }
            let r = try vector(node.rotation)
            let cx = cos(r.x), sx = sin(r.x), cy = cos(r.y), sy = sin(r.y), cz = cos(r.z), sz = sin(r.z)
            return Self(
                x: direction(SIMD3(cz * cy, sz * cy, -sy)),
                y: direction(SIMD3(cz * sy * sx - sz * cx, sz * sy * sx + cz * cx, cy * sx)),
                z: direction(SIMD3(cz * sy * cx + sz * sx, sz * sy * cx - cz * sx, cy * cx)),
                position: point(try vector(node.position)))
        }
    }

    static func bounds(of nodes: [AssetNode]) throws -> Bounds? {
        var bounds: Bounds?
        func include(_ point: SIMD3<Float>) throws {
            guard point.x.isFinite, point.y.isFinite, point.z.isFinite else {
                throw AssetPreviewError.invalid("Layout bounds overflowed")
            }
            if var existing = bounds {
                for axis in 0..<3 {
                    existing.minimum[axis] = min(existing.minimum[axis], point[axis])
                    existing.maximum[axis] = max(existing.maximum[axis], point[axis])
                }
                bounds = existing
            } else { bounds = Bounds(minimum: point, maximum: point) }
        }
        func visit(_ node: AssetNode, parent: Transform) throws {
            if let error = node.authoringError { throw AssetPreviewError.invalid(error) }
            let transform = try parent.appending(node)
            if let source = node.procedural {
                func positive(_ name: String) throws -> Float {
                    guard let value = source.parameters[name], value.isFinite, value > 0 else {
                        throw AssetPreviewError.invalid("Layout requires positive finite \(source.type).\(name)")
                    }
                    // Native procedural-part size fields clamp to this range.
                    return min(1000, max(0.001, value))
                }
                switch source.type {
                case "box":
                    let half = try SIMD3(positive("width"), positive("height"), positive("depth")) / 2
                    for x: Float in [-1, 1] {
                        for y: Float in [-1, 1] {
                            for z: Float in [-1, 1] { try include(transform.point(half * SIMD3(x, y, z))) }
                        }
                    }
                case "cylinder", "disk":
                    let radius = try positive("radius")
                    let halfHeight = source.type == "disk" ? 0 : try positive("height") / 2
                    let rawSegments = source.parameters["segments"] ?? 24
                    guard rawSegments.isFinite else { throw AssetPreviewError.invalid("Layout requires finite segments") }
                    let segments = Int(min(256, max(3, rawSegments)).rounded())
                    let ringCount = segments + (source.type == "cylinder" ? 1 : 0)
                    for index in 0..<ringCount {
                        let angle = Float(index) / Float(segments) * 2 * .pi
                        for y in [-halfHeight, halfHeight] {
                            try include(transform.point(SIMD3(radius * cos(angle), y, radius * sin(angle))))
                        }
                    }
                default:
                    throw AssetPreviewError.invalid("Layout does not support primitive '\(source.type)'")
                }
            }
            for child in node.children ?? [] { try visit(child, parent: transform) }
        }
        for node in nodes { try visit(node, parent: Transform()) }
        return bounds
    }
}

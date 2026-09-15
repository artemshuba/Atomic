import Foundation

/// The built-in parametric-part vocabulary: one registered generator per shape, each carrying the
/// schema an editor renders.
///
/// The palette is deliberately small. Every part here earns its place by being a shape that cannot be
/// reached by scaling another one, and the growth rule is the one the research settled on: **add a
/// part only when a concrete asset demands it**. Meaning lives in ``ProceduralPartPreset`` above these
/// types — "beam", "plank" and "panel" are all a ``Primitives/box(width:height:depth:color:)`` — so
/// the engine vocabulary stays strictly geometric while the palette still reads in domain terms.
public enum ProceduralPartLibrary {
    /// One built-in part: what an editor shows, and what builds the geometry.
    private struct Part: Sendable {
        let schema: ProceduralPartSchema
        let build: @Sendable (ProceduralPartPayload) throws -> Mesh
    }

    /// Every built-in part generator, in palette order.
    @MainActor
    public static func makeGenerators() -> [any ProceduralMeshGenerator] {
        parts.map { part in
            ProceduralPartMeshGenerator(schema: part.schema, build: part.build)
        }
    }

    /// Schemas of the built-in parts, in palette order.
    public static var schemas: [ProceduralPartSchema] { parts.map(\.schema) }

    /// The built-in schema for `type`, if this library declares one.
    public static func schema(for type: String) -> ProceduralPartSchema? {
        parts.first { $0.schema.type == type }?.schema
    }

    /// Builds a built-in part's mesh without a registry, or returns `nil` for a type this library
    /// does not declare.
    ///
    /// Exists because scene loading has two paths: the main-actor registry path, and the nonisolated
    /// value-first path that materializes a document without touching actor-isolated state. Both must
    /// produce the same geometry for the same payload, so both call this one function — a second
    /// implementation for the fast path is exactly how the two would drift.
    public static func makeMesh(from source: ProceduralMeshSource) throws -> Mesh? {
        guard let part = parts.first(where: { $0.schema.type == source.type }) else { return nil }
        return try part.build(ProceduralPartPayload(source: source, schema: part.schema))
    }

    private static let parts: [Part] = [
        box(), cylinder(), disk(), cone(), wedge(), sphere(),
        torusArc(), lathe(), extrude(), sweep(),
        plane(), catenarySheet()
    ]

    /// Named starting payloads over the part types, for the Add menu's second layer.
    public static let presets: [ProceduralPartPreset] = [
        ProceduralPartPreset(
            id: "beam",
            title: "Beam",
            type: "box",
            category: "Structure",
            payload: ["width": .number(4), "height": .number(0.2), "depth": .number(0.2)],
            summary: "A long square-section member."
        ),
        ProceduralPartPreset(
            id: "plank",
            title: "Plank",
            type: "box",
            category: "Structure",
            payload: ["width": .number(2), "height": .number(0.04), "depth": .number(0.25)],
            summary: "A thin flat board."
        ),
        ProceduralPartPreset(
            id: "panel",
            title: "Panel",
            type: "box",
            category: "Structure",
            payload: ["width": .number(1), "height": .number(1), "depth": .number(0.05)],
            summary: "A square sheet with thickness."
        ),
        ProceduralPartPreset(
            id: "pole",
            title: "Pole",
            type: "cylinder",
            category: "Structure",
            payload: ["radius": .number(0.05), "height": .number(3), "segments": .number(16)],
            summary: "A slender upright round post."
        ),
        ProceduralPartPreset(
            id: "arch",
            title: "Arch",
            type: "extrude",
            category: "Structure",
            payload: [
                "profile": pointsValue(archProfile(width: 2, springLine: 1, thickness: 0.25, segments: 12)),
                "depth": .number(0.3)
            ],
            summary: "A round-headed opening surround."
        ),
        ProceduralPartPreset(
            id: "rope",
            title: "Rope",
            type: "catenarySheet",
            category: "Structure",
            payload: [
                "width": .number(2),
                "depth": .number(0.03),
                "sag": .number(0.4),
                "tension": .number(2.5),
                "segments": .number(32)
            ],
            summary: "A slack strap hanging between two points."
        )
    ]

    /// The preset with `id`, if the built-in library declares one.
    public static func preset(id: String) -> ProceduralPartPreset? {
        presets.first { $0.id == id }
    }

    // MARK: - Parts

    private static func box() -> Part {
        Part(
            schema: ProceduralPartSchema(
                type: "box",
                title: "Box",
                category: "Solids",
                summary: "A rectangular block — the beam, plank and panel of every kit.",
                fields: [
                    size("width", title: "Width", default: 1),
                    size("height", title: "Height", default: 1),
                    size("depth", title: "Depth", default: 1)
                ]
            )
        ) { payload in
            Primitives.box(
                width: payload.float("width"),
                height: payload.float("height"),
                depth: payload.float("depth")
            )
        }
    }

    private static func cylinder() -> Part {
        Part(
            schema: ProceduralPartSchema(
                type: "cylinder",
                title: "Cylinder",
                category: "Solids",
                summary: "A round post, column shaft, pipe or peg.",
                fields: [
                    size("radius", title: "Radius", default: 0.5),
                    size("height", title: "Height", default: 1),
                    count("segments", title: "Sides", default: 24, minimum: 3, maximum: 256),
                    ProceduralPartField(key: "capped", title: "Capped", kind: .boolean(default: true),
                                        help: "Close the ends. An open cylinder is a tube.")
                ]
            )
        ) { payload in
            Primitives.cylinder(
                radius: payload.float("radius"),
                height: payload.float("height"),
                segments: payload.int("segments"),
                capped: payload.bool("capped")
            )
        }
    }

    private static func disk() -> Part {
        Part(schema: ProceduralPartSchema(
            type: "disk", title: "Disk", category: "Surfaces",
            summary: "A flat circular surface facing +Y, with no thickness.",
            fields: [size("radius", title: "Radius", default: 0.5),
                     count("segments", title: "Sides", default: 24, minimum: 3, maximum: 256)]
        )) { payload in
            Primitives.disk(radius: payload.float("radius"), segments: payload.int("segments"))
        }
    }

    private static func cone() -> Part {
        Part(
            schema: ProceduralPartSchema(
                type: "cone",
                title: "Cone",
                category: "Solids",
                summary: "A taper: spire, funnel or truncated pedestal.",
                fields: [
                    size("bottomRadius", title: "Bottom Radius", default: 0.5, minimum: 0),
                    size("topRadius", title: "Top Radius", default: 0, minimum: 0),
                    size("height", title: "Height", default: 1),
                    count("segments", title: "Sides", default: 24, minimum: 3, maximum: 256),
                    ProceduralPartField(key: "capped", title: "Capped", kind: .boolean(default: true))
                ]
            )
        ) { payload in
            Primitives.cone(
                bottomRadius: payload.float("bottomRadius"),
                topRadius: payload.float("topRadius"),
                height: payload.float("height"),
                segments: payload.int("segments"),
                capped: payload.bool("capped")
            )
        }
    }

    private static func wedge() -> Part {
        Part(
            schema: ProceduralPartSchema(
                type: "wedge",
                title: "Wedge",
                category: "Solids",
                summary: "A ramp or roof pitch: tall along -Z, thin along +Z.",
                fields: [
                    size("width", title: "Width", default: 1),
                    size("height", title: "Height", default: 1),
                    size("depth", title: "Depth", default: 1)
                ]
            )
        ) { payload in
            Primitives.wedge(
                width: payload.float("width"),
                height: payload.float("height"),
                depth: payload.float("depth")
            )
        }
    }

    private static func sphere() -> Part {
        Part(
            schema: ProceduralPartSchema(
                type: "sphere",
                title: "Sphere",
                category: "Solids",
                summary: "A ball: finial, knob or bead.",
                fields: [
                    size("radius", title: "Radius", default: 0.5),
                    count("latitudeSegments", title: "Rings", default: 24, minimum: 3, maximum: 256),
                    count("longitudeSegments", title: "Sides", default: 32, minimum: 3, maximum: 256)
                ]
            )
        ) { payload in
            Primitives.sphere(
                radius: payload.float("radius"),
                latitudeSegments: payload.int("latitudeSegments"),
                longitudeSegments: payload.int("longitudeSegments"),
                color: Primitives.partColor
            )
        }
    }

    private static func torusArc() -> Part {
        Part(
            schema: ProceduralPartSchema(
                type: "torusArc",
                title: "Torus Arc",
                category: "Solids",
                summary: "A bent round bar: hoop, handle or barrel band.",
                fields: [
                    size("majorRadius", title: "Radius", default: 0.5),
                    size("minorRadius", title: "Thickness", default: 0.125),
                    ProceduralPartField(
                        key: "angle",
                        title: "Sweep",
                        kind: .number(default: 180, minimum: 1, maximum: 360, step: 5),
                        help: "Degrees turned around the Y axis; 360 closes the ring."
                    ),
                    count("majorSegments", title: "Arc Steps", default: 32, minimum: 3, maximum: 512),
                    count("minorSegments", title: "Tube Sides", default: 12, minimum: 3, maximum: 256)
                ]
            )
        ) { payload in
            Primitives.torusArc(
                majorRadius: payload.float("majorRadius"),
                minorRadius: payload.float("minorRadius"),
                angle: payload.float("angle") * .pi / 180,
                majorSegments: payload.int("majorSegments"),
                minorSegments: payload.int("minorSegments")
            )
        }
    }

    private static func lathe() -> Part {
        Part(
            schema: ProceduralPartSchema(
                type: "lathe",
                title: "Lathe",
                category: "Profiles",
                summary: "A turned shape: baluster, vase, chimney pot, wheel.",
                fields: [
                    ProceduralPartField(
                        key: "profile",
                        title: "Outline",
                        kind: .points(default: defaultLatheProfile),
                        help: "Points as (radius from the axis, height), bottom to top."
                    ),
                    count("segments", title: "Sides", default: 24, minimum: 3, maximum: 256)
                ]
            )
        ) { payload in
            Primitives.lathe(
                profile: payload.points("profile"),
                segments: payload.int("segments")
            )
        }
    }

    private static func extrude() -> Part {
        Part(
            schema: ProceduralPartSchema(
                type: "extrude",
                title: "Extrusion",
                category: "Profiles",
                summary: "A 2D outline given depth — mouldings, brackets, arches.",
                fields: [
                    ProceduralPartField(
                        key: "profile",
                        title: "Outline",
                        kind: .points(default: defaultExtrudeProfile),
                        help: "Cross-section in the X-Y plane; may be concave, but must not cross itself."
                    ),
                    size("depth", title: "Depth", default: 1)
                ]
            )
        ) { payload in
            try Primitives.extrude(
                profile: payload.points("profile"),
                depth: payload.float("depth"),
                color: Primitives.partColor
            )
        }
    }

    private static func sweep() -> Part {
        Part(
            schema: ProceduralPartSchema(
                type: "sweep",
                title: "Sweep",
                category: "Profiles",
                summary: "A cross-section carried along a ground path — walls, roads, kerbs.",
                fields: [
                    ProceduralPartField(
                        key: "profile",
                        title: "Section",
                        kind: .points(default: defaultSweepProfile),
                        help: "Cross-section in the X-Y plane: x across the path, y up."
                    ),
                    ProceduralPartField(
                        key: "path",
                        title: "Path",
                        kind: .points(default: defaultSweepPath),
                        help: "Ground centreline as (x, z) points; the curve runs through them."
                    ),
                    ProceduralPartField(
                        key: "smoothness",
                        title: "Smoothness",
                        kind: .number(default: 2, minimum: 0.1, maximum: 32, step: 0.5),
                        help: "Centreline steps per metre."
                    )
                ]
            )
        ) { payload in
            try Primitives.sweep(
                profile: payload.points("profile"),
                path: payload.points("path"),
                color: Primitives.partColor,
                smoothness: payload.float("smoothness")
            )
        }
    }

    private static func plane() -> Part {
        Part(
            schema: ProceduralPartSchema(
                type: "plane",
                title: "Plane",
                category: "Sheets",
                summary: "A flat ground-plane rectangle facing up.",
                fields: [
                    size("width", title: "Width", default: 1),
                    size("depth", title: "Depth", default: 1),
                    count("segmentsX", title: "Steps X", default: 1, minimum: 1, maximum: 512),
                    count("segmentsZ", title: "Steps Z", default: 1, minimum: 1, maximum: 512)
                ]
            )
        ) { payload in
            // `size` is the pre-palette spelling of a square plane and still appears in saved scenes,
            // so it stands in for either dimension the document does not give explicitly.
            let size = payload.optionalFloat("size")
            return Primitives.plane(
                width: payload.optionalFloat("width") ?? size ?? payload.float("width"),
                depth: payload.optionalFloat("depth") ?? size ?? payload.float("depth"),
                segmentsX: payload.int("segmentsX"),
                segmentsZ: payload.int("segmentsZ")
            )
        }
    }

    private static func catenarySheet() -> Part {
        Part(
            schema: ProceduralPartSchema(
                type: "catenarySheet",
                title: "Drape",
                category: "Sheets",
                summary: "A sheet sagging between its two edges: awning, hammock, slack rope.",
                fields: [
                    size("width", title: "Span", default: 1),
                    size("depth", title: "Depth", default: 1),
                    size("sag", title: "Sag", default: 0.25, minimum: 0),
                    ProceduralPartField(
                        key: "tension",
                        title: "Tension",
                        kind: .number(default: 2, minimum: 0.05, maximum: 8, step: 0.1),
                        help: "Low is a shallow droop; high pulls the curve into a taut V."
                    ),
                    count("segments", title: "Steps", default: 24, minimum: 1, maximum: 256)
                ]
            )
        ) { payload in
            Primitives.catenarySheet(
                width: payload.float("width"),
                depth: payload.float("depth"),
                sag: payload.float("sag"),
                tension: payload.float("tension"),
                segments: payload.int("segments")
            )
        }
    }

    // MARK: - Field helpers

    /// A length field: positive, metres, with the fine step a hand-tuned dimension wants.
    private static func size(
        _ key: String,
        title: String,
        default value: Float,
        minimum: Float = 0.001
    ) -> ProceduralPartField {
        ProceduralPartField(
            key: key,
            title: title,
            kind: .number(default: value, minimum: minimum, maximum: 1000, step: 0.05)
        )
    }

    /// A subdivision-count field.
    private static func count(
        _ key: String,
        title: String,
        default value: Int,
        minimum: Int,
        maximum: Int
    ) -> ProceduralPartField {
        ProceduralPartField(
            key: key,
            title: title,
            kind: .integer(default: value, minimum: minimum, maximum: maximum)
        )
    }

    // MARK: - Default outlines

    /// A turned baluster: foot, waist, shoulder, neck. Chosen so the part shows what a lathe *is* the
    /// moment it is added — a straight-sided default would be indistinguishable from a cylinder.
    static let defaultLatheProfile: [Vector2] = [
        Vector2(0, 0),
        Vector2(0.25, 0),
        Vector2(0.25, 0.1),
        Vector2(0.14, 0.25),
        Vector2(0.2, 0.55),
        Vector2(0.12, 0.8),
        Vector2(0.18, 0.9),
        Vector2(0.18, 1),
        Vector2(0, 1)
    ]

    /// An L-section: the simplest outline that is concave, so the default proves an extrusion is not
    /// just a box.
    static let defaultExtrudeProfile: [Vector2] = [
        Vector2(-0.5, -0.5),
        Vector2(0.5, -0.5),
        Vector2(0.5, -0.25),
        Vector2(-0.25, -0.25),
        Vector2(-0.25, 0.5),
        Vector2(-0.5, 0.5)
    ]

    /// A low kerb-like section for the sweep default.
    static let defaultSweepProfile: [Vector2] = [
        Vector2(-0.25, 0),
        Vector2(0.25, 0),
        Vector2(0.25, 0.2),
        Vector2(-0.25, 0.2)
    ]

    /// A gentle S-curve, so the default sweep visibly follows a path.
    static let defaultSweepPath: [Vector2] = [
        Vector2(-2, 0),
        Vector2(-0.5, 0.8),
        Vector2(0.5, -0.8),
        Vector2(2, 0)
    ]

    /// A round-headed arch surround as a single simple polygon: up the outer face, over the extrados,
    /// down the far side, then back along the intrados.
    ///
    /// - Parameters:
    ///   - width: Outer width of the opening surround.
    ///   - springLine: Height at which the round head starts.
    ///   - thickness: Wall thickness of the surround.
    ///   - segments: Steps in each semicircle.
    static func archProfile(
        width: Float,
        springLine: Float,
        thickness: Float,
        segments: Int
    ) -> [Vector2] {
        let outerRadius = width * 0.5
        let innerRadius = max(outerRadius - thickness, 0.01)
        let steps = max(segments, 3)

        var points: [Vector2] = [
            Vector2(-outerRadius, 0),
            Vector2(-outerRadius, springLine)
        ]
        // Extrados: left springing over the crown to the right springing.
        for step in 0...steps {
            let angle = Float.pi * (1 - Float(step) / Float(steps))
            points.append(Vector2(outerRadius * cos(angle), springLine + outerRadius * sin(angle)))
        }
        points.append(Vector2(innerRadius, 0))
        points.append(Vector2(innerRadius, springLine))
        // Intrados: back the other way, so the outline closes without crossing itself.
        for step in 0...steps {
            let angle = Float.pi * Float(step) / Float(steps)
            points.append(Vector2(innerRadius * cos(angle), springLine + innerRadius * sin(angle)))
        }
        points.append(Vector2(-innerRadius, 0))
        return points
    }

    private static func pointsValue(_ points: [Vector2]) -> JSONValue {
        .array(points.map { .array([.number(Double($0.x)), .number(Double($0.y))]) })
    }
}

/// A built-in part: one schema plus the mesh function it drives.
///
/// One generic generator rather than a class per part — the payload is read through the schema, so
/// the only thing a part actually contributes is its build closure. That is what makes "adding a part
/// costs one function plus one schema" literally true.
@MainActor
final class ProceduralPartMeshGenerator: ProceduralMeshGenerator {
    let partSchemaValue: ProceduralPartSchema
    private let build: (ProceduralPartPayload) throws -> Mesh

    init(
        schema: ProceduralPartSchema,
        build: @escaping (ProceduralPartPayload) throws -> Mesh
    ) {
        self.partSchemaValue = schema
        self.build = build
    }

    var type: String { partSchemaValue.type }

    var partSchema: ProceduralPartSchema? { partSchemaValue }

    func makeMeshAsset(from source: ProceduralMeshSource) throws -> MeshAsset {
        MeshAsset(mesh: try build(ProceduralPartPayload(source: source, schema: partSchemaValue)))
    }
}

import Foundation

/// Self-description for a procedural part: what its payload fields are, what they default to, and
/// what an editor should put on screen for them.
///
/// A ``ProceduralMeshGenerator`` builds geometry from an opaque payload; a *part* is a generator that
/// also describes that payload. The description is what turns a generator into an editor citizen —
/// the Add menu lists it, the inspector renders its card, and bindings target its fields — so adding
/// a part costs one mesh function plus one schema and no UI work at all.
///
/// Deliberately the same named/ranged/grouped shape as ``AssetRecipeParameter`` and the renderer's
/// `RenderSettingMetadata`: a host renders part fields, recipe dials and render settings with one
/// control surface rather than three.
public struct ProceduralPartSchema: Sendable, Equatable {
    /// The generator ``ProceduralMeshGenerator/type`` this describes.
    public var type: String
    /// Human-readable part name for menus and inspector titles.
    public var title: String
    /// Menu grouping. Free-form so a host-registered part can introduce its own section.
    public var category: String
    /// One-line explanation for a menu tooltip or the card's subtitle.
    public var summary: String?
    /// The payload fields, in the order an editor should present them.
    public var fields: [ProceduralPartField]

    /// Creates a part schema.
    public init(
        type: String,
        title: String,
        category: String,
        summary: String? = nil,
        fields: [ProceduralPartField]
    ) {
        self.type = type
        self.title = title
        self.category = category
        self.summary = summary
        self.fields = fields
    }

    /// The payload a newly added part starts from: every field at its declared default.
    public var defaultPayload: JSONValue {
        var object: [String: JSONValue] = [:]
        for field in fields {
            object[field.key] = field.defaultValue
        }
        return .object(object)
    }

    /// A source for a new instance of this part, with defaults filled in.
    public var defaultSource: ProceduralMeshSource {
        ProceduralMeshSource(type: type, parameters: defaultPayload)
    }

    /// The field declared for `key`, if any.
    public func field(for key: String) -> ProceduralPartField? {
        fields.first { $0.key == key }
    }
}

/// One editable value inside a part's payload.
public struct ProceduralPartField: Sendable, Equatable {
    /// What kind of value the field holds, and the range/step an editor should honour.
    public enum Kind: Sendable, Equatable {
        /// A continuous value. `step` is the drag/stepper increment, not a quantization.
        case number(default: Float, minimum: Float? = nil, maximum: Float? = nil, step: Float = 0.05)
        /// A whole number, typically a subdivision count.
        case integer(default: Int, minimum: Int? = nil, maximum: Int? = nil)
        /// A flag, such as whether a cylinder's ends are capped.
        case boolean(default: Bool)
        /// An ordered list of 2D points: a cross-section profile, a lathe outline, or a ground path.
        /// The meaning of the two components is the generator's, and is spelled out in ``help``.
        case points(default: [Vector2])
    }

    /// Payload key this field reads and writes.
    public var key: String
    /// Human-readable label; falls back to ``key``.
    public var title: String
    /// Value kind, range and default.
    public var kind: Kind
    /// Optional grouping inside the card.
    public var group: String?
    /// Optional one-line explanation.
    public var help: String?

    /// Creates a part field.
    public init(
        key: String,
        title: String? = nil,
        kind: Kind,
        group: String? = nil,
        help: String? = nil
    ) {
        self.key = key
        self.title = title ?? key
        self.kind = kind
        self.group = group
        self.help = help
    }

    /// This field's default as it appears in a payload.
    public var defaultValue: JSONValue {
        switch kind {
        case let .number(value, _, _, _):
            return .number(Double(value))
        case let .integer(value, _, _):
            return .number(Double(value))
        case let .boolean(value):
            return .bool(value)
        case let .points(value):
            return .array(value.map { .array([.number(Double($0.x)), .number(Double($0.y))]) })
        }
    }

    /// Clamps `value` into the field's declared range. A range declared backwards is ignored rather
    /// than trapping — the same posture ``AssetRecipeParameter/clamped(_:)`` takes, for the same
    /// reason: a malformed document must not crash a load.
    public func clamped(_ value: Float) -> Float {
        switch kind {
        case let .number(_, minimum, maximum, _):
            return Self.clamp(value, minimum, maximum)
        case let .integer(_, minimum, maximum):
            return Self.clamp(value.rounded(), minimum.map(Float.init), maximum.map(Float.init))
        case .boolean, .points:
            return value
        }
    }

    private static func clamp(_ value: Float, _ minimum: Float?, _ maximum: Float?) -> Float {
        guard let minimum, let maximum, minimum <= maximum else {
            if let minimum { return max(minimum, value) }
            if let maximum { return min(maximum, value) }
            return value
        }
        return min(max(value, minimum), maximum)
    }
}

/// A named default payload over a part type — "Beam", "Plank" and "Panel" are all `box` with
/// different proportions.
///
/// Presets are data, not code: they keep the palette reading in domain terms while the engine
/// vocabulary stays strictly geometric, which is the split that lets one small set of parts serve
/// unrelated hosts. A preset is only a starting payload — once placed, it is an ordinary part and
/// every field stays editable.
public struct ProceduralPartPreset: Sendable, Equatable, Identifiable {
    /// Stable identifier, unique across the built-in set.
    public var id: String
    /// Display name for the Add menu.
    public var title: String
    /// The part type this configures.
    public var type: String
    /// Menu grouping, independent of the type's own category.
    public var category: String
    /// Field values that differ from the type's defaults. Missing keys fall back to the schema.
    public var payload: [String: JSONValue]
    /// One-line explanation for a menu tooltip.
    public var summary: String?

    /// Creates a part preset.
    public init(
        id: String,
        title: String,
        type: String,
        category: String,
        payload: [String: JSONValue],
        summary: String? = nil
    ) {
        self.id = id
        self.title = title
        self.type = type
        self.category = category
        self.payload = payload
        self.summary = summary
    }

    /// The source this preset creates, with the schema's defaults filling everything it does not set.
    ///
    /// Filling from the schema rather than storing a partial payload matters for editing: the
    /// inspector card shows a part's payload, and a field missing from the document would read as its
    /// default while the mesh already used it — one of the two would be lying.
    public func makeSource(schema: ProceduralPartSchema?) -> ProceduralMeshSource {
        var object: [String: JSONValue] = [:]
        if case .object(let defaults) = schema?.defaultPayload {
            object = defaults
        }
        for (key, value) in payload {
            object[key] = value
        }
        return ProceduralMeshSource(type: type, parameters: .object(object))
    }
}

/// Typed reads over a part payload, defaulting and clamping through the schema.
///
/// Generators use this instead of a `Decodable` struct because a payload is authored data that may be
/// partial, may be older than the schema, and may carry keys the generator does not know. Every read
/// therefore falls back to the declared default rather than failing the load — a missing key must not
/// collapse a part to nothing.
///
/// Values are read after recipe references have already been resolved to numbers,
/// so a generator never sees a `{ param: … }` object.
public struct ProceduralPartPayload: Sendable {
    private let values: [String: JSONValue]
    private let schema: ProceduralPartSchema

    /// Wraps a source's parameters for schema-aware reading.
    public init(source: ProceduralMeshSource, schema: ProceduralPartSchema) {
        if case .object(let object) = source.parameters {
            values = object
        } else {
            values = [:]
        }
        self.schema = schema
    }

    /// The value for `key`, clamped to the field's declared range.
    public func float(_ key: String) -> Float {
        let field = schema.field(for: key)
        guard case .number(let value)? = values[key], value.isFinite else {
            return fallbackFloat(field)
        }
        return field?.clamped(Float(value)) ?? Float(value)
    }

    /// The value the payload actually carries for `key`, or `nil` when it declares none.
    ///
    /// Unlike ``float(_:)`` this does not fall back to the schema, so a generator can tell "the author
    /// set this" from "the author left it alone" — which is what an alias for a superseded key needs.
    public func optionalFloat(_ key: String) -> Float? {
        guard case .number(let value)? = values[key], value.isFinite else { return nil }
        return schema.field(for: key)?.clamped(Float(value)) ?? Float(value)
    }

    /// The whole-number value for `key`, clamped to the field's declared range.
    public func int(_ key: String) -> Int {
        Int(float(key).rounded())
    }

    /// The flag for `key`. A number is accepted as a flag (`0` is false) so a payload written by a
    /// tool that has no boolean type still reads correctly.
    public func bool(_ key: String) -> Bool {
        switch values[key] {
        case .bool(let value):
            return value
        case .number(let value):
            return value != 0
        default:
            if case .boolean(let value)? = schema.field(for: key)?.kind { return value }
            return false
        }
    }

    /// The point list for `key`, accepting both `[[x, y], …]` and `[{"x": …, "y": …}, …]`.
    ///
    /// Falls back to the declared default when the payload has no usable list, so a part whose
    /// profile was damaged still renders its stock shape instead of vanishing.
    public func points(_ key: String) -> [Vector2] {
        guard case .array(let entries)? = values[key] else {
            return fallbackPoints(key)
        }
        var result: [Vector2] = []
        result.reserveCapacity(entries.count)
        for entry in entries {
            switch entry {
            case .array(let pair) where pair.count >= 2:
                guard case .number(let x) = pair[0], case .number(let y) = pair[1] else { continue }
                result.append(Vector2(Float(x), Float(y)))
            case .object(let fields):
                guard case .number(let x)? = fields["x"], case .number(let y)? = fields["y"] else { continue }
                result.append(Vector2(Float(x), Float(y)))
            default:
                continue
            }
        }
        return result.isEmpty ? fallbackPoints(key) : result
    }

    private func fallbackFloat(_ field: ProceduralPartField?) -> Float {
        switch field?.kind {
        case let .number(value, _, _, _):
            return value
        case let .integer(value, _, _):
            return Float(value)
        default:
            return 0
        }
    }

    private func fallbackPoints(_ key: String) -> [Vector2] {
        if case .points(let value)? = schema.field(for: key)?.kind { return value }
        return []
    }
}

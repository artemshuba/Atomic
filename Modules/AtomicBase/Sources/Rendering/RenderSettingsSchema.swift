import Foundation

/// Renderer-backend-neutral description of editable render settings.
///
/// The engine owns this contract; hosts such as Atomic Editor decide how controls are presented.
/// There is deliberately no SwiftUI, Metal, persistence, or localization dependency here.
///
/// A settings type declares its schema once as a `static let` (see ``RenderSettingsProviding``), so
/// building it costs nothing per frame and settings values stay plain stored properties.
public struct RenderSettingsSchema<Root>: @unchecked Sendable {
    public let title: String
    public let namespace: String
    public let nodes: [RenderSettingsNode<Root>]

    public init(title: String, namespace: String, nodes: [RenderSettingsNode<Root>]) {
        self.title = title
        self.namespace = namespace
        self.nodes = nodes
    }
}

/// A settings type that publishes an editable schema for its stored properties.
///
/// Conform in an extension next to the type and list one ``RenderSettingsNode/infer(_:_:title:help:visibleWhen:)``
/// entry per stored property, in the order hosts should present them:
///
/// ```swift
/// extension RendererFogSettings: RenderSettingsProviding {
///     public static let renderSettingsSchema = RenderSettingsSchema<Self>(
///         title: "Fog",
///         namespace: "fog",
///         nodes: [
///             .infer("isEnabled", \.isEnabled, title: "Fog"),
///             .infer("density", \.density, min: 0, max: 1, step: 0.005, visibleWhen: \.isEnabled)
///         ]
///     )
/// }
/// ```
///
/// - Important: The schema is the only list of editable settings, so a stored property left out of
///   it is invisible to hosts. `RenderSettingsSchemaGoldenTests` fails on an unlisted property; add
///   the node rather than the exclusion unless the value is genuinely not scene-authored state.
public protocol RenderSettingsProviding {
    static var renderSettingsSchema: RenderSettingsSchema<Self> { get }
}

/// Metadata that cannot be inferred from a Swift property type alone.
public struct RenderSettingMetadata: Sendable, Equatable {
    public let id: String
    public let title: String
    public let minimum: Double?
    public let maximum: Double?
    public let step: Double?
    public let help: String?

    public init(
        id: String,
        title: String,
        minimum: Double? = nil,
        maximum: Double? = nil,
        step: Double? = nil,
        help: String? = nil
    ) {
        self.id = id
        self.title = title
        self.minimum = minimum
        self.maximum = maximum
        self.step = step
        self.help = help
    }
}

public indirect enum RenderSettingsNode<Root> {
    case setting(RenderSettingDescriptor<Root>)
    case group(RenderSettingGroupDescriptor<Root>)
}

public struct RenderSettingGroupDescriptor<Root> {
    public let id: String
    public let title: String
    public let help: String?
    public let isVisible: (Root) -> Bool
    public let nodes: [RenderSettingsNode<Root>]
}

public struct RenderSettingDescriptor<Root> {
    public let metadata: RenderSettingMetadata
    public let isVisible: (Root) -> Bool
    public let control: RenderSettingControl<Root>
}

public enum RenderSettingControl<Root> {
    case toggle(RenderSettingValue<Root, Bool>)
    case float(RenderSettingNumericValue<Root, Float>)
    case integer(RenderSettingNumericValue<Root, Int>)
    case color(RenderSettingValue<Root, Vector3>)
    case choice(RenderSettingChoiceValue<Root>)
}

public struct RenderSettingValue<Root, Value> {
    public let get: (Root) -> Value
    public let set: (inout Root, Value) -> Void
}

public struct RenderSettingNumericValue<Root, Value: Comparable> {
    public let get: (Root) -> Value
    public let set: (inout Root, Value) -> Void
    public let range: ClosedRange<Value>?
    public let step: Value?
}

public struct RenderSettingChoiceOption: Sendable, Equatable, Identifiable {
    public let id: Int
    public let title: String
}

public struct RenderSettingChoiceValue<Root> {
    public let options: [RenderSettingChoiceOption]
    public let selectedIndex: (Root) -> Int
    public let setSelectedIndex: (inout Root, Int) -> Void
}

/// Helpers for settings whose supported values are a fixed list rather than a range.
///
/// A settings type that quantizes a stored property on init and the
/// ``RenderSettingsNode/choices(_:_:values:title:help:visibleWhen:)`` control that edits it must
/// agree on the value list *and* on how an off-list value resolves, or the host shows a value the
/// type will rewrite. Both read this one rule.
public enum RenderSettingOptions {
    /// Snaps `value` to the largest option not greater than it, falling back to the smallest option.
    ///
    /// - Parameters:
    ///   - value: The requested value.
    ///   - options: Supported values in ascending order. Empty returns `value` unchanged.
    public static func snapped(_ value: Int, to options: [Int]) -> Int {
        options.last { $0 <= value } ?? options.first ?? value
    }
}

/// Enum contract used to infer a picker. The default label is derived from the case name; an enum
/// can override ``renderSettingTitle`` when a product-facing term differs from its Swift spelling.
public protocol RenderSettingChoice: CaseIterable, Equatable {
    var renderSettingTitle: String { get }
}

public extension RenderSettingChoice {
    var renderSettingTitle: String {
        renderSettingsHumanized(String(describing: self))
    }
}

public extension RenderSettingsNode {
    static func infer(
        metadata: RenderSettingMetadata,
        keyPath: WritableKeyPath<Root, Bool>,
        isVisible: @escaping (Root) -> Bool
    ) -> Self {
        .setting(RenderSettingDescriptor(
            metadata: metadata,
            isVisible: isVisible,
            control: .toggle(RenderSettingValue(
                get: { $0[keyPath: keyPath] },
                set: { $0[keyPath: keyPath] = $1 }
            ))
        ))
    }

    static func infer(
        metadata: RenderSettingMetadata,
        keyPath: WritableKeyPath<Root, Float>,
        isVisible: @escaping (Root) -> Bool
    ) -> Self {
        let range = numericRange(metadata).map { Float($0.lowerBound)...Float($0.upperBound) }
        return .setting(RenderSettingDescriptor(
            metadata: metadata,
            isVisible: isVisible,
            control: .float(RenderSettingNumericValue<Root, Float>(
                get: { $0[keyPath: keyPath] },
                set: { $0[keyPath: keyPath] = $1 },
                range: range,
                step: metadata.step.map(Float.init)
            ))
        ))
    }

    static func infer(
        metadata: RenderSettingMetadata,
        keyPath: WritableKeyPath<Root, Int>,
        isVisible: @escaping (Root) -> Bool
    ) -> Self {
        let range = numericRange(metadata).map { Int($0.lowerBound)...Int($0.upperBound) }
        return .setting(RenderSettingDescriptor(
            metadata: metadata,
            isVisible: isVisible,
            control: .integer(RenderSettingNumericValue<Root, Int>(
                get: { $0[keyPath: keyPath] },
                set: { $0[keyPath: keyPath] = $1 },
                range: range,
                step: metadata.step.map(Int.init)
            ))
        ))
    }

    static func infer(
        metadata: RenderSettingMetadata,
        keyPath: WritableKeyPath<Root, Vector3>,
        isVisible: @escaping (Root) -> Bool
    ) -> Self {
        .setting(RenderSettingDescriptor(
            metadata: metadata,
            isVisible: isVisible,
            control: .color(RenderSettingValue(
                get: { $0[keyPath: keyPath] },
                set: { $0[keyPath: keyPath] = $1 }
            ))
        ))
    }

    static func infer<Value: RenderSettingChoice>(
        metadata: RenderSettingMetadata,
        keyPath: WritableKeyPath<Root, Value>,
        isVisible: @escaping (Root) -> Bool
    ) -> Self {
        let values = Array(Value.allCases)
        return .setting(RenderSettingDescriptor(
            metadata: metadata,
            isVisible: isVisible,
            control: .choice(RenderSettingChoiceValue(
                options: values.enumerated().map {
                    RenderSettingChoiceOption(id: $0.offset, title: $0.element.renderSettingTitle)
                },
                selectedIndex: { root in
                    values.firstIndex(of: root[keyPath: keyPath]) ?? 0
                },
                setSelectedIndex: { root, index in
                    guard values.indices.contains(index) else { return }
                    root[keyPath: keyPath] = values[index]
                }
            ))
        ))
    }

    static func infer<Value: RenderSettingsProviding>(
        metadata: RenderSettingMetadata,
        keyPath: WritableKeyPath<Root, Value>,
        isVisible: @escaping (Root) -> Bool
    ) -> Self {
        .group(RenderSettingGroupDescriptor(
            id: metadata.id,
            title: metadata.title,
            help: metadata.help,
            isVisible: isVisible,
            nodes: Value.renderSettingsSchema.nodes.map { $0.pulledBack(through: keyPath) }
        ))
    }

    private func pulledBack<Outer>(
        through keyPath: WritableKeyPath<Outer, Root>
    ) -> RenderSettingsNode<Outer> {
        switch self {
        case let .setting(descriptor):
            return .setting(descriptor.pulledBack(through: keyPath))
        case let .group(group):
            return .group(RenderSettingGroupDescriptor<Outer>(
                id: group.id,
                title: group.title,
                help: group.help,
                isVisible: { group.isVisible($0[keyPath: keyPath]) },
                nodes: group.nodes.map { $0.pulledBack(through: keyPath) }
            ))
        }
    }

    private static func numericRange(_ metadata: RenderSettingMetadata) -> ClosedRange<Double>? {
        guard let minimum = metadata.minimum, let maximum = metadata.maximum else { return nil }
        return minimum...maximum
    }
}

private extension RenderSettingDescriptor {
    func pulledBack<Outer>(
        through keyPath: WritableKeyPath<Outer, Root>
    ) -> RenderSettingDescriptor<Outer> {
        let outerVisibility: (Outer) -> Bool = { isVisible($0[keyPath: keyPath]) }
        switch control {
        case let .toggle(value):
            return RenderSettingDescriptor<Outer>(
                metadata: metadata,
                isVisible: outerVisibility,
                control: .toggle(value.pulledBack(through: keyPath))
            )
        case let .float(value):
            return RenderSettingDescriptor<Outer>(
                metadata: metadata,
                isVisible: outerVisibility,
                control: .float(value.pulledBack(through: keyPath))
            )
        case let .integer(value):
            return RenderSettingDescriptor<Outer>(
                metadata: metadata,
                isVisible: outerVisibility,
                control: .integer(value.pulledBack(through: keyPath))
            )
        case let .color(value):
            return RenderSettingDescriptor<Outer>(
                metadata: metadata,
                isVisible: outerVisibility,
                control: .color(value.pulledBack(through: keyPath))
            )
        case let .choice(value):
            return RenderSettingDescriptor<Outer>(
                metadata: metadata,
                isVisible: outerVisibility,
                control: .choice(value.pulledBack(through: keyPath))
            )
        }
    }
}

private extension RenderSettingValue {
    func pulledBack<Outer>(
        through keyPath: WritableKeyPath<Outer, Root>
    ) -> RenderSettingValue<Outer, Value> {
        RenderSettingValue<Outer, Value>(
            get: { get($0[keyPath: keyPath]) },
            set: { outer, value in
                var nested = outer[keyPath: keyPath]
                set(&nested, value)
                outer[keyPath: keyPath] = nested
            }
        )
    }
}

private extension RenderSettingNumericValue {
    func pulledBack<Outer>(
        through keyPath: WritableKeyPath<Outer, Root>
    ) -> RenderSettingNumericValue<Outer, Value> {
        RenderSettingNumericValue<Outer, Value>(
            get: { get($0[keyPath: keyPath]) },
            set: { outer, value in
                var nested = outer[keyPath: keyPath]
                set(&nested, value)
                outer[keyPath: keyPath] = nested
            },
            range: range,
            step: step
        )
    }
}

private extension RenderSettingChoiceValue {
    func pulledBack<Outer>(
        through keyPath: WritableKeyPath<Outer, Root>
    ) -> RenderSettingChoiceValue<Outer> {
        RenderSettingChoiceValue<Outer>(
            options: options,
            selectedIndex: { selectedIndex($0[keyPath: keyPath]) },
            setSelectedIndex: { outer, index in
                var nested = outer[keyPath: keyPath]
                setSelectedIndex(&nested, index)
                outer[keyPath: keyPath] = nested
            }
        )
    }
}

private func renderSettingsHumanized(_ identifier: String) -> String {
    var words: [String] = []
    var current = ""
    for character in identifier {
        if character.isUppercase, !current.isEmpty {
            words.append(current)
            current = String(character)
        } else {
            current.append(character)
        }
    }
    if !current.isEmpty { words.append(current) }
    return words.enumerated().map { index, word in
        index == 0 ? word.prefix(1).uppercased() + word.dropFirst() : word
    }.joined(separator: " ")
}

// MARK: - Declaring a schema

/// Node factories used to declare a ``RenderSettingsProviding`` schema.
///
/// The control is chosen from the property's Swift type — `Bool` becomes a toggle, `Float`/`Int` a
/// numeric control, ``Vector3`` a linear-RGB colour, a ``RenderSettingChoice`` enum a picker, and a
/// nested ``RenderSettingsProviding`` value a group. There is deliberately no catch-all overload: a
/// property whose type has no representation fails to compile at its schema entry.
public extension RenderSettingsNode {
    /// Declares a toggle for a `Bool` property.
    ///
    /// - Parameters:
    ///   - id: Stable identity of the setting, by convention the property name. Hosts compose it
    ///     into a dotted path (`scene.render.fog.isEnabled`) and persist it, and
    ///     ``EngineFeatureID`` coverage prefixes match against it — so keep it unchanged when the
    ///     Swift property is renamed.
    ///   - keyPath: Writable path to the stored property this control edits.
    ///   - title: Product-facing label. Defaults to the humanized `id`.
    ///   - help: Optional explanation for a host to surface next to the control.
    ///   - visibleWhen: Boolean sibling that gates the control; `nil` means always visible.
    static func infer(
        _ id: String,
        _ keyPath: WritableKeyPath<Root, Bool>,
        title: String? = nil,
        help: String? = nil,
        visibleWhen: KeyPath<Root, Bool>? = nil
    ) -> Self {
        .infer(
            metadata: renderSettingMetadata(id: id, title: title, help: help),
            keyPath: keyPath,
            isVisible: renderSettingVisibility(visibleWhen)
        )
    }

    /// Declares a numeric control for a `Float` property. Supplying both `min` and `max` makes it a
    /// bounded slider; without them the host presents an unbounded numeric field.
    static func infer(
        _ id: String,
        _ keyPath: WritableKeyPath<Root, Float>,
        title: String? = nil,
        min: Double? = nil,
        max: Double? = nil,
        step: Double? = nil,
        help: String? = nil,
        visibleWhen: KeyPath<Root, Bool>? = nil
    ) -> Self {
        .infer(
            metadata: renderSettingMetadata(
                id: id,
                title: title,
                minimum: min,
                maximum: max,
                step: step,
                help: help
            ),
            keyPath: keyPath,
            isVisible: renderSettingVisibility(visibleWhen)
        )
    }

    /// Declares a numeric control for an `Int` property. Ranges and steps follow the `Float` rules.
    static func infer(
        _ id: String,
        _ keyPath: WritableKeyPath<Root, Int>,
        title: String? = nil,
        min: Double? = nil,
        max: Double? = nil,
        step: Double? = nil,
        help: String? = nil,
        visibleWhen: KeyPath<Root, Bool>? = nil
    ) -> Self {
        .infer(
            metadata: renderSettingMetadata(
                id: id,
                title: title,
                minimum: min,
                maximum: max,
                step: step,
                help: help
            ),
            keyPath: keyPath,
            isVisible: renderSettingVisibility(visibleWhen)
        )
    }

    /// Declares a linear-RGB colour control for a ``Vector3`` property.
    static func infer(
        _ id: String,
        _ keyPath: WritableKeyPath<Root, Vector3>,
        title: String? = nil,
        help: String? = nil,
        visibleWhen: KeyPath<Root, Bool>? = nil
    ) -> Self {
        .infer(
            metadata: renderSettingMetadata(id: id, title: title, help: help),
            keyPath: keyPath,
            isVisible: renderSettingVisibility(visibleWhen)
        )
    }

    /// Declares a picker over a ``RenderSettingChoice`` enum's cases, in `allCases` order.
    static func infer<Value: RenderSettingChoice>(
        _ id: String,
        _ keyPath: WritableKeyPath<Root, Value>,
        title: String? = nil,
        help: String? = nil,
        visibleWhen: KeyPath<Root, Bool>? = nil
    ) -> Self {
        .infer(
            metadata: renderSettingMetadata(id: id, title: title, help: help),
            keyPath: keyPath,
            isVisible: renderSettingVisibility(visibleWhen)
        )
    }

    /// Declares a picker over the discrete values an `Int` property actually supports.
    ///
    /// Use this instead of ``infer(_:_:title:min:max:step:help:visibleWhen:)`` when the settings
    /// type quantizes the property on init — shadow-map resolutions are the example. A slider would
    /// let a host set, display, and persist a value the next reconstruction of the type silently
    /// rewrites; a picker can only offer values that survive.
    ///
    /// - Parameters:
    ///   - id: Stable identity of the setting, exactly as for `infer`.
    ///   - keyPath: Writable path to the stored property this control edits.
    ///   - values: Supported values, ascending, in presentation order. Pass the same list the
    ///     settings type quantizes against — expose it as a `public static let` there rather than
    ///     writing the numbers twice.
    ///   - title: Product-facing label. Defaults to the humanized `id`.
    ///   - help: Optional explanation for a host to surface next to the control.
    ///   - visibleWhen: Boolean sibling that gates the control; `nil` means always visible.
    ///
    /// A stored value outside `values` — a legacy or hand-edited scene — selects the option
    /// ``RenderSettingOptions/snapped(_:to:)`` resolves it to, so the host shows the size the
    /// renderer will actually use instead of an arbitrary first entry.
    static func choices(
        _ id: String,
        _ keyPath: WritableKeyPath<Root, Int>,
        values: [Int],
        title: String? = nil,
        help: String? = nil,
        visibleWhen: KeyPath<Root, Bool>? = nil
    ) -> Self {
        .setting(RenderSettingDescriptor(
            metadata: renderSettingMetadata(id: id, title: title, help: help),
            isVisible: renderSettingVisibility(visibleWhen),
            control: .choice(RenderSettingChoiceValue(
                options: values.enumerated().map {
                    RenderSettingChoiceOption(id: $0.offset, title: String($0.element))
                },
                selectedIndex: { root in
                    let snapped = RenderSettingOptions.snapped(root[keyPath: keyPath], to: values)
                    return values.firstIndex(of: snapped) ?? 0
                },
                setSelectedIndex: { root, index in
                    guard values.indices.contains(index) else { return }
                    root[keyPath: keyPath] = values[index]
                }
            ))
        ))
    }

    /// Declares a nested group from another settings type's schema, with every id, visibility, and
    /// accessor rebased onto this root.
    static func infer<Value: RenderSettingsProviding>(
        _ id: String,
        _ keyPath: WritableKeyPath<Root, Value>,
        title: String? = nil,
        help: String? = nil,
        visibleWhen: KeyPath<Root, Bool>? = nil
    ) -> Self {
        .infer(
            metadata: renderSettingMetadata(id: id, title: title, help: help),
            keyPath: keyPath,
            isVisible: renderSettingVisibility(visibleWhen)
        )
    }
}

private func renderSettingMetadata(
    id: String,
    title: String?,
    minimum: Double? = nil,
    maximum: Double? = nil,
    step: Double? = nil,
    help: String?
) -> RenderSettingMetadata {
    RenderSettingMetadata(
        id: id,
        title: title ?? renderSettingsHumanized(id),
        minimum: minimum,
        maximum: maximum,
        step: step,
        help: help
    )
}

private func renderSettingVisibility<Root>(_ keyPath: KeyPath<Root, Bool>?) -> (Root) -> Bool {
    guard let keyPath else { return { _ in true } }
    return { $0[keyPath: keyPath] }
}

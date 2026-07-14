import Foundation

/// Compile-time generated, renderer-backend-neutral description of editable render settings.
///
/// The engine owns this contract; hosts such as Atomic Editor decide how controls are presented.
/// There is deliberately no SwiftUI, Metal, persistence, or localization dependency here.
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

/// A settings type marked with ``RenderSettings(title:namespace:)``.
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

@attached(member, names: named(renderSettingsSchema))
@attached(extension, conformances: RenderSettingsProviding)
public macro RenderSettings(
    title: String? = nil,
    namespace: String? = nil
) = #externalMacro(module: "AtomicMacros", type: "RenderSettingsMacro")

@attached(peer)
public macro RenderSetting(
    id: String? = nil,
    title: String? = nil,
    min: Double? = nil,
    max: Double? = nil,
    step: Double? = nil,
    visibleWhen: String? = nil,
    help: String? = nil
) = #externalMacro(module: "AtomicMacros", type: "RenderSettingMarkerMacro")

@attached(peer)
public macro RenderSettingIgnored() =
    #externalMacro(module: "AtomicMacros", type: "RenderSettingIgnoredMacro")

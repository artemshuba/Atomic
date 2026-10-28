import Foundation

/// Bounds recursive decoding of native scene/recipe syntax on the background preparation executor.
public enum NativeSceneDecodingLimits {
    /// Maximum simultaneously nested JSON objects/arrays, including the document root and opaque
    /// component payloads. A plain `nodes`/`children` chain with position arrays fits 31 node levels.
    /// Wider documents do not consume additional depth. Hosts should flatten deeper authoring trees
    /// before importing; programmatically built live graphs have a separate tested depth envelope.
    public static let maximumContainerDepth = 64

    /// Maximum generated node levels, excluding the live scene root, across child/choice/repeat
    /// expansion and nested recipe files. Acyclic file references cannot reset this limit.
    public static let maximumExpandedNodeDepth = 256

    /// Checks the native JSON nesting envelope before a host writes a scene/recipe document.
    /// This is a depth preflight, not syntax/schema validation or a file-size limit. UTF-16/32 input
    /// is normalized for inspection; the caller retains ownership of its original data.
    /// - Throws: ``NativeSceneDecodingError`` when nesting exceeds the supported bound.
    public static func validateNesting(in data: Data) throws {
        _ = try NativeSceneJSON.validatedData(data)
    }
}

/// A native scene or recipe exceeded the supported decoding envelope before recursive decoding.
public enum NativeSceneDecodingError: Error, LocalizedError, Equatable, Sendable {
    /// The document contains more nested objects/arrays than the given limit. No asset is published.
    case nestingLimitExceeded(maximumDepth: Int)
    /// Expansion would exceed the node-depth limit. The complete load fails rather than publishing
    /// a truncated hierarchy, including when the offending node comes from a nested recipe.
    case expandedHierarchyLimitExceeded(maximumDepth: Int)

    /// Actionable load failure text for host error presentation.
    public var errorDescription: String? {
        switch self {
        case .nestingLimitExceeded(let limit):
            return "Native scene/recipe JSON exceeds \(limit) nested objects or arrays. Flatten the document hierarchy or component payload."
        case .expandedHierarchyLimitExceeded(let limit):
            return "Scene/recipe expansion exceeds \(limit) node levels across files. Flatten the expanded hierarchy."
        }
    }
}

/// A syntax-independent, allocation-free scan on UTF-8 input bounds stack use before Decodable runs.
/// JSONDecoder remains responsible for grammar, string, number and encoding validation.
enum NativeSceneJSON {
    static func decode<Value: Decodable>(_ type: Value.Type, from input: Data) throws -> Value {
        try JSONDecoder().decode(type, from: validatedData(input))
    }

    static func validatedData(_ input: Data) throws -> Data {
        let data = try normalizedData(input)
        var depth = 0
        var inString = false
        var escaped = false
        for byte in data {
            if inString {
                if escaped { escaped = false }
                else if byte == 0x5c { escaped = true }
                else if byte == 0x22 { inString = false }
                continue
            }
            switch byte {
            case 0x22: inString = true
            case 0x7b, 0x5b:
                depth += 1
                guard depth <= NativeSceneDecodingLimits.maximumContainerDepth else {
                    throw NativeSceneDecodingError.nestingLimitExceeded(
                        maximumDepth: NativeSceneDecodingLimits.maximumContainerDepth)
                }
            case 0x7d, 0x5d:
                // Malformed prefixes cannot offset later nesting and bypass the safety bound.
                depth = max(0, depth - 1)
            default: break
            }
        }
        return data
    }

    /// Preserve Foundation's Unicode JSON inputs while making structural bytes unambiguous. UTF-8
    /// follows the no-copy path; UTF-16/32 are normalized once before the bounded scan and decode.
    private static func normalizedData(_ data: Data) throws -> Data {
        let bytes = Array(data.prefix(4))
        let encoding: String.Encoding?
        if bytes.starts(with: [0xff, 0xfe, 0, 0]) || (bytes.count == 4 && bytes[1...3].allSatisfy { $0 == 0 }) {
            encoding = .utf32LittleEndian
        } else if bytes.starts(with: [0, 0, 0xfe, 0xff]) || bytes.starts(with: [0, 0, 0]) {
            encoding = .utf32BigEndian
        } else if bytes.starts(with: [0xff, 0xfe]) || (bytes.count >= 2 && bytes[1] == 0) {
            encoding = .utf16LittleEndian
        } else if bytes.starts(with: [0xfe, 0xff]) || bytes.first == 0 {
            encoding = .utf16BigEndian
        } else { encoding = nil }
        guard let encoding else { return data }
        guard let string = String(data: data, encoding: encoding), let normalized = string.data(using: .utf8) else {
            throw DecodingError.dataCorrupted(.init(codingPath: [], debugDescription: "Invalid Unicode JSON encoding"))
        }
        return normalized
    }
}

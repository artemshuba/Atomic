import Foundation

/// A grammar-preserving pass that runs before `JSONSerialization`, which otherwise silently keeps
/// only one value when an object repeats a member name.
struct JSONDuplicateKeyPreflight {
    private let bytes: [UInt8]
    private var index = 0
    private let maximumDepth = 256

    static func validate(_ data: Data) throws {
        var parser = JSONDuplicateKeyPreflight(bytes: Array(data))
        try parser.parseValue(path: "$", depth: 0)
        parser.skipWhitespace()
        guard parser.index == parser.bytes.count else {
            throw AtomicCollisionEvidenceError.malformedJSON(
                "unexpected trailing bytes at offset \(parser.index)"
            )
        }
    }

    private init(bytes: [UInt8]) {
        self.bytes = bytes
    }

    private mutating func parseValue(path: String, depth: Int) throws {
        guard depth <= maximumDepth else {
            throw AtomicCollisionEvidenceError.malformedJSON(
                "nesting exceeds \(maximumDepth) levels"
            )
        }
        skipWhitespace()
        guard let byte = peek() else {
            throw AtomicCollisionEvidenceError.malformedJSON(
                "unexpected end of input at \(path)"
            )
        }
        switch byte {
        case 0x7B:
            try parseObject(path: path, depth: depth)
        case 0x5B:
            try parseArray(path: path, depth: depth)
        case 0x22:
            _ = try parseString(path: path)
        case 0x2D, 0x30...0x39:
            try parseNumber(path: path)
        case 0x74:
            try consumeLiteral("true", path: path)
        case 0x66:
            try consumeLiteral("false", path: path)
        case 0x6E:
            try consumeLiteral("null", path: path)
        default:
            throw AtomicCollisionEvidenceError.malformedJSON(
                "unexpected byte at offset \(index) in \(path)"
            )
        }
    }

    private mutating func parseObject(path: String, depth: Int) throws {
        try consume(0x7B, path: path)
        skipWhitespace()
        if consumeIfPresent(0x7D) { return }
        var keys: Set<String> = []
        while true {
            skipWhitespace()
            let key = try parseString(path: path)
            let keyPath = path + "[" + String(reflecting: key) + "]"
            guard keys.insert(key).inserted else {
                throw AtomicCollisionEvidenceError.contract(
                    path: keyPath,
                    reason: "duplicate JSON object member"
                )
            }
            skipWhitespace()
            try consume(0x3A, path: keyPath)
            try parseValue(path: keyPath, depth: depth + 1)
            skipWhitespace()
            if consumeIfPresent(0x7D) { return }
            try consume(0x2C, path: path)
        }
    }

    private mutating func parseArray(path: String, depth: Int) throws {
        try consume(0x5B, path: path)
        skipWhitespace()
        if consumeIfPresent(0x5D) { return }
        var elementIndex = 0
        while true {
            try parseValue(path: "\(path)[\(elementIndex)]", depth: depth + 1)
            elementIndex += 1
            skipWhitespace()
            if consumeIfPresent(0x5D) { return }
            try consume(0x2C, path: path)
        }
    }

    private mutating func parseString(path: String) throws -> String {
        let start = index
        try consume(0x22, path: path)
        while let byte = peek() {
            index += 1
            switch byte {
            case 0x22:
                let token = Data(bytes[start..<index])
                do {
                    guard let decoded = try JSONSerialization.jsonObject(
                        with: token,
                        options: [.fragmentsAllowed]
                    ) as? String else {
                        throw AtomicCollisionEvidenceError.malformedJSON(
                            "invalid string at offset \(start)"
                        )
                    }
                    return decoded
                } catch let evidenceError as AtomicCollisionEvidenceError {
                    throw evidenceError
                } catch {
                    throw AtomicCollisionEvidenceError.malformedJSON(
                        "invalid string at offset \(start): \(error.localizedDescription)"
                    )
                }
            case 0x5C:
                guard let escaped = peek() else {
                    throw AtomicCollisionEvidenceError.malformedJSON(
                        "unterminated escape at offset \(index)"
                    )
                }
                index += 1
                switch escaped {
                case 0x22, 0x2F, 0x5C, 0x62, 0x66, 0x6E, 0x72, 0x74:
                    break
                case 0x75:
                    for _ in 0..<4 {
                        guard let hex = peek(), isHexDigit(hex) else {
                            throw AtomicCollisionEvidenceError.malformedJSON(
                                "invalid Unicode escape at offset \(index)"
                            )
                        }
                        index += 1
                    }
                default:
                    throw AtomicCollisionEvidenceError.malformedJSON(
                        "invalid string escape at offset \(index - 1)"
                    )
                }
            case 0x00...0x1F:
                throw AtomicCollisionEvidenceError.malformedJSON(
                    "unescaped control byte at offset \(index - 1)"
                )
            default:
                break
            }
        }
        throw AtomicCollisionEvidenceError.malformedJSON(
            "unterminated string at offset \(start)"
        )
    }

    private mutating func parseNumber(path: String) throws {
        if consumeIfPresent(0x2D), peek() == nil {
            throw malformedNumber(path)
        }
        guard let first = peek() else { throw malformedNumber(path) }
        if first == 0x30 {
            index += 1
            if let next = peek(), (0x30...0x39).contains(next) {
                throw malformedNumber(path)
            }
        } else if (0x31...0x39).contains(first) {
            index += 1
            consumeDigits()
        } else {
            throw malformedNumber(path)
        }

        if consumeIfPresent(0x2E) {
            guard let digit = peek(), (0x30...0x39).contains(digit) else {
                throw malformedNumber(path)
            }
            consumeDigits()
        }
        if let exponent = peek(), exponent == 0x65 || exponent == 0x45 {
            index += 1
            if let sign = peek(), sign == 0x2B || sign == 0x2D { index += 1 }
            guard let digit = peek(), (0x30...0x39).contains(digit) else {
                throw malformedNumber(path)
            }
            consumeDigits()
        }
    }

    private mutating func consumeDigits() {
        while let byte = peek(), (0x30...0x39).contains(byte) { index += 1 }
    }

    private mutating func consumeLiteral(_ literal: String, path: String) throws {
        for expected in literal.utf8 {
            try consume(expected, path: path)
        }
    }

    private mutating func consume(_ expected: UInt8, path: String) throws {
        guard peek() == expected else {
            throw AtomicCollisionEvidenceError.malformedJSON(
                "expected JSON delimiter at offset \(index) in \(path)"
            )
        }
        index += 1
    }

    private mutating func consumeIfPresent(_ expected: UInt8) -> Bool {
        guard peek() == expected else { return false }
        index += 1
        return true
    }

    private mutating func skipWhitespace() {
        while let byte = peek(), byte == 0x20 || byte == 0x09 || byte == 0x0A || byte == 0x0D {
            index += 1
        }
    }

    private func peek() -> UInt8? {
        guard bytes.indices.contains(index) else { return nil }
        return bytes[index]
    }

    private func malformedNumber(_ path: String) -> AtomicCollisionEvidenceError {
        .malformedJSON("invalid number at offset \(index) in \(path)")
    }

    private func isHexDigit(_ byte: UInt8) -> Bool {
        (0x30...0x39).contains(byte)
            || (0x41...0x46).contains(byte)
            || (0x61...0x66).contains(byte)
    }
}

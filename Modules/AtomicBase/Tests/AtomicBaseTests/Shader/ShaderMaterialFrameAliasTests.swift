import XCTest
@testable import AtomicBase

/// `FrameUniforms` and `MaterialUniforms` are now single-sourced in `AtomicLightingABI.h` (included by
/// both the engine's `ShaderCommon.h` and the public `AtomicSurfaceShader.h`), so the old "mirror matches
/// canonical" cross-checks are gone — there is exactly one definition, nothing to drift.
///
/// What still needs guarding is the *third* view: `AtomicShaderMaterial.h`'s `ShaderMaterialFrame`, a lean
/// alias for custom (non-surface) fragments that reads only the leading fields + the atmosphere block,
/// aliasing the latter at its real byte offset via a `_reservedForwardBlock[N]` pad. That view is
/// deliberately different, so it can't be single-sourced — but if a field is inserted into the canonical
/// `FrameUniforms` ahead of the atmosphere block without growing that pad, the alias silently reads the
/// wrong bytes. Pin the two offsets equal.
final class ShaderMaterialFrameAliasTests: XCTestCase {
    private var metalDirectory: URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .appendingPathComponent("../../../Sources/Metal")
            .standardizedFileURL
    }

    private func header(_ name: String) throws -> String {
        try String(contentsOf: metalDirectory.appendingPathComponent(name), encoding: .utf8)
    }

    /// The ordered field declarations of a top-level `struct <name> { … };`, with `//` comments and blank
    /// lines stripped and whitespace collapsed — i.e. the field list that determines byte layout.
    private func structFields(_ source: String, _ structName: String) -> [String] {
        guard let open = source.range(of: "struct \(structName) {"),
              let close = source.range(of: "};", range: open.upperBound..<source.endIndex) else {
            return []
        }
        return source[open.upperBound..<close.lowerBound]
            .components(separatedBy: "\n")
            .map { line -> String in
                let noComment = line.components(separatedBy: "//").first ?? line
                return noComment.split(whereSeparator: { $0 == " " || $0 == "\t" }).joined(separator: " ")
            }
            .filter { $0.hasSuffix(";") }
    }

    /// Bytes an MSL field declaration occupies in a uniform buffer. Only the types these structs use
    /// (`float4`, `float4x4`, and `[N]` arrays of them); returns nil for an unrecognised type so the test
    /// fails loudly rather than silently mis-summing a new type.
    private func fieldSize(_ field: String) -> Int? {
        let tokens = field.dropLast().split(separator: " ") // drop trailing ';'
        guard let type = tokens.first.map(String.init), let last = tokens.last.map(String.init) else { return nil }
        let base: Int
        switch type {
        case "float4x4": base = 64
        case "float4": base = 16
        default: return nil
        }
        var count = 1
        if let lb = last.firstIndex(of: "["), let rb = last.firstIndex(of: "]") {
            count = Int(last[last.index(after: lb)..<rb]) ?? -1
        }
        return count >= 1 ? base * count : nil
    }

    /// Byte offset of `fieldName` within a struct's ordered field list (sum of preceding field sizes).
    private func offset(of fieldName: String, in fields: [String]) -> Int? {
        var total = 0
        for field in fields {
            if field.contains(" \(fieldName);") || field.contains(" \(fieldName)[") { return total }
            guard let size = fieldSize(field) else { return nil }
            total += size
        }
        return nil
    }

    func testShaderMaterialFrameAtmosphereAliasStaysAligned() throws {
        let canonical = structFields(try header("AtomicLightingABI.h"), "FrameUniforms")
        let alias = structFields(try header("AtomicShaderMaterial.h"), "ShaderMaterialFrame")
        XCTAssertFalse(canonical.isEmpty, "FrameUniforms not found in AtomicLightingABI.h (the single source)")
        let canonicalOffset = try XCTUnwrap(offset(of: "atmosphereEnabledRadii", in: canonical),
            "could not compute atmosphereEnabledRadii offset in canonical FrameUniforms (new field type?)")
        let aliasOffset = try XCTUnwrap(offset(of: "atmosphereEnabledRadii", in: alias),
            "could not compute atmosphereEnabledRadii offset in ShaderMaterialFrame (new field type?)")
        XCTAssertEqual(canonicalOffset, aliasOffset,
            "ShaderMaterialFrame's atmosphere block (\(aliasOffset)B) no longer aligns with the canonical "
            + "FrameUniforms layout (\(canonicalOffset)B). A field was inserted ahead of the atmosphere block "
            + "without adjusting `_reservedForwardBlock[N]`; custom fragments would read the wrong bytes.")
    }
}

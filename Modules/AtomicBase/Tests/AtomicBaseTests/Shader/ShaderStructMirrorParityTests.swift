import XCTest
@testable import AtomicBase

/// Guards the hand-mirrored lighting-ABI structs against silent drift.
///
/// `FrameUniforms` and `MaterialUniforms` are the buffers the engine binds for every forward/surface
/// draw. They are declared *twice* in MSL — canonically in `ShaderCommon.h` (what the engine's own
/// shaders compile against) and mirrored in the public `AtomicSurfaceShader.h` (what host surface
/// shaders compile against). The two copies share one wire buffer, so any divergence reads garbage —
/// yet each is hand-edited, so adding a field to one and forgetting the other compiles clean and only
/// shows up as wrong pixels. (This is exactly how the parked atmosphere blob added `atmosphereOzone` to
/// one copy.) `ShaderDataTests` pins the *Swift* layout; these tests pin the *MSL copies against each
/// other*, which nothing else did.
///
/// The real fix is to single-source these structs into one shared header both include (a documented
/// follow-up); until then this is the cheap guard that turns the drift into a red test in review.
final class ShaderStructMirrorParityTests: XCTestCase {
    private var metalDirectory: URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .appendingPathComponent("../../../Sources/Metal")
            .standardizedFileURL
    }

    private func header(_ name: String) throws -> String {
        try String(contentsOf: metalDirectory.appendingPathComponent(name), encoding: .utf8)
    }

    // MARK: - Struct-body extraction

    /// The ordered field declarations of a top-level `struct <name> { … };`, with `//` comments and
    /// blank lines stripped and whitespace collapsed — i.e. the field list that determines byte layout.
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

    /// Bytes a single MSL field declaration occupies in a uniform buffer. Only the types these two
    /// structs actually use (`float4`, `float4x4`, and `[N]` arrays of them). Returns nil for an
    /// unrecognised type so the test fails loudly rather than silently mis-summing a new type.
    private func fieldSize(_ field: String) -> Int? {
        // "float4x4 shadowCascadeViewProj[4];" -> type "float4x4", count 4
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

    // MARK: - Tests

    func testFrameUniformsMirrorMatchesCanonical() throws {
        let canonical = structFields(try header("ShaderCommon.h"), "FrameUniforms")
        let mirror = structFields(try header("AtomicSurfaceShader.h"), "FrameUniforms")
        XCTAssertFalse(canonical.isEmpty, "FrameUniforms not found in ShaderCommon.h")
        XCTAssertEqual(canonical, mirror,
            "FrameUniforms drifted between ShaderCommon.h (canonical) and the AtomicSurfaceShader.h mirror. "
            + "Both share one wire buffer — a field added to one and not the other renders garbage. Update "
            + "both (or single-source them into one shared header).")
    }

    func testMaterialUniformsMirrorMatchesCanonical() throws {
        let canonical = structFields(try header("ShaderCommon.h"), "MaterialUniforms")
        let mirror = structFields(try header("AtomicSurfaceShader.h"), "MaterialUniforms")
        XCTAssertFalse(canonical.isEmpty, "MaterialUniforms not found in ShaderCommon.h")
        XCTAssertEqual(canonical, mirror,
            "MaterialUniforms drifted between ShaderCommon.h and the AtomicSurfaceShader.h mirror. Update both.")
    }

    /// `AtomicShaderMaterial.h` exposes a *third* view of the frame buffer: `ShaderMaterialFrame`, a lean
    /// alias for custom (non-surface) fragments that reads only the leading fields + the atmosphere block,
    /// aliasing the latter at its real byte offset via a `_reservedForwardBlock[N]` pad. If a field is
    /// inserted into the canonical `FrameUniforms` ahead of the atmosphere block without growing that pad,
    /// the alias silently reads the wrong bytes. Pin the two offsets equal.
    func testShaderMaterialFrameAtmosphereAliasStaysAligned() throws {
        let canonical = structFields(try header("ShaderCommon.h"), "FrameUniforms")
        let alias = structFields(try header("AtomicShaderMaterial.h"), "ShaderMaterialFrame")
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

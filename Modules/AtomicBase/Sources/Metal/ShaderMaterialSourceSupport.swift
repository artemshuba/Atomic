import Foundation

/// Support for hosts that compile a `ShaderMaterial` fragment from a source
/// string (`MTLDevice.makeLibrary(source:)`) instead of shipping a metallib.
/// String compilation has no include search path, so the public headers must
/// be textually inlined; this returns them ready to prepend, resolved from
/// the engine bundle (no drift against the engine the host actually links).
public enum ShaderMaterialSourceSupport {
    /// Errors loading the bundled shader-material headers.
    public enum HeaderError: Error, Equatable {
        /// The header resource is missing from the engine bundle.
        case headerMissing(String)
    }

    /// `AtomicSurfaceShader.h` with every `#include "Atomic….h"` recursively
    /// inlined (each bundled header once, in first-include order — the
    /// headers use `#pragma once`, which string compilation ignores).
    /// Prepend to a surface-shader fragment (one that fills `AtomicSurface`
    /// and returns `atomic_shade_surface`), replacing the fragment's own
    /// `#include "AtomicSurfaceShader.h"` line.
    public static func inlinedSurfaceShaderHeader() throws -> String {
        var inlined: Set<String> = []
        return try inlineIncludes(of: "AtomicSurfaceShader.h", alreadyInlined: &inlined)
    }

    /// `AtomicShaderMaterial.h` (includes inlined), for lean final-color
    /// fragments that don't use the engine's surface lighting.
    public static func shaderMaterialHeader() throws -> String {
        var inlined: Set<String> = []
        return try inlineIncludes(of: "AtomicShaderMaterial.h", alreadyInlined: &inlined)
    }

    private static func inlineIncludes(of name: String, alreadyInlined: inout Set<String>) throws -> String {
        guard alreadyInlined.insert(name).inserted else { return "" }
        let source = try header(name)
        var lines: [String] = []
        for line in source.components(separatedBy: "\n") {
            let trimmed = line.trimmingCharacters(in: .whitespaces)
            if trimmed.hasPrefix("#include \"Atomic"), trimmed.hasSuffix(".h\"") {
                let included = String(trimmed.dropFirst("#include \"".count).dropLast(1))
                lines.append(try inlineIncludes(of: included, alreadyInlined: &alreadyInlined))
            } else {
                lines.append(line)
            }
        }
        return lines.joined(separator: "\n")
    }

    private static func header(_ name: String) throws -> String {
        guard let url = Bundle.module.url(forResource: name, withExtension: nil) else {
            throw HeaderError.headerMissing(name)
        }
        return try String(contentsOf: url, encoding: .utf8)
    }
}

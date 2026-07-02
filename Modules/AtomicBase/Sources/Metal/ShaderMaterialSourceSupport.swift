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

    /// `AtomicSurfaceShader.h` with its `#include`s (`AtomicShaderMaterial.h`,
    /// `AtomicForwardShading.h`) inlined. Prepend to a surface-shader fragment
    /// (one that fills `AtomicSurface` and returns `atomic_shade_surface`),
    /// replacing the fragment's own `#include "AtomicSurfaceShader.h"` line.
    public static func inlinedSurfaceShaderHeader() throws -> String {
        var source = try header("AtomicSurfaceShader.h")
        source = source.replacingOccurrences(
            of: "#include \"AtomicShaderMaterial.h\"",
            with: try header("AtomicShaderMaterial.h")
        )
        source = source.replacingOccurrences(
            of: "#include \"AtomicForwardShading.h\"",
            with: try header("AtomicForwardShading.h")
        )
        return source
    }

    /// `AtomicShaderMaterial.h` alone, for lean final-color fragments that
    /// don't use the engine's surface lighting.
    public static func shaderMaterialHeader() throws -> String {
        try header("AtomicShaderMaterial.h")
    }

    private static func header(_ name: String) throws -> String {
        guard let url = Bundle.module.url(forResource: name, withExtension: nil) else {
            throw HeaderError.headerMissing(name)
        }
        return try String(contentsOf: url, encoding: .utf8)
    }
}

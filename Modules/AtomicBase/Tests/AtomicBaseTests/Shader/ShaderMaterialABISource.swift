import Foundation
import XCTest

/// Test helper: the public `AtomicShaderMaterial.h` source, with its intra-package `#include`s inlined.
///
/// A build-time host resolves those includes from the header include path, but `device.makeLibrary(source:)`
/// compiles a bare string with no search path, so tests that compile the header from a string must inline
/// the sibling headers it pulls in (currently the shared `AtomicAerialPerspective.h`). Centralized here so
/// every string-compile test stays in sync when the header's include set changes.
enum ShaderMaterialABISource {
    /// Absolute directory holding the engine's `.h`/`.metal` sources, relative to this test file.
    static func metalDirectory(file: StaticString = #filePath) -> URL {
        URL(fileURLWithPath: "\(file)")
            .deletingLastPathComponent()
            .appendingPathComponent("../../../Sources/Metal")
            .standardizedFileURL
    }

    /// `AtomicShaderMaterial.h` with its sibling package includes inlined, ready to prepend to a host
    /// fragment/kernel and hand to `device.makeLibrary(source:)`.
    static func header(file: StaticString = #filePath) throws -> String {
        let dir = metalDirectory(file: file)
        func read(_ name: String) throws -> String {
            try String(contentsOf: dir.appendingPathComponent(name), encoding: .utf8)
        }
        var source = try read("AtomicShaderMaterial.h")
        source = source.replacingOccurrences(
            of: "#include \"AtomicAerialPerspective.h\"", with: try read("AtomicAerialPerspective.h"))
        return source
    }

    /// `AtomicVertexShader.h` with its includes inlined, ready to prepend to a host vertex function.
    /// Includes the shader-material header it depends on, so this alone is a complete prefix.
    static func vertexHeader(file: StaticString = #filePath) throws -> String {
        let dir = metalDirectory(file: file)
        let source = try String(
            contentsOf: dir.appendingPathComponent("AtomicVertexShader.h"), encoding: .utf8)
        return source.replacingOccurrences(
            of: "#include \"AtomicShaderMaterial.h\"", with: try header(file: file))
    }

    /// `AtomicSurfaceShader.h` with its includes inlined (the lighting ABI, the shader-material header,
    /// panel models, forward shading and their dependencies. The aerial-perspective header uses
    /// an include guard to handle repeated expansion), ready to prepend to a host
    /// surface-shader fragment that declares `ATOMIC_SURFACE_LIGHTING_BINDINGS`.
    static func surfaceHeader(file: StaticString = #filePath) throws -> String {
        let dir = metalDirectory(file: file)
        func read(_ name: String) throws -> String {
            try String(contentsOf: dir.appendingPathComponent(name), encoding: .utf8)
        }
        var source = try read("AtomicSurfaceShader.h")
        source = source.replacingOccurrences(of: "#include \"AtomicLightingABI.h\"", with: try read("AtomicLightingABI.h"))
        source = source.replacingOccurrences(of: "#include \"AtomicShaderMaterial.h\"", with: try read("AtomicShaderMaterial.h"))
        source = source.replacingOccurrences(of: "#include \"AtomicForwardShading.h\"", with: try read("AtomicForwardShading.h"))
        source = source.replacingOccurrences(of: "#include \"AtomicSurfaceShadowRegions.h\"", with: try read("AtomicSurfaceShadowRegions.h"))
        source = source.replacingOccurrences(of: "#include \"AtomicPanelSurface.h\"", with: try read("AtomicPanelSurface.h"))
        source = source.replacingOccurrences(of: "#include \"AtomicAerialPerspective.h\"", with: try read("AtomicAerialPerspective.h"))
        return source
    }
}

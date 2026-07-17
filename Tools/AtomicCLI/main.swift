//
//  main.swift
//  AtomicCLI — the `atomic` umbrella diagnostics CLI.
//
//  Created by Artem Shuba on 17/07/2025.
//

import AtomicBase
import Foundation

@main
enum AtomicCLI {
    @MainActor
    static func main() async {
        let arguments = Array(CommandLine.arguments.dropFirst())
        guard let command = arguments.first else {
            printUsage()
            exit(2)
        }
        switch command {
        case "inspect-world":
            await runInspectWorld(Array(arguments.dropFirst()))
        case "graph":
            await runGraph(Array(arguments.dropFirst()))
        case "capabilities":
            runCapabilities(Array(arguments.dropFirst()))
        case "-h", "--help", "help":
            printUsage()
            exit(0)
        default:
            fail("unknown command '\(command)'", code: 2)
        }
    }

    // MARK: - inspect-world

    @MainActor
    private static func runInspectWorld(_ arguments: [String]) async {
        var path: String?
        var world = "authoring"
        var detail = InspectionDetail.standard
        var nameGlobs: [String] = []
        var requiredComponents: [String] = []
        var limit: Int?
        var pretty = true
        var connect: String?
        var token: String?

        var index = 0
        while index < arguments.count {
            let argument = arguments[index]
            func value() -> String? {
                index += 1
                return index < arguments.count ? arguments[index] : nil
            }
            switch argument {
            case "--world": world = value() ?? world
            case "--detail":
                if let raw = value(), let parsed = InspectionDetail(rawValue: raw) { detail = parsed }
                else { fail("invalid --detail (ids|summary|standard|full)", code: 2) }
            case "--name": if let glob = value() { nameGlobs.append(glob) }
            case "--has": if let component = value() { requiredComponents.append(component) }
            case "--limit":
                if let raw = value(), let parsed = Int(raw) { limit = parsed }
                else { fail("invalid --limit (integer)", code: 2) }
            case "--connect": connect = value() ?? "auto"
            case "--token": token = value()
            case "--compact": pretty = false
            case "--json": break // JSON is the only output; accepted for symmetry
            default:
                if argument.hasPrefix("--") { fail("unknown option '\(argument)'", code: 2) }
                else if path == nil { path = argument }
                else { fail("unexpected argument '\(argument)'", code: 2) }
            }
            index += 1
        }

        // Attached mode: talk to a running host's diagnostics endpoint instead of loading offline.
        if let connect {
            var request: [String: Any] = ["op": "inspect-world", "world": world, "detail": detail.rawValue]
            if !nameGlobs.isEmpty { request["name"] = nameGlobs }
            if !requiredComponents.isEmpty { request["has"] = requiredComponents }
            if let limit { request["limit"] = limit }
            runConnected(request: request, connect: connect, token: token, pretty: pretty)
        }

        guard let path else {
            fail("usage: atomic inspect-world <path.atomicproject|path.ascene> [--world authoring|render] [--detail ...] [--name <glob>]... [--has <component>]... [--limit N] [--compact]", code: 2)
        }

        let loaded: OfflineSceneLoader.Loaded
        do {
            loaded = try await OfflineSceneLoader.load(path: path)
        } catch {
            fail("\(error)", code: 3)
        }

        let filter = AuthoringWorldFilter(nameGlobs: nameGlobs, requiredComponents: requiredComponents, limit: limit)
        let payload: [String: Any]
        switch world {
        case "authoring":
            payload = AuthoringWorldInspector.inspect(scene: loaded.scene, sourcePath: loaded.sceneURL.lastPathComponent, detail: detail, filter: filter)
        case "render":
            guard let cameraNode = loaded.scene.activeCamera,
                  let camera = cameraNode.getComponent(CameraComponent.self) else {
                fail("--world render needs an active camera in the scene", code: 3)
            }
            let snapshot = RenderFrameSnapshot.make(scene: loaded.scene, camera: camera)
            payload = RenderSnapshotInspector.inspect(snapshot: snapshot, sourcePath: loaded.sceneURL.lastPathComponent, detail: detail, filter: filter)
        default:
            fail("invalid --world (authoring|render)", code: 2)
        }

        do {
            let data = try DiagnosticJSON.data(payload, pretty: pretty)
            FileHandle.standardOutput.write(data)
            FileHandle.standardOutput.write(Data("\n".utf8))
        } catch {
            fail("failed to encode payload: \(error)", code: 1)
        }
        exit(0)
    }

    // MARK: - graph render

    @MainActor
    private static func runGraph(_ arguments: [String]) async {
        guard arguments.first == "render" else {
            fail("usage: atomic graph render <path.atomicproject|path.ascene> [--width N] [--height N] [--compact]", code: 2)
        }

        var path: String?
        var width = 640
        var height = 360
        var pretty = true
        var connect: String?
        var token: String?

        var index = 1
        while index < arguments.count {
            let argument = arguments[index]
            func value() -> String? {
                index += 1
                return index < arguments.count ? arguments[index] : nil
            }
            switch argument {
            case "--width": if let raw = value(), let parsed = Int(raw), parsed > 0 { width = parsed } else { fail("invalid --width", code: 2) }
            case "--height": if let raw = value(), let parsed = Int(raw), parsed > 0 { height = parsed } else { fail("invalid --height", code: 2) }
            case "--connect": connect = value() ?? "auto"
            case "--token": token = value()
            case "--compact": pretty = false
            case "--json": break
            default:
                if argument.hasPrefix("--") { fail("unknown option '\(argument)'", code: 2) }
                else if path == nil { path = argument }
                else { fail("unexpected argument '\(argument)'", code: 2) }
            }
            index += 1
        }

        // Attached mode: capture the running host's live viewport frame graph.
        if let connect {
            runConnected(request: ["op": "graph-render"], connect: connect, token: token, pretty: pretty)
        }

        guard let path else {
            fail("usage: atomic graph render <path.atomicproject|path.ascene> [--width N] [--height N] [--compact]", code: 2)
        }

        let loaded: OfflineSceneLoader.Loaded
        do {
            loaded = try await OfflineSceneLoader.load(path: path)
        } catch {
            fail("\(error)", code: 3)
        }

        guard let cameraNode = loaded.scene.activeCamera else {
            fail("graph render needs an active camera in the scene", code: 3)
        }

        // An offscreen capture is not the live viewport graph; it is one real compiled frame graph.
        let renderer: MetalRenderer
        do {
            renderer = try MetalRenderer()
        } catch {
            fail("no Metal renderer available: \(error)", code: 3)
        }
        renderer.applySceneRenderSettings(loaded.scene.renderSettings)
        renderer.armRenderGraphInspectionCapture()
        _ = await renderer.renderAccumulatedImage(scene: loaded.scene, camera: cameraNode, size: CGSize(width: width, height: height), frames: 1)

        guard let snapshot = renderer.takeRenderGraphInspection() else {
            fail("no frame graph was compiled (offscreen render did not run)", code: 3)
        }

        do {
            let data = try RenderGraphInspector.inspectJSON(
                snapshot,
                sourcePath: loaded.sceneURL.lastPathComponent,
                state: "completed",
                backend: "metal",
                path: "offscreenRaster",
                viewport: (width, height),
                pretty: pretty
            )
            FileHandle.standardOutput.write(data)
            FileHandle.standardOutput.write(Data("\n".utf8))
        } catch {
            fail("failed to encode payload: \(error)", code: 1)
        }
        exit(0)
    }

    // MARK: - attached (--connect)

    /// Resolves the socket + token, sends `request` to a running host's diagnostics endpoint, and
    /// prints the response. `connect` is `"auto"` (read the discovery file) or an explicit socket path
    /// (token from `--token` or `ATOMIC_DIAGNOSTICS_TOKEN`). Always exits.
    private static func runConnected(request: [String: Any], connect: String, token: String?, pretty: Bool) -> Never {
        let socketPath: String
        let resolvedToken: String
        if connect == "auto" {
            guard let descriptor = DiagnosticsEndpointDiscovery.read() else {
                fail("no diagnostics endpoint advertised (\(DiagnosticsEndpointDiscovery.defaultDiscoveryPath) missing); is the host's Developer Diagnostics enabled?", code: 3)
            }
            socketPath = descriptor.socketPath
            resolvedToken = descriptor.token
        } else {
            socketPath = connect
            guard let explicit = token ?? ProcessInfo.processInfo.environment["ATOMIC_DIAGNOSTICS_TOKEN"] else {
                fail("--connect <path> needs a token (--token or ATOMIC_DIAGNOSTICS_TOKEN)", code: 2)
            }
            resolvedToken = explicit
        }

        let requestData: Data
        do {
            requestData = try JSONSerialization.data(withJSONObject: request, options: [])
        } catch {
            fail("could not encode request: \(error)", code: 1)
        }

        let responseData: Data
        do {
            responseData = try DiagnosticsClient.send(request: requestData, toSocketPath: socketPath, token: resolvedToken)
        } catch {
            fail("\(error)", code: 3)
        }

        // Re-pretty the response for humans unless --compact; the endpoint sends compact JSON.
        var output = responseData
        if pretty, let object = try? JSONSerialization.jsonObject(with: responseData),
           let repretty = try? JSONSerialization.data(withJSONObject: object, options: [.prettyPrinted, .sortedKeys]) {
            output = repretty
        }
        FileHandle.standardOutput.write(output)
        FileHandle.standardOutput.write(Data("\n".utf8))

        // Exit 1 if the endpoint returned an error object, else 0.
        let isError = (try? JSONSerialization.jsonObject(with: responseData) as? [String: Any])?["error"] != nil
        exit(isError ? 1 : 0)
    }

    // MARK: - capabilities

    private static func runCapabilities(_ arguments: [String]) {
        let pretty = !arguments.contains("--compact")
        do {
            let data = try DiagnosticsCLICapabilities.manifestJSON(pretty: pretty)
            FileHandle.standardOutput.write(data)
            FileHandle.standardOutput.write(Data("\n".utf8))
        } catch {
            fail("failed to encode capabilities: \(error)", code: 1)
        }
        exit(0)
    }

    // MARK: - Helpers

    private static func printUsage() {
        let text = """
        atomic — Atomic read-only diagnostics CLI

        Commands:
          inspect-world <path> [--world authoring|render] [--detail ids|summary|standard|full]
                               [--name <glob>]... [--has <component>]... [--limit N] [--compact]
          inspect-world --connect auto|<socket> [--world ...] [--token T] [...]
              Inspect a loaded scene's authoring hierarchy, or the render-world frame snapshot.
              With --connect, query a running host's live scene instead of loading <path> offline.
              Emits one atomic.world-inspection@1 JSON object on stdout; logs on stderr.

          graph render <path> [--width N] [--height N] [--compact]
          graph render --connect auto|<socket> [--token T]
              Compile one offscreen frame graph for the scene and inspect it (passes, culling,
              resource lifetimes/aliasing, edges). Emits one atomic.render-graph@1 JSON object.
              Requires a Metal device and an active camera; this is an offscreen capture, not the
              live viewport graph.

          capabilities [--compact]
              List the commands actually implemented in this checkout as an atomic.cli-capabilities@1
              JSON manifest (paths, intent tags, schemas, options, runnable argv examples).

        Exit codes: 0 ok · 1 encoding error · 2 usage error · 3 input/renderer/scene unavailable
        """
        FileHandle.standardError.write(Data((text + "\n").utf8))
    }

    private static func fail(_ message: String, code: Int32) -> Never {
        FileHandle.standardError.write(Data(("atomic: " + message + "\n").utf8))
        exit(code)
    }
}

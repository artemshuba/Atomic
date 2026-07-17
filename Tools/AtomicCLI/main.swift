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
            case "--compact": pretty = false
            case "--json": break // JSON is the only output; accepted for symmetry
            default:
                if argument.hasPrefix("--") { fail("unknown option '\(argument)'", code: 2) }
                else if path == nil { path = argument }
                else { fail("unexpected argument '\(argument)'", code: 2) }
            }
            index += 1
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

    // MARK: - Helpers

    private static func printUsage() {
        let text = """
        atomic — Atomic read-only diagnostics CLI

        Commands:
          inspect-world <path> [--world authoring|render] [--detail ids|summary|standard|full]
                               [--name <glob>]... [--has <component>]... [--limit N] [--compact]
              Inspect a loaded scene's authoring hierarchy, or the render-world frame snapshot.
              Emits one atomic.world-inspection@1 JSON object on stdout; logs on stderr.

        Exit codes: 0 ok · 1 encoding error · 2 usage error · 3 input/scene unavailable
        """
        FileHandle.standardError.write(Data((text + "\n").utf8))
    }

    private static func fail(_ message: String, code: Int32) -> Never {
        FileHandle.standardError.write(Data(("atomic: " + message + "\n").utf8))
        exit(code)
    }
}

import AtomicCollisionEvidence
import Darwin
import Foundation

private enum CommandLineError: Error, LocalizedError {
    case usage(String)

    var errorDescription: String? {
        switch self {
        case .usage(let reason):
            return "\(reason)\nusage: atomic-collision-global-mesh-evidence-check --mesh C3.json --output REPORT.json [--require-separated]"
        }
    }
}

private struct Arguments {
    let meshURL: URL
    let outputURL: URL
    let requireSeparated: Bool

    static func parse(_ values: [String]) throws -> Arguments {
        var meshPath: String?
        var outputPath: String?
        var requireSeparated = false
        var index = 0
        while index < values.count {
            let argument = values[index]
            switch argument {
            case "--mesh":
                meshPath = try uniquePathValue(
                    option: argument,
                    existing: meshPath,
                    values: values,
                    index: &index
                )
            case "--output":
                outputPath = try uniquePathValue(
                    option: argument,
                    existing: outputPath,
                    values: values,
                    index: &index
                )
            case "--require-separated":
                guard !requireSeparated else {
                    throw CommandLineError.usage(
                        "--require-separated may be supplied only once"
                    )
                }
                requireSeparated = true
            default:
                throw CommandLineError.usage("unknown or duplicate argument: \(argument)")
            }
            index += 1
        }
        guard let meshPath else {
            throw CommandLineError.usage("missing required --mesh")
        }
        guard let outputPath else {
            throw CommandLineError.usage("missing required --output")
        }
        return Arguments(
            meshURL: URL(fileURLWithPath: meshPath),
            outputURL: URL(fileURLWithPath: outputPath),
            requireSeparated: requireSeparated
        )
    }

    private static func uniquePathValue(
        option: String,
        existing: String?,
        values: [String],
        index: inout Int
    ) throws -> String {
        guard existing == nil else {
            throw CommandLineError.usage("\(option) may be supplied only once")
        }
        index += 1
        guard index < values.count,
              !values[index].hasPrefix("--") else {
            throw CommandLineError.usage("\(option) requires one path value")
        }
        return values[index]
    }
}

@main
private enum AtomicCollisionGlobalMeshEvidenceCheck {
    static func main() {
        do {
            let arguments = try Arguments.parse(Array(CommandLine.arguments.dropFirst()))
            let report = try AtomicCollisionGlobalMeshEvidenceConsumer.run(
                meshURL: arguments.meshURL,
                outputURL: arguments.outputURL,
                options: AtomicCollisionGlobalMeshEvidenceOptions(
                    requireSeparated: arguments.requireSeparated
                )
            )
            print(AtomicCollisionGlobalMeshEvidenceConsumer.humanSummary(report))
            print("AtomicCollision global bind-mesh report written: \(arguments.outputURL.path)")
        } catch {
            writeStandardError(
                (error as? LocalizedError)?.errorDescription ?? String(describing: error)
            )
            Darwin.exit(1)
        }
    }

    private static func writeStandardError(_ message: String) {
        guard let data = ("error: " + message + "\n").data(using: .utf8) else { return }
        FileHandle.standardError.write(data)
    }
}

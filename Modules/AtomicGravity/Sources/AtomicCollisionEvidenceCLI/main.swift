import AtomicCollisionEvidence
import Darwin
import Foundation

private enum CommandLineError: Error, LocalizedError {
    case usage(String)

    var errorDescription: String? {
        switch self {
        case .usage(let reason):
            return "\(reason)\nusage: atomic-collision-evidence-check [--contact-tolerance METERS] [--require-separated] [--output PATH] INPUT.json"
        }
    }
}

private struct Arguments {
    let inputURL: URL
    let outputURL: URL?
    let contactTolerance: Float
    let requireSeparated: Bool

    static func parse(_ values: [String]) throws -> Arguments {
        var inputPath: String?
        var outputPath: String?
        var tolerance: Float = 0
        var toleranceWasSet = false
        var requireSeparated = false
        var index = 0
        while index < values.count {
            let argument = values[index]
            switch argument {
            case "--require-separated":
                guard !requireSeparated else {
                    throw CommandLineError.usage("--require-separated may be supplied only once")
                }
                requireSeparated = true
            case "--output":
                index += 1
                guard index < values.count,
                      !values[index].hasPrefix("-"),
                      outputPath == nil else {
                    throw CommandLineError.usage("--output requires one unique path")
                }
                outputPath = values[index]
            case "--contact-tolerance":
                index += 1
                guard !toleranceWasSet,
                      index < values.count,
                      let parsed = Double(values[index]),
                      parsed.isFinite,
                      parsed >= 0 else {
                    throw CommandLineError.usage(
                        "--contact-tolerance requires a finite nonnegative number"
                    )
                }
                let converted = Float(parsed)
                guard converted.isFinite else {
                    throw CommandLineError.usage(
                        "--contact-tolerance is not representable as a finite Float"
                    )
                }
                tolerance = converted
                toleranceWasSet = true
            case "--input":
                index += 1
                guard index < values.count,
                      !values[index].hasPrefix("-"),
                      inputPath == nil else {
                    throw CommandLineError.usage("--input requires one unique path")
                }
                inputPath = values[index]
            default:
                guard !argument.hasPrefix("-"), inputPath == nil else {
                    throw CommandLineError.usage("unknown or duplicate argument: \(argument)")
                }
                inputPath = argument
            }
            index += 1
        }
        guard let inputPath else {
            throw CommandLineError.usage("missing producer evidence input")
        }
        return Arguments(
            inputURL: URL(fileURLWithPath: inputPath),
            outputURL: outputPath.map { URL(fileURLWithPath: $0) },
            contactTolerance: tolerance,
            requireSeparated: requireSeparated
        )
    }
}

@main
private enum AtomicCollisionEvidenceCheck {
    static func main() {
        do {
            let arguments = try Arguments.parse(Array(CommandLine.arguments.dropFirst()))
            let options = try AtomicCollisionEvidenceOptions(
                contactTolerance: arguments.contactTolerance,
                requireSeparated: arguments.requireSeparated
            )
            let report = try AtomicCollisionEvidenceConsumer.replay(
                inputURL: arguments.inputURL,
                options: options
            )
            if let outputURL = arguments.outputURL {
                try AtomicCollisionEvidenceConsumer.writeAtomically(report, to: outputURL)
                print("AtomicCollision evidence report written: \(outputURL.path)")
            } else {
                print(AtomicCollisionEvidenceConsumer.humanSummary(report))
            }
        } catch {
            writeStandardError((error as? LocalizedError)?.errorDescription ?? String(describing: error))
            Darwin.exit(1)
        }
    }

    private static func writeStandardError(_ message: String) {
        guard let data = ("error: " + message + "\n").data(using: .utf8) else { return }
        FileHandle.standardError.write(data)
    }
}

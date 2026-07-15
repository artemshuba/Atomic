import AtomicCollisionEvidence
import Darwin
import Foundation

private enum CommandLineError: Error, LocalizedError {
    case usage(String)

    var errorDescription: String? {
        switch self {
        case .usage(let reason):
            return "\(reason)\nusage: atomic-collision-geometry-evidence-check --baseline LEGACY.json --candidates PIECEWISE.json --output REPORT.json [--contact-tolerance METERS] [--require-separated]"
        }
    }
}

private struct Arguments {
    let baselineURL: URL
    let candidatesURL: URL
    let outputURL: URL
    let contactTolerance: Float
    let requireSeparated: Bool

    static func parse(_ values: [String]) throws -> Arguments {
        var baselinePath: String?
        var candidatesPath: String?
        var outputPath: String?
        var tolerance: Float = 0
        var toleranceWasSet = false
        var requireSeparated = false
        var index = 0
        while index < values.count {
            let argument = values[index]
            switch argument {
            case "--baseline":
                baselinePath = try uniquePathValue(
                    option: argument,
                    existing: baselinePath,
                    values: values,
                    index: &index
                )
            case "--candidates":
                candidatesPath = try uniquePathValue(
                    option: argument,
                    existing: candidatesPath,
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
            case "--contact-tolerance":
                guard !toleranceWasSet else {
                    throw CommandLineError.usage("--contact-tolerance may be supplied only once")
                }
                index += 1
                guard index < values.count,
                      !values[index].hasPrefix("--"),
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
            case "--require-separated":
                guard !requireSeparated else {
                    throw CommandLineError.usage("--require-separated may be supplied only once")
                }
                requireSeparated = true
            default:
                throw CommandLineError.usage("unknown or duplicate argument: \(argument)")
            }
            index += 1
        }
        guard let baselinePath else {
            throw CommandLineError.usage("missing required --baseline")
        }
        guard let candidatesPath else {
            throw CommandLineError.usage("missing required --candidates")
        }
        guard let outputPath else {
            throw CommandLineError.usage("missing required --output")
        }
        return Arguments(
            baselineURL: URL(fileURLWithPath: baselinePath),
            candidatesURL: URL(fileURLWithPath: candidatesPath),
            outputURL: URL(fileURLWithPath: outputPath),
            contactTolerance: tolerance,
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
              !values[index].hasPrefix("-") else {
            throw CommandLineError.usage("\(option) requires one path value")
        }
        return values[index]
    }
}

@main
private enum AtomicCollisionGeometryEvidenceCheck {
    static func main() {
        do {
            let arguments = try Arguments.parse(Array(CommandLine.arguments.dropFirst()))
            let options = try AtomicCollisionGeometryEvidenceOptions(
                contactTolerance: arguments.contactTolerance,
                requireSeparated: arguments.requireSeparated
            )
            let report = try AtomicCollisionGeometryEvidenceConsumer.replay(
                baselineURL: arguments.baselineURL,
                candidatesURL: arguments.candidatesURL,
                options: options
            )
            try AtomicCollisionGeometryEvidenceConsumer.writeAtomically(
                report,
                to: arguments.outputURL
            )
            print(AtomicCollisionGeometryEvidenceConsumer.humanSummary(report))
            print("AtomicCollision bind geometry report written: \(arguments.outputURL.path)")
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

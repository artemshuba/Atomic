import Foundation

struct WorkloadOptions {
    let output: URL
    let offscreenOnly: Bool
    let frames: Int
    let profile: PlanetaryProfile

    enum Invalid: Error { case arguments }

    init(arguments: [String]) throws {
        guard arguments.count.isMultiple(of: 2) else { throw Invalid.arguments }
        var options: [String: String] = [:]
        for index in stride(from: 0, to: arguments.count, by: 2) {
            let key = arguments[index]
            guard ["--output", "--offscreen-output", "--frames", "--profile"].contains(key), options[key] == nil else {
                throw Invalid.arguments
            }
            options[key] = arguments[index + 1]
        }
        guard (options["--output"] != nil) != (options["--offscreen-output"] != nil),
              let path = options["--output"] ?? options["--offscreen-output"], !path.isEmpty,
              let frames = Int(options["--frames"] ?? "10000"), (100...100_000).contains(frames),
              let profile = PlanetaryProfile(rawValue: options["--profile"] ?? "minimum") else { throw Invalid.arguments }
        output = URL(fileURLWithPath: path)
        offscreenOnly = options["--offscreen-output"] != nil
        self.frames = frames
        self.profile = profile
    }
}

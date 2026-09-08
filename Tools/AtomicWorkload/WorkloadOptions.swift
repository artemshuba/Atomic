import Foundation
import AtomicBase

enum WorkloadKind: String { case planetary, dense, interior }

struct WorkloadAssets {
    var planetary: PlanetaryAssets? = nil
    var interior: InteriorAssets? = nil
}

struct WorkloadOptions {
    let output: URL
    let offscreenOnly: Bool
    let frames: Int
    let profile: PlanetaryProfile
    let workload: WorkloadKind
    let denseScenario: DenseScenario

    var profileID: String { workload == .planetary ? profile.rawValue : workload == .dense ? denseScenario.rawValue : "textured-room" }
    var preferredFPS: Int { workload == .planetary ? 120 : 60 }
    var configuration: RenderConfiguration {
        var value = RenderConfiguration()
        if workload == .dense && denseScenario == .lights { value.shadowSettings.maxPointShadowLights = 16 }
        return value
    }

    @MainActor
    func prepareAssets() async throws -> WorkloadAssets {
        switch workload {
        case .planetary: return WorkloadAssets(planetary: await PlanetaryAssets.prepare(for: profile))
        case .dense: return WorkloadAssets()
        case .interior:
            return WorkloadAssets(interior: try await InteriorAssets.prepare(
                at: output.deletingPathExtension().appendingPathExtension("assets")))
        }
    }

    @MainActor func makeFixture(renderer: MetalRenderer, assets: WorkloadAssets) throws -> any WorkloadFixture {
        switch workload {
        case .dense: return try DenseFixture(scenario: denseScenario, renderer: renderer)
        case .planetary: return try PlanetaryFixture(renderer: renderer, profile: profile, assets: assets.planetary)
        case .interior:
            guard let interior = assets.interior else { throw Invalid.arguments }
            return try InteriorFixture(assets: interior)
        }
    }

    enum Invalid: Error { case arguments }

    init(arguments: [String]) throws {
        guard arguments.count.isMultiple(of: 2) else { throw Invalid.arguments }
        var options: [String: String] = [:]
        for index in stride(from: 0, to: arguments.count, by: 2) {
            let key = arguments[index]
            guard ["--output", "--offscreen-output", "--frames", "--profile", "--workload", "--scenario"].contains(key), options[key] == nil else {
                throw Invalid.arguments
            }
            options[key] = arguments[index + 1]
        }
        guard (options["--output"] != nil) != (options["--offscreen-output"] != nil),
              let path = options["--output"] ?? options["--offscreen-output"], !path.isEmpty,
              let frames = Int(options["--frames"] ?? "10000"), (100...100_000).contains(frames),
              let profile = PlanetaryProfile(rawValue: options["--profile"] ?? "minimum"),
              let workload = WorkloadKind(rawValue: options["--workload"] ?? "planetary"),
              let scenario = DenseScenario(rawValue: options["--scenario"] ?? "parked"),
              workload == .dense || options["--scenario"] == nil,
              workload == .planetary || options["--profile"] == nil else { throw Invalid.arguments }
        output = URL(fileURLWithPath: path)
        offscreenOnly = options["--offscreen-output"] != nil
        self.frames = frames
        self.profile = profile
        self.workload = workload
        denseScenario = scenario
    }
}

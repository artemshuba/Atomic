import Foundation
import AtomicBase
import AtomicStreamGrid

enum WorkloadKind: String { case planetary, dense, interior, assembly, classic, streaming }

struct WorkloadAssets {
    var planetary: PlanetaryAssets? = nil
    var interior: InteriorAssets? = nil
    var classic: ClassicAssets? = nil
    var streaming: StreamGridAssets? = nil
}

struct WorkloadOptions {
    let output: URL
    let offscreenOnly: Bool
    let countersOnly: Bool
    let frames: Int
    let profile: PlanetaryProfile
    let workload: WorkloadKind
    let denseScenario: DenseScenario
    let assemblyScenario: AssemblyScenario
    let classicScenario: ClassicScenario
    let streamingScenario: StreamingScenario

    var profileID: String {
        switch workload {
        case .planetary: profile.rawValue
        case .dense: denseScenario.rawValue
        case .interior: "textured-room"
        case .assembly: assemblyScenario.rawValue
        case .classic: classicScenario.rawValue
        case .streaming: streamingScenario.rawValue
        }
    }
    var preferredFPS: Int { workload == .planetary ? 120 : 60 }
    var configuration: RenderConfiguration {
        var value = RenderConfiguration()
        if workload == .dense && denseScenario == .lights { value.shadowSettings.maxPointShadowLights = 16 }
        if workload == .assembly { value.shadowSettings.isEnabled = assemblyScenario.shadows }
        if workload == .classic { value.shadowSettings.isEnabled = false }
        return value
    }

    @MainActor
    func prepareAssets() async throws -> WorkloadAssets {
        switch workload {
        case .planetary: return WorkloadAssets(planetary: await PlanetaryAssets.prepare(for: profile))
        case .dense, .assembly: return WorkloadAssets()
        case .interior:
            return WorkloadAssets(interior: try await InteriorAssets.prepare(
                at: output.deletingPathExtension().appendingPathExtension("assets")))
        case .classic:
            return WorkloadAssets(classic: try await ClassicAssets.prepare(
                at: output.deletingPathExtension().appendingPathExtension("assets")))
        case .streaming:
            // Generated once per configuration into the shared cache and reused on later runs.
            return WorkloadAssets(streaming: try await Task.detached(priority: .userInitiated) {
                try StreamGridAssets.prepare(configuration: .full)
            }.value)
        }
    }

    @MainActor func makeFixture(renderer: MetalRenderer, assets: WorkloadAssets) throws -> any WorkloadFixture {
        switch workload {
        case .dense: return try DenseFixture(scenario: denseScenario, renderer: renderer)
        case .assembly: return AssemblyFixture(scenario: assemblyScenario)
        case .classic:
            guard let classic = assets.classic else { throw Invalid.arguments }
            return try ClassicFixture(scenario: classicScenario, assets: classic)
        case .planetary: return try PlanetaryFixture(renderer: renderer, profile: profile, assets: assets.planetary)
        case .interior:
            guard let interior = assets.interior else { throw Invalid.arguments }
            return try InteriorFixture(assets: interior)
        case .streaming:
            guard let streaming = assets.streaming else { throw Invalid.arguments }
            return StreamingFixture(scenario: streamingScenario, assets: streaming, renderer: renderer)
        }
    }

    enum Invalid: Error { case arguments }

    init(arguments: [String]) throws {
        guard arguments.count.isMultiple(of: 2) else { throw Invalid.arguments }
        var options: [String: String] = [:]
        for index in stride(from: 0, to: arguments.count, by: 2) {
            let key = arguments[index]
            guard ["--output", "--offscreen-output", "--counter-output", "--frames", "--profile", "--workload", "--scenario"].contains(key), options[key] == nil else {
                throw Invalid.arguments
            }
            options[key] = arguments[index + 1]
        }
        guard ["--output", "--offscreen-output", "--counter-output"].filter({ options[$0] != nil }).count == 1,
              let path = options["--output"] ?? options["--offscreen-output"] ?? options["--counter-output"], !path.isEmpty,
              let frames = Int(options["--frames"] ?? "10000"), (100...100_000).contains(frames),
              let profile = PlanetaryProfile(rawValue: options["--profile"] ?? "minimum"),
              let workload = WorkloadKind(rawValue: options["--workload"] ?? "planetary"),
              let scenario = DenseScenario(rawValue: workload == .dense ? options["--scenario"] ?? "parked" : "parked"),
              let assembly = AssemblyScenario(rawValue: workload == .assembly ? options["--scenario"] ?? "unique" : "unique"),
              let classic = ClassicScenario(rawValue: workload == .classic ? options["--scenario"] ?? "parked" : "parked"),
              let streaming = StreamingScenario(rawValue: workload == .streaming ? options["--scenario"] ?? "naive" : "naive"),
              workload == .dense || workload == .assembly || workload == .classic || workload == .streaming
                || options["--scenario"] == nil,
              workload == .planetary || options["--profile"] == nil else { throw Invalid.arguments }
        output = URL(fileURLWithPath: path)
        countersOnly = options["--counter-output"] != nil
        offscreenOnly = options["--offscreen-output"] != nil || countersOnly
        self.frames = frames
        self.profile = profile
        self.workload = workload
        denseScenario = scenario
        assemblyScenario = assembly
        classicScenario = classic
        streamingScenario = streaming
    }
}

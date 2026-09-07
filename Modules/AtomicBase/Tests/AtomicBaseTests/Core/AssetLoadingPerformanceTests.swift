import Darwin
import MetalKit
import QuartzCore
import XCTest
@testable import AtomicBase

/// Opt-in Release import measurements. Prepare fixtures in a separate process before measuring
/// memory: process high-water RSS includes everything since launch. No timing thresholds on CI.
@MainActor
final class AssetLoadingPerformanceTests: XCTestCase {
    func testImportResponsivenessAndMemory() async throws {
        let env = ProcessInfo.processInfo.environment
        try XCTSkipUnless(env["ATOMIC_ASSET_PERF"] == "1", "Set ATOMIC_ASSET_PERF=1 for Release import measurements")
        try requireRelease()
        let directory = URL(fileURLWithPath: env["ATOMIC_ASSET_PERF_FIXTURES"] ?? "/tmp/atomic-import-fixtures")
        if env["ATOMIC_ASSET_PERF_PREPARE"] == "1" {
            try prepareFixtures(in: directory)
            return
        }
        let fixture = env["ATOMIC_ASSET_PERF_FIXTURE"] ?? "inline"
        let mode = env["ATOMIC_ASSET_PERF_MODE"] ?? "runtime"
        let url = directory.appendingPathComponent(fixture == "modelio" ? "model.obj" : "\(fixture).ascene")
        let renderer = try XCTUnwrap(ImportMeasurementRenderer())
        let resources = AssetRegistry(loaders: [AtomicSceneAssetLoader(), AtomicMeshAssetLoader(),
                                                AtomicMaterialAssetLoader(), ModelIOSceneAssetLoader()])
        let runtime = try SceneRuntime(renderer: renderer, resources: resources)
        var result = try await measureImport(runtime: runtime, resources: resources, url: url,
                                             fixture: fixture, mode: mode)
        // This helper has returned, so its product and private scene are now out of scope.
        try await Task.sleep(for: .milliseconds(100))
        result["rss_all_import_values_released_bytes"] = residentBytes()
        var finalUsage = rusage()
        getrusage(RUSAGE_SELF, &finalUsage)
        result["process_high_water_rss_bytes_after_all_cleanup"] = finalUsage.ru_maxrss
        let output = env["ATOMIC_ASSET_PERF_RESULT"] ?? "/tmp/atomic-import.json"
        try JSONSerialization.data(withJSONObject: result, options: [.prettyPrinted, .sortedKeys])
            .write(to: URL(fileURLWithPath: output), options: .atomic)
        print("Import performance report: \(output)")
    }

    private func measureImport(runtime: SceneRuntime, resources: AssetRegistry, url: URL,
                               fixture: String, mode: String) async throws -> [String: Any] {
        let containmentRoot = ProcessInfo.processInfo.environment["ATOMIC_ASSET_PERF_CONTAINED"] == "1"
            ? url.deletingLastPathComponent() : nil
        let memoryBefore = residentBytes()
        let heartbeat = ImportHeartbeat()
        let ticker = Task { await heartbeat.run() }
        await Task.yield()
        let start = CACurrentMediaTime()
        let product: SceneBuildProduct
        switch mode {
        case "legacy": product = SceneBuildProduct(sceneAsset: try await runtime.loadSceneAsset(at: url, referenceContainmentRootURL: containmentRoot))
        case "value": product = try await runtime.buildSceneProduct(at: url, referenceContainmentRootURL: containmentRoot).value()
        case "runtime": product = try await runtime.loadSceneBuildProduct(at: url, referenceContainmentRootURL: containmentRoot)
        default: throw NSError(domain: "Unknown import measurement mode", code: 1)
        }
        let prepared = CACurrentMediaTime()
        heartbeat.sample()
        let preparationGaps = heartbeat.gaps
        heartbeat.gaps.removeAll(keepingCapacity: true)
        let memoryPrepared = residentBytes()
        var scene: Scene? = try await runtime.makeScene(from: product, commitOptions: .responsive)
        let committed = CACurrentMediaTime()
        heartbeat.sample()
        let commitGaps = heartbeat.gaps
        ticker.cancel()
        await ticker.value
        XCTAssertNotNil(scene)
        if mode != "value" || fixture != "external" { XCTAssertTrue(product.issues.isEmpty) }
        let count = product.sceneAsset.nodes.count + product.sceneAsset.meshes.count
        XCTAssertEqual(count, fixture == "inline" ? 20_000 : fixture == "external" ? 512 : 1)
        let memoryCommitted = residentBytes()
        scene = nil
        resources.clearCache()
        await runtime.sceneBuildProducts.clearCache()
        // Product is intentionally still retained here: report this ownership explicitly.
        try await Task.sleep(for: .milliseconds(100))
        var usage = rusage()
        getrusage(RUSAGE_SELF, &usage)
        let result: [String: Any] = ["schema": 1, "fixture": fixture, "mode": mode, "contained": containmentRoot != nil,
            "prepare_ms": (prepared - start) * 1000, "commit_ms": (committed - prepared) * 1000,
            "preparation_heartbeat_gaps_ms": preparationGaps.map { $0 * 1000 },
            "commit_heartbeat_gaps_ms": commitGaps.map { $0 * 1000 },
            "rss_before_bytes": memoryBefore, "rss_prepared_bytes": memoryPrepared,
            "rss_committed_bytes": memoryCommitted, "rss_scene_and_caches_released_product_retained_bytes": withExtendedLifetime(product) { residentBytes() },
            "process_high_water_rss_bytes": usage.ru_maxrss, "top_level_objects": count,
            "issue_count": product.issues.count]
        return result
    }

    private func requireRelease() throws {
        #if DEBUG
        throw XCTSkip("Import performance requires Release")
        #endif
    }

    private func prepareFixtures(in directory: URL) throws {
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let inline = (0..<20_000).map { ["name": "Node-\($0)", "position": [$0 % 100, 0, $0 / 100]] as [String: Any] }
        try JSONSerialization.data(withJSONObject: ["nodes": inline]).write(to: directory.appendingPathComponent("inline.ascene"))
        let vertices: [[String: [Float]]] = (0..<196_608).map { (index: Int) in
            let position: [Float] = [Float(index % 3), Float((index / 3) % 256), Float(index / 768)]
            return ["position": position]
        }
        try JSONSerialization.data(withJSONObject: ["vertices": vertices]).write(to: directory.appendingPathComponent("large.amesh"))
        var external: [[String: Any]] = []
        for i in 0..<512 {
            let material = "Material-\(i).amaterial"
            try JSONEncoder().encode(AtomicMaterialAssetDocument(color: [Float(i) / 512, 0.5, 0.7]))
                .write(to: directory.appendingPathComponent(material))
            external.append(["name": "Mesh-\(i)", "mesh": "large.amesh", "material": ["asset": material]])
        }
        try JSONSerialization.data(withJSONObject: ["nodes": external]).write(to: directory.appendingPathComponent("external.ascene"))
        var obj = "o ImportGrid\n"
        for i in 0..<65_536 {
            let x = i % 256, y = i / 256
            obj += "v \(x) \(y) 0\nv \(x + 1) \(y) 0\nv \(x) \(y + 1) 0\n"
        }
        for i in 0..<65_536 { obj += "f \(i * 3 + 1) \(i * 3 + 2) \(i * 3 + 3)\n" }
        try obj.write(to: directory.appendingPathComponent("model.obj"), atomically: true, encoding: .utf8)
    }

    private func residentBytes() -> UInt64 {
        var info = mach_task_basic_info_data_t()
        var count = mach_msg_type_number_t(MemoryLayout<mach_task_basic_info_data_t>.size / MemoryLayout<natural_t>.size)
        let result = withUnsafeMutablePointer(to: &info) {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                task_info(mach_task_self_, task_flavor_t(MACH_TASK_BASIC_INFO), $0, &count)
            }
        }
        XCTAssertEqual(result, KERN_SUCCESS)
        return UInt64(info.resident_size)
    }
}

@MainActor
private final class ImportHeartbeat {
    var gaps: [Double] = []
    private var previous = CACurrentMediaTime()
    func sample() {
        let now = CACurrentMediaTime()
        gaps.append(now - previous)
        previous = now
    }
    func run() async {
        while !Task.isCancelled {
            sample()
            do { try await Task.sleep(for: .milliseconds(1)) } catch { return }
        }
    }
}

@MainActor
private final class ImportMeasurementRenderer: Renderer {
    let device: MTLDevice
    var isWireframeModeEnabled = false
    init?() {
        guard let device = MTLCreateSystemDefaultDevice() else { return nil }
        self.device = device
    }
    func attachTo(view: MTKView) throws {}
    func updateDrawableSize(to size: CGSize) {}
    func render(scene: Scene) {}
}

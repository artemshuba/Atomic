import XCTest
@testable import AtomicBase

final class RenderSettingsSchemaTests: XCTestCase {
    func testSceneSchemaIncludesNestedRendererFeaturesWithoutEditorRegistration() {
        let paths = Set(flatten(SceneRenderSettings.renderSettingsSchema.nodes).map(\.path))

        XCTAssertTrue(paths.contains("volumetric.isEnabled"))
        XCTAssertTrue(paths.contains("fog.isEnabled"))
        XCTAssertTrue(paths.contains("shadow.isEnabled"))
        XCTAssertTrue(paths.contains("screenSpaceReflection.isRayTracedFallbackEnabled"))
        XCTAssertTrue(paths.contains("globalIllumination.screenSpaceGI.quality"))
        XCTAssertFalse(paths.contains("shadow.maxPointShadowLights"))
        XCTAssertFalse(paths.contains("shadow.maxSpotShadowLights"))
    }

    func testFloatDescriptorCarriesRangeVisibilityAndWritableContract() throws {
        let fields = flatten(SceneRenderSettings.renderSettingsSchema.nodes)
        let threshold = try XCTUnwrap(fields.first { $0.path == "bloom.threshold" }?.descriptor)
        guard case let .float(value) = threshold.control else {
            return XCTFail("Bloom threshold should infer a float control")
        }

        XCTAssertEqual(value.range, 0...16)
        var settings = SceneRenderSettings()
        XCTAssertTrue(threshold.isVisible(settings))
        settings.bloom.isEnabled = false
        XCTAssertFalse(threshold.isVisible(settings))
        value.set(&settings, 2.5)
        XCTAssertEqual(settings.bloom.threshold, 2.5)
    }

    func testEnumDescriptorMutatesThroughTypeErasedPicker() throws {
        let toneMap = try XCTUnwrap(
            flatten(SceneRenderSettings.renderSettingsSchema.nodes)
                .first { $0.path == "toneMappingMode" }?.descriptor
        )
        guard case let .choice(value) = toneMap.control else {
            return XCTFail("Tone mapping should infer a choice control")
        }

        var settings = SceneRenderSettings()
        let acesIndex = try XCTUnwrap(value.options.first { $0.title == "ACES Approximation" }?.id)
        value.setSelectedIndex(&settings, acesIndex)
        XCTAssertEqual(settings.toneMappingMode, .acesApproximation)
    }

    /// The shadow map sizes are quantized by `RendererShadowSettings.init`, so they publish a picker
    /// over the resolutions the renderer allocates instead of a slider over a range it cannot honor.
    func testShadowMapSizesOfferExactlyTheResolutionsTheRendererAllocates() throws {
        try assertSizePickerMatchesRenderer(
            path: "shadow.mapSize",
            supported: RendererShadowSettings.supportedMapSizes,
            applied: { RendererShadowSettings(mapSize: $0).mapSize }
        )
        try assertSizePickerMatchesRenderer(
            path: "shadow.spotShadowMapSize",
            supported: RendererShadowSettings.supportedSpotShadowMapSizes,
            applied: { RendererShadowSettings(spotShadowMapSize: $0).spotShadowMapSize }
        )
    }

    private func assertSizePickerMatchesRenderer(
        path: String,
        supported: [Int],
        applied: (Int) -> Int,
        file: StaticString = #filePath,
        line: UInt = #line
    ) throws {
        let descriptor = try XCTUnwrap(
            flatten(SceneRenderSettings.renderSettingsSchema.nodes).first { $0.path == path }?.descriptor,
            "No render setting declared at \(path)",
            file: file,
            line: line
        )
        guard case let .choice(value) = descriptor.control else {
            return XCTFail(
                "\(path) should publish a picker over its supported sizes",
                file: file,
                line: line
            )
        }

        XCTAssertEqual(value.options.map(\.title), supported.map(String.init), file: file, line: line)
        for size in supported {
            XCTAssertEqual(
                applied(size),
                size,
                "\(path) advertises \(size) but the renderer rewrites it",
                file: file,
                line: line
            )
        }
    }

    /// A legacy or hand-edited scene carrying an unsupported size selects the option the renderer
    /// will actually use, rather than silently showing the first entry.
    func testUnsupportedShadowMapSizeSelectsTheOptionTheRendererFallsBackTo() throws {
        let descriptor = try XCTUnwrap(
            flatten(SceneRenderSettings.renderSettingsSchema.nodes)
                .first { $0.path == "shadow.mapSize" }?.descriptor
        )
        guard case let .choice(value) = descriptor.control else {
            return XCTFail("Shadow map size should publish a picker")
        }

        var settings = SceneRenderSettings()
        settings.shadow.mapSize = 3152
        XCTAssertEqual(value.options[value.selectedIndex(settings)].title, "2048")
    }

    /// A control must not advertise a value the settings type rewrites. Every value the schema can
    /// write is applied and then sanitized — what `Scene.renderSettings` does on assignment and what
    /// a `.ascene` reload does on the way in — and must come back unchanged.
    func testEveryValueTheSchemaCanWriteSurvivesSanitization() {
        for (path, descriptor) in flatten(SceneRenderSettings.renderSettingsSchema.nodes) {
            switch descriptor.control {
            case let .toggle(control):
                for probe in [true, false] {
                    assertSurvivesSanitization(path: path, probe: probe, control.get, control.set)
                }
            case let .float(control):
                guard let range = control.range else { continue }
                for probe in samples(in: range) {
                    assertSurvivesSanitization(path: path, probe: probe, control.get, control.set)
                }
            case let .integer(control):
                guard let range = control.range else { continue }
                let step = Swift.max(1, control.step ?? 1)
                for probe in stride(from: range.lowerBound, through: range.upperBound, by: step) {
                    assertSurvivesSanitization(path: path, probe: probe, control.get, control.set)
                }
            case let .color(control):
                assertSurvivesSanitization(path: path, probe: Vector3(0.125, 0.25, 0.375), control.get, control.set)
            case let .choice(control):
                for option in control.options {
                    assertSurvivesSanitization(
                        path: path,
                        probe: option.id,
                        control.selectedIndex,
                        control.setSelectedIndex
                    )
                }
            }
        }
    }

    private func assertSurvivesSanitization<Value: Equatable>(
        path: String,
        probe: Value,
        _ get: (SceneRenderSettings) -> Value,
        _ set: (inout SceneRenderSettings, Value) -> Void,
        file: StaticString = #filePath,
        line: UInt = #line
    ) {
        var settings = SceneRenderSettings()
        set(&settings, probe)
        XCTAssertEqual(
            get(settings.sanitized()),
            probe,
            "\(path) advertises \(probe) but sanitization rewrites it",
            file: file,
            line: line
        )
    }

    /// Evenly spaced probes across a declared slider range, both bounds included.
    private func samples(in range: ClosedRange<Float>, count: Int = 16) -> [Float] {
        (0...count).map { index in
            range.lowerBound + (range.upperBound - range.lowerBound) * Float(index) / Float(count)
        }
    }

    func testEngineFeatureMetadataCoversEverySceneRenderSettingWithoutStalePrefixes() {
        let leafPaths = Set(
            flatten(
                SceneRenderSettings.renderSettingsSchema.nodes,
                prefix: "scene.render"
            ).map(\.path)
        )
        let coveragePrefixes = EngineFeatureID.settingCoveragePrefixes

        for leafPath in leafPaths.sorted() {
            let matchingPrefixes = coveragePrefixes.keys.filter {
                covers(leafPath: leafPath, prefix: $0)
            }
            XCTAssertEqual(
                matchingPrefixes.count,
                1,
                "Expected exactly one EngineFeatureID setting coverage prefix for \(leafPath); "
                    + "found \(matchingPrefixes.sorted())"
            )
        }

        for (prefix, featureID) in coveragePrefixes.sorted(by: { $0.key < $1.key }) {
            XCTAssertTrue(
                leafPaths.contains { covers(leafPath: $0, prefix: prefix) },
                "Stale setting coverage prefix \(prefix) declared by \(featureID) covers no scene.render leaf"
            )
        }
    }

    private func flatten(
        _ nodes: [RenderSettingsNode<SceneRenderSettings>],
        prefix: String = ""
    ) -> [(path: String, descriptor: RenderSettingDescriptor<SceneRenderSettings>)] {
        nodes.flatMap { node in
            switch node {
            case let .setting(descriptor):
                return [(joined(prefix, descriptor.metadata.id), descriptor)]
            case let .group(group):
                return flatten(group.nodes, prefix: joined(prefix, group.id))
            }
        }
    }

    private func joined(_ prefix: String, _ component: String) -> String {
        prefix.isEmpty ? component : "\(prefix).\(component)"
    }

    private func covers(leafPath: String, prefix: String) -> Bool {
        leafPath == prefix || leafPath.hasPrefix("\(prefix).")
    }
}

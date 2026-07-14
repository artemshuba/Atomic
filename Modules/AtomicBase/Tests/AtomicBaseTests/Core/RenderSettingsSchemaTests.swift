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

    func testGeneratedFloatDescriptorCarriesRangeVisibilityAndWritableContract() throws {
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

    func testGeneratedEnumDescriptorMutatesThroughTypeErasedPicker() throws {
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

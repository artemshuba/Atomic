import XCTest
@testable import AtomicBase

/// Pins the whole `SceneRenderSettings` schema: node order, ids, product titles, control kinds,
/// ranges, steps, help, visibility wiring, and — most importantly — which stored property each
/// control actually writes through.
///
/// The golden text is the parity harness for the render-settings mechanism. It was captured from
/// the schema the deleted `@RenderSettings` macro generated, so a mechanism change (or a mistyped
/// key path) shows up as a text diff instead of a silently wrong Inspector control.
///
/// Regenerate deliberately, never to make a red test green:
/// `ATOMIC_RENDER_SETTINGS_GOLDEN_OUT=<path> swift test --filter RenderSettingsSchemaGoldenTests`
final class RenderSettingsSchemaGoldenTests: XCTestCase {
    func testSceneRenderSettingsSchemaMatchesGolden() throws {
        let dump = Self.dumpSchema()

        if let outputPath = ProcessInfo.processInfo.environment["ATOMIC_RENDER_SETTINGS_GOLDEN_OUT"] {
            try dump.write(toFile: outputPath, atomically: true, encoding: .utf8)
            return
        }

        let url = try XCTUnwrap(
            Bundle.module.url(forResource: "RenderSettingsSchema", withExtension: "golden"),
            "Missing RenderSettingsSchema.golden test resource"
        )
        let golden = try String(contentsOf: url, encoding: .utf8)
        XCTAssertEqual(
            dump,
            golden,
            "Render-settings schema drifted from the golden capture. Diff the two texts before "
                + "regenerating: an unintended change here is an Inspector regression."
        )
    }

    /// Every control must write the stored property its schema path names. A hand-written schema has
    /// no compiler tying an id to a key path, so this is the guard that a copy/paste entry cannot
    /// quietly drive a neighbouring property.
    func testEverySettingWritesTheStoredPropertyNamedByItsPath() {
        Self.forEachSetting(SceneRenderSettings.renderSettingsSchema.nodes, path: "") { descriptor, path in
            let written = Self.changedStoredProperties(in: Self.mutated(descriptor))
            XCTAssertFalse(written.isEmpty, "Setting \(path) wrote no stored property")
            for storedPath in written {
                XCTAssertTrue(
                    storedPath == path || storedPath.hasPrefix("\(path)."),
                    "Setting \(path) writes unrelated stored property \(storedPath)"
                )
            }
        }
    }

    /// The macro used to fail compilation when a stored property had no schema representation. With
    /// the schema written by hand that enforcement moves here: every stored property of the settings
    /// tree is either editable or listed as a deliberate exclusion.
    func testSchemaCoversEveryStoredPropertyExceptDeliberateExclusions() {
        var settingPaths: Set<String> = []
        Self.forEachSetting(SceneRenderSettings.renderSettingsSchema.nodes, path: "") { _, path in
            settingPaths.insert(path)
        }

        var stored: Set<String> = []
        Self.collectStoredProperties(
            of: SceneRenderSettings(),
            path: "",
            stoppingAt: settingPaths,
            into: &stored
        )

        XCTAssertEqual(
            stored.subtracting(settingPaths).sorted(),
            Self.deliberatelyUneditableProperties.sorted(),
            "A stored render setting is unreachable from the Inspector. Add it to the type's "
                + "renderSettingsSchema, or document it in deliberatelyUneditableProperties."
        )
        XCTAssertEqual(
            settingPaths.subtracting(stored).sorted(),
            [],
            "The schema declares controls for properties that no longer exist"
        )
    }

    /// Init-time allocation budgets: chosen through `RenderConfiguration` when the renderer is
    /// created, not scene-authored state, so they stay out of the Inspector schema. Sky occlusion is
    /// set by the host from its own geometry (the region of the building it occludes) and its own exposure
    /// for the rooms, not authored per scene. The surface shadow cache, its fades and the light-preview
    /// flag follow the host's own interaction state (a slider drag, a blocker edit), not the scene. Interior
    /// daylight follows the host's view (rooms shown closed); its room grid and openings come from the host's plan,
    /// its gain from the host's exposure for the rooms.
    private static let deliberatelyUneditableProperties = [
        "shadow.cachesRayTracedShadowsOnSurfaces",
        "shadow.fadesSurfaceShadows",
        "shadow.interiorDaylight.gains.bounce",
        "shadow.interiorDaylight.gains.directional",
        "shadow.interiorDaylight.gains.glow",
        "shadow.interiorDaylight.gains.sky",
        "shadow.interiorDaylight.portals",
        "shadow.interiorDaylight.roomPortals",
        "shadow.interiorDaylight.rooms",
        "shadow.interiorDaylight.tracesSkyOnSurfaces",
        "shadow.isPreviewingLightChange",
        "shadow.maxPointShadowLights",
        "shadow.maxSpotShadowLights",
        "shadow.pointShadowCubeSize",
        "shadow.skyOcclusion.bounds",
        "shadow.skyOcclusion.isEnabled",
        "shadow.skyOcclusion.mapSize",
        "shadow.skyOcclusion.reach",
        "shadow.skyOcclusion.shelteredBelow",
        "shadow.skyOcclusion.shelteredChannels",
        "shadow.skyOcclusion.shelteredDirectionalIntensity",
        "shadow.skyOcclusion.softness",
        "shadow.skyOcclusion.strength",
        // Hosts can tune local lights separately from the shared inspector control.
        "volumetric.localLightAnisotropy",
        // The host derives these from its geometry. Only the medium's appearance is scene-authored.
        "volumetric.footprintMask",
        "volumetric.worldBounds"
    ]

    // MARK: - Dump

    private static func dumpSchema() -> String {
        let schema = SceneRenderSettings.renderSettingsSchema
        var lines = ["schema title=\(schema.title) namespace=\(schema.namespace)"]
        appendNodes(schema.nodes, path: "", into: &lines)
        return lines.joined(separator: "\n") + "\n"
    }

    private static func appendNodes(
        _ nodes: [RenderSettingsNode<SceneRenderSettings>],
        path: String,
        into lines: inout [String]
    ) {
        for node in nodes {
            switch node {
            case let .setting(descriptor):
                lines.append(describe(descriptor, path: joined(path, descriptor.metadata.id)))
            case let .group(group):
                let groupPath = joined(path, group.id)
                lines.append(
                    "group \(groupPath) title=\(group.title) help=\(optional(group.help)) "
                        + visibility(group.isVisible)
                )
                appendNodes(group.nodes, path: groupPath, into: &lines)
            }
        }
    }

    private static func describe(
        _ descriptor: RenderSettingDescriptor<SceneRenderSettings>,
        path: String
    ) -> String {
        var fields = [
            "setting \(path)",
            "title=\(descriptor.metadata.title)",
            "help=\(optional(descriptor.metadata.help))"
        ]

        switch descriptor.control {
        case .toggle:
            fields.append("control=toggle")
        case let .float(value):
            fields.append("control=float")
            fields.append("range=\(optional(value.range))")
            fields.append("step=\(optional(value.step))")
        case let .integer(value):
            fields.append("control=integer")
            fields.append("range=\(optional(value.range))")
            fields.append("step=\(optional(value.step))")
        case .color:
            fields.append("control=color")
        case let .choice(value):
            fields.append("control=choice")
            fields.append("options=[\(value.options.map(\.title).joined(separator: "|"))]")
        }

        fields.append(visibility(descriptor.isVisible))
        let written = changedStoredProperties(in: mutated(descriptor)).joined(separator: ",")
        fields.append("writes=[\(written)]")
        return fields.joined(separator: " ")
    }

    // MARK: - Probes

    /// Applies a value that differs from the default through the control, so the caller can see
    /// which stored property the control is wired to.
    private static func mutated(
        _ descriptor: RenderSettingDescriptor<SceneRenderSettings>
    ) -> SceneRenderSettings {
        var settings = SceneRenderSettings()
        switch descriptor.control {
        case let .toggle(value):
            value.set(&settings, !value.get(settings))
        case let .float(value):
            value.set(&settings, probeFloat(current: value.get(settings), range: value.range))
        case let .integer(value):
            value.set(&settings, probeInteger(current: value.get(settings), range: value.range))
        case let .color(value):
            let probe = Vector3(0.125, 0.25, 0.375)
            value.set(&settings, value.get(settings) == probe ? Vector3(0.5, 0.625, 0.75) : probe)
        case let .choice(value):
            guard !value.options.isEmpty else { break }
            let next = (value.selectedIndex(settings) + 1) % value.options.count
            value.setSelectedIndex(&settings, next)
        }
        return settings
    }

    /// Visibility is a closure, so pin it by evaluating the three states the Inspector can be in:
    /// authored defaults, every feature toggle off, every feature toggle on.
    private static func visibility(_ isVisible: (SceneRenderSettings) -> Bool) -> String {
        "visible(default)=\(isVisible(SceneRenderSettings()))"
            + " visible(allOff)=\(isVisible(allToggles(false)))"
            + " visible(allOn)=\(isVisible(allToggles(true)))"
    }

    private static func allToggles(_ value: Bool) -> SceneRenderSettings {
        var settings = SceneRenderSettings()
        forEachSetting(SceneRenderSettings.renderSettingsSchema.nodes, path: "") { descriptor, _ in
            guard case let .toggle(toggle) = descriptor.control else { return }
            toggle.set(&settings, value)
        }
        return settings
    }

    private static func probeFloat(current: Float, range: ClosedRange<Float>?) -> Float {
        guard let range else { return current + 1 }
        let candidate = range.lowerBound + (range.upperBound - range.lowerBound) * 0.375
        guard candidate == current else { return candidate }
        return range.lowerBound + (range.upperBound - range.lowerBound) * 0.625
    }

    private static func probeInteger(current: Int, range: ClosedRange<Int>?) -> Int {
        guard let range else { return current + 1 }
        let candidate = range.lowerBound + (range.upperBound - range.lowerBound) * 3 / 8
        guard candidate == current else { return candidate }
        return candidate < range.upperBound ? candidate + 1 : range.lowerBound
    }

    // MARK: - Stored-property reflection

    /// Recursive `Mirror` walk that reports which stored properties differ from the defaults, so a
    /// control wired to the wrong key path is caught by name instead of passing a get/set round trip.
    private static func changedStoredProperties(in mutated: SceneRenderSettings) -> [String] {
        var before: [String: String] = [:]
        var after: [String: String] = [:]
        storedProperties(of: SceneRenderSettings(), path: "", into: &before)
        storedProperties(of: mutated, path: "", into: &after)
        return Set(before.keys).union(after.keys)
            .filter { before[$0] != after[$0] }
            .sorted()
    }

    private static func storedProperties(
        of value: Any,
        path: String,
        into result: inout [String: String]
    ) {
        let children = Mirror(reflecting: value).children.filter { $0.label != nil }
        guard !children.isEmpty else {
            result[path] = String(describing: value)
            return
        }
        for child in children {
            storedProperties(of: child.value, path: joined(path, child.label ?? ""), into: &result)
        }
    }

    /// Collects stored-property paths, treating a path the schema declares a control for as a leaf
    /// (a colour control owns its vector components).
    private static func collectStoredProperties(
        of value: Any,
        path: String,
        stoppingAt leaves: Set<String>,
        into result: inout Set<String>
    ) {
        let children = Mirror(reflecting: value).children.filter { $0.label != nil }
        guard !children.isEmpty, !leaves.contains(path) else {
            result.insert(path)
            return
        }
        for child in children {
            collectStoredProperties(
                of: child.value,
                path: joined(path, child.label ?? ""),
                stoppingAt: leaves,
                into: &result
            )
        }
    }

    private static func forEachSetting(
        _ nodes: [RenderSettingsNode<SceneRenderSettings>],
        path: String,
        body: (RenderSettingDescriptor<SceneRenderSettings>, String) -> Void
    ) {
        for node in nodes {
            switch node {
            case let .setting(descriptor):
                body(descriptor, joined(path, descriptor.metadata.id))
            case let .group(group):
                forEachSetting(group.nodes, path: joined(path, group.id), body: body)
            }
        }
    }

    private static func joined(_ prefix: String, _ component: String) -> String {
        prefix.isEmpty ? component : "\(prefix).\(component)"
    }

    private static func optional<Value>(_ value: Value?) -> String {
        value.map { "\($0)" } ?? "-"
    }
}

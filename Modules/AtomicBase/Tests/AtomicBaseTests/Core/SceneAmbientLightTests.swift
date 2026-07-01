import XCTest
@testable import AtomicBase

/// Explicit ambient policy (engine-FR from planet-scale): `SceneEnvironment.ambientLight` is now a
/// `SceneAmbientLight` enum so "no ambient" (physical) is distinct from "let the renderer pick a fill".
final class SceneAmbientLightTests: XCTestCase {
    func testDefaultIsRendererDefault() {
        XCTAssertEqual(SceneEnvironment().ambientLight, .rendererDefault,
                       "the default keeps the renderer's preview fill for source compatibility")
    }

    func testResolutionMapsEachCase() {
        let fallback = Vector3(0.08, 0.08, 0.08)
        XCTAssertEqual(SceneAmbientLight.rendererDefault.resolved(rendererDefault: fallback), fallback)
        XCTAssertEqual(SceneAmbientLight.none.resolved(rendererDefault: fallback), Vector3(0, 0, 0),
                       ".none is a physically zero ambient regardless of the renderer fallback")
        XCTAssertEqual(SceneAmbientLight.color(Vector3(0.2, 0.3, 0.4)).resolved(rendererDefault: fallback),
                       Vector3(0.2, 0.3, 0.4))
    }
}

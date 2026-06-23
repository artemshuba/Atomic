import XCTest
@testable import AtomicBase

final class SceneBuildProductTests: XCTestCase {
    func testProgressReportsDeterminateFractionWhenTotalIsKnown() {
        let progress = SceneBuildProgress(
            phase: .generatingGeometry,
            completedUnitCount: 25,
            totalUnitCount: 100,
            message: "Building cells"
        )

        XCTAssertEqual(progress.phase, .generatingGeometry)
        XCTAssertEqual(progress.fractionCompleted, 0.25)
        XCTAssertEqual(progress.message, "Building cells")
    }

    func testProgressIsIndeterminateWithoutTotal() {
        let progress = SceneBuildProgress(phase: .decoding, completedUnitCount: 3)

        XCTAssertNil(progress.fractionCompleted)
    }

    @MainActor
    func testBuildProductCommitsSceneAssetOnMainActor() throws {
        let scene = Scene()
        let asset = SceneAsset(
            environment: SceneEnvironment(
                background: .color(Vector3(0.1, 0.2, 0.3), colorEncoding: .linear),
                ambientLight: Vector3(0.04, 0.05, 0.06)
            ),
            meshes: [
                SceneMeshAsset(
                    name: "Generated Wall",
                    mesh: MeshAsset(mesh: Primitives.triangle()),
                    material: .basic(BasicMaterialDescriptor(color: Vector3(0.8, 0.7, 0.4))),
                    position: Vector3(1, 2, 3)
                )
            ]
        )
        let product = SceneBuildProduct(sceneAsset: asset)

        assertSendable(product)
        let nodes = scene.commitSceneBuildProduct(product)

        XCTAssertEqual(scene.environment, asset.environment)
        XCTAssertEqual(nodes.count, 1)
        XCTAssertEqual(nodes[0].name, "Generated Wall")
        XCTAssertEqual(nodes[0].position, Vector3(1, 2, 3))
        let material = try XCTUnwrap(nodes[0].getComponent(MeshComponent.self)?.material as? BasicMaterial)
        XCTAssertEqual(material.color, Vector3(0.8, 0.7, 0.4))
    }

    private func assertSendable<T: Sendable>(_ value: T) {
        _ = value
    }
}

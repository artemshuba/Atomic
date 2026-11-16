//  Camera field-of-view axis (`CameraFieldOfViewAxis`): the projection matrix for vertical,
//  horizontal and fit lenses across aspect ratios, the authored angle surviving a resize, the
//  vertical axis staying identical to the pre-axis projection, and the `.ascene` field.

import XCTest
@testable import AtomicBase

final class CameraFieldOfViewAxisTests: XCTestCase {
    /// Portrait phone, 3:4, square, 4:3, 16:9 and 21:9.
    private static let aspects: [Float] = [9.0 / 16.0, 3.0 / 4.0, 1, 4.0 / 3.0, 16.0 / 9.0, 21.0 / 9.0]

    private static func radians(_ degrees: Double) -> Double { degrees * .pi / 180 }
    private static func degrees(_ radians: Double) -> Double { radians * 180 / .pi }

    /// The vertical field of view a horizontal angle gives at `aspect`, in double precision.
    private static func expectedVerticalDegrees(horizontalDegrees: Double, aspect: Float) -> Double {
        degrees(2 * atan(tan(radians(horizontalDegrees) / 2) / Double(aspect)))
    }

    // MARK: - Vertical axis is unchanged

    func testVerticalAxisMatrixIsTheLegacyPerspectiveMatrixExactly() {
        for aspect in Self.aspects {
            for fov: Float in [20, 45, 65, 90, 120] {
                let projection = CameraProjection(fieldOfViewYDegrees: fov, aspectRatio: aspect, nearClip: 0.1, farClip: 500)
                let legacy = Matrix4x4.perspective(fovY: fov * .pi / 180, aspect: aspect, near: 0.1, far: 500)

                XCTAssertEqual(projection.fieldOfViewAxis, .vertical)
                XCTAssertEqual(projection.matrix.m, legacy.m, "fov \(fov) at aspect \(aspect)")
                XCTAssertEqual(projection.fieldOfViewYRadians, fov * .pi / 180)
                XCTAssertEqual(projection.fieldOfViewRadians, projection.fieldOfViewYRadians)

                let explicit = CameraProjection(fieldOfViewDegrees: fov, axis: .vertical, aspectRatio: aspect, nearClip: 0.1, farClip: 500)
                XCTAssertEqual(explicit, projection)
            }
        }
    }

    func testVerticalAxisKeepsVerticalAngleAcrossResize() {
        var projection = CameraProjection(fieldOfViewYDegrees: 50)
        projection.setAspect(width: 1920, height: 1080)
        XCTAssertEqual(projection.fieldOfViewYDegrees, 50, accuracy: 0.0001)
        projection.setAspect(width: 1080, height: 1920)
        XCTAssertEqual(projection.fieldOfViewYDegrees, 50, accuracy: 0.0001)
    }

    func testVerticalSetterClampsAndSanitizesAsBefore() {
        var projection = CameraProjection()
        projection.fieldOfViewYDegrees = 200
        XCTAssertEqual(projection.fieldOfViewYRadians, CameraProjection.maximumFieldOfViewRadians)
        projection.fieldOfViewYRadians = .nan
        XCTAssertEqual(projection.fieldOfViewYDegrees, CameraProjection.defaultFieldOfViewYDegrees, accuracy: 0.0001)
        projection.fieldOfViewYRadians = -1
        XCTAssertEqual(projection.fieldOfViewYDegrees, CameraProjection.defaultFieldOfViewYDegrees, accuracy: 0.0001)
    }

    // MARK: - Horizontal axis

    func testHorizontalSixtyGivesTheExpectedVerticalFieldOfViewAtEveryAspect() {
        for aspect in Self.aspects {
            let projection = CameraProjection(fieldOfViewDegrees: 60, axis: .horizontal, aspectRatio: aspect)
            let expected = Self.expectedVerticalDegrees(horizontalDegrees: 60, aspect: aspect)

            XCTAssertEqual(Double(projection.fieldOfViewYDegrees), expected, accuracy: 0.0005, "aspect \(aspect)")
            XCTAssertEqual(projection.fieldOfViewDegrees, 60, accuracy: 0.0001)
            XCTAssertEqual(projection.fieldOfViewAxis, .horizontal)

            // The matrix is the ordinary perspective of that vertical angle, and its x scale is
            // 1 / tan(30°) whatever the aspect: the horizontal angle is what stays fixed.
            let reference = Matrix4x4.perspective(
                fovY: Float(Self.radians(expected)), aspect: aspect, near: projection.nearClip, far: projection.farClip)
            for index in 0..<16 {
                XCTAssertEqual(projection.matrix.m[index], reference.m[index], accuracy: 0.0005, "m[\(index)] at aspect \(aspect)")
            }
            XCTAssertEqual(projection.matrix.m[0], 1 / tan(Float.pi / 6), accuracy: 0.0001, "aspect \(aspect)")
        }
    }

    func testHorizontalSixtyAtSixteenByNineMatchesTheReferenceValue() {
        let projection = CameraProjection(fieldOfViewDegrees: 60, axis: .horizontal, aspectRatio: 16.0 / 9.0)
        // 2·atan(tan 30° / (16/9)) = 35.98339777…°
        XCTAssertEqual(projection.fieldOfViewYDegrees, 35.983_398, accuracy: 0.0005)
    }

    func testHorizontalEdgeOfTheFrustumLandsOnTheDrawableEdge() {
        for aspect in Self.aspects {
            let projection = CameraProjection(fieldOfViewDegrees: 60, axis: .horizontal, aspectRatio: aspect)
            // A point 30° right of the view axis, 5 units ahead (view space looks down -z).
            let clip = projection.matrix * Vector4(tan(Float.pi / 6) * 5, 0, -5, 1)
            XCTAssertEqual(clip.x / clip.w, 1, accuracy: 0.0001, "aspect \(aspect)")
        }
    }

    func testHorizontalAngleSurvivesResize() {
        var projection = CameraProjection(fieldOfViewDegrees: 60, axis: .horizontal)

        projection.setAspect(width: 1920, height: 1080)
        XCTAssertEqual(projection.fieldOfViewDegrees, 60, accuracy: 0.0001)
        XCTAssertEqual(Double(projection.fieldOfViewYDegrees), Self.expectedVerticalDegrees(horizontalDegrees: 60, aspect: 16.0 / 9.0), accuracy: 0.0005)

        projection.setAspect(width: 1080, height: 1920)
        XCTAssertEqual(projection.fieldOfViewDegrees, 60, accuracy: 0.0001)
        XCTAssertEqual(Double(projection.fieldOfViewYDegrees), Self.expectedVerticalDegrees(horizontalDegrees: 60, aspect: 9.0 / 16.0), accuracy: 0.0005)
    }

    func testSettingTheVerticalFieldOfViewKeepsTheHorizontalAxis() {
        var projection = CameraProjection(fieldOfViewDegrees: 60, axis: .horizontal, aspectRatio: 16.0 / 9.0)
        projection.fieldOfViewYDegrees = 40

        XCTAssertEqual(projection.fieldOfViewAxis, .horizontal)
        XCTAssertEqual(projection.fieldOfViewYDegrees, 40, accuracy: 0.0005)
        let expectedHorizontal = Self.degrees(2 * atan(tan(Self.radians(20)) * 16.0 / 9.0))
        XCTAssertEqual(Double(projection.fieldOfViewDegrees), expectedHorizontal, accuracy: 0.0005)

        // An out-of-range vertical angle is clamped before conversion, never wrapped past 180°.
        projection.fieldOfViewYDegrees = 400
        XCTAssertLessThanOrEqual(projection.fieldOfViewRadians, CameraProjection.maximumFieldOfViewRadians)
        XCTAssertGreaterThan(projection.fieldOfViewYDegrees, 179)
    }

    func testInvalidHorizontalAngleFallsBackToTheDefaultAlongTheSameAxis() {
        let projection = CameraProjection(fieldOfViewDegrees: .nan, axis: .horizontal)
        XCTAssertEqual(projection.fieldOfViewAxis, .horizontal)
        XCTAssertEqual(projection.fieldOfViewDegrees, CameraProjection.defaultFieldOfViewYDegrees, accuracy: 0.0001)

        let wide = CameraProjection(fieldOfViewDegrees: 270, axis: .horizontal, aspectRatio: 0.25)
        XCTAssertEqual(wide.fieldOfViewRadians, CameraProjection.maximumFieldOfViewRadians)
        XCTAssertLessThan(wide.fieldOfViewYRadians, .pi)
    }

    // MARK: - Fit axis

    func testFitAngleSpansTheShorterSide() {
        for aspect in Self.aspects {
            let projection = CameraProjection(fieldOfViewDegrees: 60, axis: .fit, aspectRatio: aspect)
            if aspect >= 1 {
                // Landscape/square: height is the shorter side, so 60° is vertical.
                XCTAssertEqual(projection.fieldOfViewYDegrees, 60, accuracy: 0.0001, "aspect \(aspect)")
                XCTAssertGreaterThanOrEqual(projection.matrix.m[5], projection.matrix.m[0] - 0.0001)
            } else {
                // Portrait: width is the shorter side, so 60° is horizontal.
                XCTAssertEqual(
                    Double(projection.fieldOfViewYDegrees),
                    Self.expectedVerticalDegrees(horizontalDegrees: 60, aspect: aspect),
                    accuracy: 0.0005, "aspect \(aspect)")
                XCTAssertEqual(projection.matrix.m[0], 1 / tan(Float.pi / 6), accuracy: 0.0001, "aspect \(aspect)")
            }
            // Either way at least 60° is visible on both axes: both scales are ≤ 1 / tan(30°).
            XCTAssertLessThanOrEqual(projection.matrix.m[0], 1 / tan(Float.pi / 6) + 0.0001)
            XCTAssertLessThanOrEqual(projection.matrix.m[5], 1 / tan(Float.pi / 6) + 0.0001)
        }
    }

    func testFitSetterRoundTripsInPortrait() {
        var projection = CameraProjection(fieldOfViewDegrees: 60, axis: .fit, aspectRatio: 0.5)
        projection.fieldOfViewYDegrees = 80
        XCTAssertEqual(projection.fieldOfViewAxis, .fit)
        XCTAssertEqual(projection.fieldOfViewYDegrees, 80, accuracy: 0.0005)
        XCTAssertEqual(Double(projection.fieldOfViewDegrees), Self.degrees(2 * atan(tan(Self.radians(40)) * 0.5)), accuracy: 0.0005)
    }

    // MARK: - Component and runtime

    @MainActor
    func testCameraComponentMirrorsTheAxis() {
        let camera = CameraComponent(fieldOfViewDegrees: 60, axis: .horizontal, near: 0.2, far: 90, aspect: 2)
        XCTAssertEqual(camera.fieldOfViewAxis, .horizontal)
        XCTAssertEqual(camera.fieldOfViewDegrees, 60, accuracy: 0.0001)
        XCTAssertEqual(camera.near, 0.2, accuracy: 0.0001)
        XCTAssertEqual(camera.far, 90, accuracy: 0.0001)
        XCTAssertEqual(Double(camera.fieldOfViewYDegrees), Self.expectedVerticalDegrees(horizontalDegrees: 60, aspect: 2), accuracy: 0.0005)
        // The legacy alias stays the effective vertical angle.
        XCTAssertEqual(camera.fov, camera.fieldOfViewYDegrees)

        camera.fieldOfViewAxis = .vertical
        XCTAssertEqual(camera.fieldOfViewYDegrees, 60, accuracy: 0.0001)
    }

    // MARK: - .ascene

    @MainActor
    func testSceneCamerasLoadTheirAxis() async throws {
        let scene = """
        {"version":1,
         "cameras":[
           {"name":"Default","position":[0,0,5],"fov":50},
           {"name":"Wide","position":[0,0,5],"fov":60,"fovAxis":"horizontal","active":true}],
         "nodes":[
           {"name":"Fit","camera":{"fov":45,"fovAxis":" Fit "}},
           {"name":"Plain","camera":{"fov":30}}]}
        """
        let asset = try await Self.loadScene(scene)

        XCTAssertEqual(asset.cameras.map(\.fovAxis), [.vertical, .horizontal])
        XCTAssertEqual(asset.cameras[1].fov, 60)
        XCTAssertEqual(asset.nodes.map { $0.camera?.fovAxis }, [.fit, .vertical])

        let runtimeScene = Scene()
        runtimeScene.addSceneAsset(asset)
        var built: [String: (CameraFieldOfViewAxis, Float)] = [:]
        for node in runtimeScene.root.children {
            if let camera = node.getComponent(CameraComponent.self) {
                built[node.name] = (camera.fieldOfViewAxis, camera.fieldOfViewDegrees)
            }
        }
        XCTAssertEqual(built["Default"]?.0, .vertical)
        XCTAssertEqual(built["Wide"]?.0, .horizontal)
        XCTAssertEqual(built["Wide"]?.1 ?? 0, 60, accuracy: 0.0001)
        XCTAssertEqual(built["Fit"]?.0, .fit)
        XCTAssertEqual(built["Fit"]?.1 ?? 0, 45, accuracy: 0.0001)
        XCTAssertEqual(built["Plain"]?.0, .vertical)
    }

    @MainActor
    func testUnknownAxisFailsTheLoadWithItsPath() async throws {
        let scene = """
        {"version":1,"nodes":[{"name":"Lens","camera":{"fov":45,"fovAxis":"diagonal"}}]}
        """
        do {
            _ = try await Self.loadScene(scene)
            XCTFail("Expected an unsupported field-of-view axis error")
        } catch let error as AtomicSceneAssetLoaderError {
            XCTAssertEqual(error, .unsupportedCameraFieldOfViewAxis(path: "nodes[0].camera.fovAxis", axis: "diagonal"))
        }
    }

    @MainActor
    private static func loadScene(_ json: String) async throws -> SceneAsset {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("atomic-fov-axis-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let sceneURL = directory.appendingPathComponent("Main.ascene")
        try Data(json.utf8).write(to: sceneURL)

        let loader = AtomicSceneAssetLoader()
        let loaded = try await loader.load(
            AssetLoadRequest(url: sceneURL, requestedKind: .scene),
            context: AssetLoadingContext(registry: AssetRegistry(loaders: [loader])))
        guard case .scene(let asset) = loaded else {
            XCTFail("expected a scene asset")
            throw CancellationError()
        }
        return asset
    }
}

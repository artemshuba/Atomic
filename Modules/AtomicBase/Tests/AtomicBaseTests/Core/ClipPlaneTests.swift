import XCTest
@testable import AtomicBase

/// Unit coverage for the section-cut ``ClipPlane`` math + cap material, plus the snapshot round-trip
/// that carries the plane to the raster worker and future RT path.
final class ClipPlaneTests: XCTestCase {
    // MARK: - Plane math

    func testSignedDistanceIsPositiveOnNormalSide() {
        // Horizontal cut at y = 1, normal pointing down (kept side is below the cut).
        let plane = ClipPlane(point: Vector3(0, 1, 0), normal: Vector3(0, -1, 0))
        XCTAssertEqual(plane.signedDistance(to: Vector3(0, 0, 0)), 1, accuracy: 1e-5)   // 1 below → kept
        XCTAssertEqual(plane.signedDistance(to: Vector3(0, 2, 0)), -1, accuracy: 1e-5)  // 1 above → cut
        XCTAssertEqual(plane.signedDistance(to: Vector3(5, 1, -3)), 0, accuracy: 1e-5)  // on the plane
    }

    func testKeepsMatchesSignedDistanceSign() {
        let plane = ClipPlane(point: Vector3(0, 1.2, 0), normal: Vector3(0, -1, 0))
        XCTAssertTrue(plane.keeps(Vector3(0, 1.19, 0)))   // just below the cut
        XCTAssertTrue(plane.keeps(Vector3(0, 1.2, 0)))    // exactly on the plane counts as kept
        XCTAssertFalse(plane.keeps(Vector3(0, 1.21, 0)))  // just above → removed
    }

    func testInitializerNormalizesNormalSoDistanceIsTrueWorldDistance() {
        // A non-unit normal must be normalized so signedDistance returns metric distance.
        let plane = ClipPlane(normal: Vector3(0, -2, 0), distance: -2) // dot((0,-2,0), p) = -2 → y = 1
        XCTAssertEqual(plane.normal.length(), 1, accuracy: 1e-5)
        XCTAssertEqual(plane.signedDistance(to: Vector3(0, 0, 0)), 1, accuracy: 1e-5)
        XCTAssertEqual(plane.signedDistance(to: Vector3(0, 3, 0)), -2, accuracy: 1e-5)
    }

    func testEquationPacksNormalAndNegatedDistance() {
        let plane = ClipPlane(point: Vector3(0, 1, 0), normal: Vector3(0, 1, 0))
        // Equation = (nx, ny, nz, -distance). distance here is dot((0,1,0),(0,1,0)) = 1.
        XCTAssertEqual(plane.equation, SIMD4<Float>(0, 1, 0, -1))
        // dot(equation, float4(worldPos, 1)) must equal signedDistance for the shader keep test.
        let worldPos = Vector3(2, 0.25, -1)
        let equationValue = plane.equation.x * worldPos.x + plane.equation.y * worldPos.y
            + plane.equation.z * worldPos.z + plane.equation.w
        XCTAssertEqual(equationValue, plane.signedDistance(to: worldPos), accuracy: 1e-5)
    }

    func testEquatableAndSendableConformance() {
        let a = ClipPlane(point: Vector3(0, 1, 0), normal: Vector3(0, -1, 0))
        let b = ClipPlane(point: Vector3(0, 1, 0), normal: Vector3(0, -1, 0))
        let c = ClipPlane(point: Vector3(0, 1.5, 0), normal: Vector3(0, -1, 0))
        XCTAssertEqual(a, b)
        XCTAssertNotEqual(a, c)
        func requiresSendable<T: Sendable>(_ value: T) {}
        requiresSendable(a)
        requiresSendable(ClipCapMaterial.default)
    }

    // MARK: - Bound

    /// A horizontal cut at y = 1 bounded by the vertical plane x = 0 (keeping x < 0 whole): only what is
    /// above the cut *and* at x > 0 is removed.
    func testBoundLimitsTheCutToWhereBothPlanesCut() {
        var plane = ClipPlane(point: Vector3(0, 1, 0), normal: Vector3(0, -1, 0))
        plane.bound = ClipPlane.Bound(point: Vector3(0, 0, 0), normal: Vector3(-1, 0, 0))

        XCTAssertFalse(plane.keeps(Vector3(1, 2, 0)))      // above the cut, beyond the bound → removed
        XCTAssertTrue(plane.keeps(Vector3(-1, 2, 0)))      // above the cut, on the bound's kept side
        XCTAssertTrue(plane.keeps(Vector3(1, 0.5, 0)))     // below the cut
        XCTAssertEqual(plane.cutDistance(to: Vector3(2, 3, 0)), -2, accuracy: 1e-5)  // max(-2, -2)
        XCTAssertEqual(plane.cutDistance(to: Vector3(0.5, 4, 0)), -0.5, accuracy: 1e-5)  // max(-3, -0.5)
        XCTAssertEqual(plane.signedDistance(to: Vector3(-1, 2, 0)), -1, accuracy: 1e-5)  // the plane alone
    }

    func testBoundEquationIsZeroWithoutABound() {
        var plane = ClipPlane(point: Vector3(0, 1, 0), normal: Vector3(0, -1, 0))
        XCTAssertEqual(plane.boundEquation, .zero)
        XCTAssertEqual(plane.cutDistance(to: Vector3(0, 3, 0)), plane.signedDistance(to: Vector3(0, 3, 0)))

        plane.bound = ClipPlane.Bound(normal: Vector3(-2, 0, 0), distance: -4)  // normalized: x = 2
        XCTAssertEqual(plane.boundEquation, SIMD4<Float>(-1, 0, 0, 2))
        XCTAssertNotEqual(plane, ClipPlane(point: Vector3(0, 1, 0), normal: Vector3(0, -1, 0)))
    }

    // MARK: - Cap material

    func testCapMaterialDecodesSRGBToLinear() {
        let cap = ClipCapMaterial(color: Vector3(0.5, 0.5, 0.5), colorEncoding: .sRGB)
        let linear = cap.linearColor
        // 0.5 sRGB decodes to ~0.214 linear; it must not stay 0.5.
        XCTAssertEqual(linear.x, 0.214, accuracy: 0.005)
        XCTAssertLessThan(linear.x, 0.5)
    }

    func testCapMaterialLinearEncodingIsPassthrough() {
        let cap = ClipCapMaterial(color: Vector3(0.3, 0.6, 0.9), colorEncoding: .linear)
        XCTAssertEqual(cap.linearColor, Vector3(0.3, 0.6, 0.9))
    }

    // MARK: - Scene defaults

    @MainActor
    func testSceneDefaultsToNoClipPlane() {
        let scene = Scene()
        XCTAssertNil(scene.clipPlane)
        XCTAssertEqual(scene.clipCapMaterial, .default)
    }

    @MainActor
    func testMeshComponentDefaultsToParticipatingInClip() {
        let component = MeshComponent(mesh: Primitives.cube())
        XCTAssertFalse(component.ignoresClipPlane)
    }

    // MARK: - Snapshot round-trip

    @MainActor
    func testRasterFrameSnapshotCarriesClipPlaneAndOptOut() throws {
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 2, 6), lookAt: .zero, fov: 60, far: 40)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        scene.clipPlane = ClipPlane(point: Vector3(0, 1.2, 0), normal: Vector3(0, -1, 0))
        scene.clipCapMaterial = ClipCapMaterial(color: Vector3(0.9, 0.1, 0.2), colorEncoding: .linear)
        scene.addMesh(name: "Cut", mesh: Primitives.cube(), material: BasicMaterial())
        scene.addMesh(name: "Whole", mesh: Primitives.cube(), material: BasicMaterial(),
                      position: Vector3(2, 0, 0), ignoresClipPlane: true)

        let snapshot = RenderFrameSnapshot.make(scene: scene, camera: camera)

        let plane = try XCTUnwrap(snapshot.clipPlane)
        XCTAssertEqual(plane, scene.clipPlane)
        XCTAssertEqual(snapshot.clipCapMaterial, scene.clipCapMaterial)

        let cutItem = try XCTUnwrap(snapshot.visibleItems.first { $0.nodeName == "Cut" })
        let wholeItem = try XCTUnwrap(snapshot.visibleItems.first { $0.nodeName == "Whole" })
        XCTAssertFalse(cutItem.ignoresClipPlane)
        XCTAssertTrue(wholeItem.ignoresClipPlane)
    }

    @MainActor
    func testSceneRenderSnapshotCarriesClipPlaneForFutureRT() throws {
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 2, 6), lookAt: .zero, fov: 60, far: 40)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        scene.clipPlane = ClipPlane(point: Vector3(0, 0.5, 0), normal: Vector3(0, -1, 0))
        scene.addMesh(name: "Cut", mesh: Primitives.cube(), material: BasicMaterial())

        let snapshot = SceneRenderSnapshot.make(scene: scene, camera: camera)

        XCTAssertEqual(snapshot.clipPlane, scene.clipPlane)
        let item = try XCTUnwrap(snapshot.visibleItems.first { $0.nodeName == "Cut" })
        XCTAssertFalse(item.ignoresClipPlane)
    }

    @MainActor
    func testDefaultSceneSnapshotHasNilClipPlane() throws {
        let scene = Scene()
        let cameraNode = scene.addCamera(position: Vector3(0, 0, 5), lookAt: .zero, fov: 60, far: 20)
        let camera = try XCTUnwrap(cameraNode.getComponent(CameraComponent.self))
        scene.addMesh(name: "Cube", mesh: Primitives.cube(), material: BasicMaterial())

        let raster = RenderFrameSnapshot.make(scene: scene, camera: camera)
        let sceneSnapshot = SceneRenderSnapshot.make(scene: scene, camera: camera)
        XCTAssertNil(raster.clipPlane)
        XCTAssertNil(sceneSnapshot.clipPlane)
    }
}

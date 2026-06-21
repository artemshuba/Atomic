import MetalKit
import XCTest
@testable import AtomicBase

@MainActor
final class MaterialXMaterialAssetLoaderTests: XCTestCase {
    func testLoadsStandardSurfaceTextureSetAsMaterialAsset() async throws {
        let directory = try makeTemporaryDirectory()
        let materialURL = directory.appendingPathComponent("wood.mtlx")
        try Data(Self.materialX.utf8).write(to: materialURL)

        let renderer = try XCTUnwrap(MaterialXStubRenderer())
        let registry = AssetRegistry(loaders: [MaterialXMaterialAssetLoader()])
        let context = AssetLoadingContext(renderer: renderer, registry: registry)

        let asset = try await registry.load(
            AssetLoadRequest(url: materialURL, requestedKind: .material),
            context: context
        )

        guard case .material(.textured(let descriptor)) = asset else {
            return XCTFail("Expected textured material asset")
        }

        XCTAssertEqual(descriptor.diffuseTexture?.url, directory.appendingPathComponent("wood_BaseColor.jpg").standardizedFileURL)
        XCTAssertEqual(descriptor.diffuseTexture?.colorEncoding, .sRGB)
        XCTAssertEqual(descriptor.normalTexture?.url, directory.appendingPathComponent("wood_Normal.png").standardizedFileURL)
        XCTAssertEqual(descriptor.normalTexture?.colorEncoding, .linear)
        XCTAssertEqual(descriptor.roughnessTexture?.url, directory.appendingPathComponent("wood_Roughness.jpg").standardizedFileURL)
        XCTAssertEqual(descriptor.roughnessTexture?.colorEncoding, .linear)
        XCTAssertEqual(descriptor.metallicTexture?.url, directory.appendingPathComponent("wood_Metallic.jpg").standardizedFileURL)
        XCTAssertEqual(descriptor.metallicTexture?.colorEncoding, .linear)
        XCTAssertEqual(descriptor.ambientOcclusionTexture?.url, directory.appendingPathComponent("wood_AmbientOcclusion.jpg").standardizedFileURL)
        XCTAssertEqual(descriptor.ambientOcclusionTexture?.colorEncoding, .linear)
        XCTAssertEqual(descriptor.occlusionRoughnessMetallicTexture?.url, directory.appendingPathComponent("wood_ORM.png").standardizedFileURL)
        XCTAssertEqual(descriptor.occlusionRoughnessMetallicTexture?.colorEncoding, .linear)
        XCTAssertEqual(descriptor.emissionTexture?.url, directory.appendingPathComponent("wood_Emission.png").standardizedFileURL)
        XCTAssertEqual(descriptor.emissionTexture?.colorEncoding, .linear)
        XCTAssertEqual(descriptor.displacementTexture?.url, directory.appendingPathComponent("wood_Displacement.png").standardizedFileURL)
        XCTAssertEqual(descriptor.displacementTexture?.colorEncoding, .linear)
        XCTAssertEqual(descriptor.uvTransform.scale, Vector2(2, 3))
        XCTAssertEqual(descriptor.uvTransform.offset, Vector2(0.25, 0.5))
        XCTAssertEqual(descriptor.specularStrength, 1, accuracy: 0.001)
        XCTAssertEqual(descriptor.roughness, 0.35, accuracy: 0.001)
        XCTAssertEqual(descriptor.metallic, 0, accuracy: 0.001)
        XCTAssertEqual(descriptor.clearcoat, 0.6, accuracy: 0.001)
        XCTAssertEqual(descriptor.clearcoatRoughness, 0.18, accuracy: 0.001)
        XCTAssertEqual(descriptor.sheen, 0.35, accuracy: 0.001)
        XCTAssertEqual(descriptor.sheenTint, Vector3(0.9, 0.7, 0.6))
        XCTAssertEqual(descriptor.sheenRoughness, 0.42, accuracy: 0.001)
        XCTAssertEqual(descriptor.anisotropy, 0.65, accuracy: 0.001)
        XCTAssertEqual(descriptor.anisotropyRotation, 1.2, accuracy: 0.001)
        XCTAssertEqual(descriptor.transmission, 0.4, accuracy: 0.001)
        XCTAssertEqual(descriptor.ior, 1.33, accuracy: 0.001)
        XCTAssertEqual(descriptor.thickness, 0.2, accuracy: 0.001)
        XCTAssertEqual(descriptor.attenuationColor, Vector3(0.7, 0.9, 1.0))
        XCTAssertEqual(descriptor.attenuationDistance, 4, accuracy: 0.001)
        XCTAssertEqual(descriptor.subsurface, 0.25, accuracy: 0.001)
        XCTAssertEqual(descriptor.subsurfaceColor, Vector3(0.8, 0.45, 0.35))
        XCTAssertEqual(descriptor.subsurfaceRadius, 0.12, accuracy: 0.001)
    }

    func testThrowsWhenMaterialXHasNoSupportedTextureInputs() async throws {
        let directory = try makeTemporaryDirectory()
        let materialURL = directory.appendingPathComponent("empty.mtlx")
        try Data("<materialx version=\"1.38\"/>".utf8).write(to: materialURL)

        let renderer = try XCTUnwrap(MaterialXStubRenderer())
        let registry = AssetRegistry(loaders: [MaterialXMaterialAssetLoader()])
        let context = AssetLoadingContext(renderer: renderer, registry: registry)

        do {
            _ = try await registry.load(
                AssetLoadRequest(url: materialURL, requestedKind: .material),
                context: context
            )
            XCTFail("Expected noSupportedMaterial error")
        } catch let error as MaterialXMaterialAssetLoaderError {
            XCTAssertEqual(error, .noSupportedMaterial(materialURL))
        }
    }

    private func makeTemporaryDirectory() throws -> URL {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString, isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        return directory
    }

    static let materialX = """
    <?xml version="1.0"?>
    <materialx version="1.38">
      <nodegraph name="Wood_NG">
        <tiledimage name="BaseColor_Map" type="color3">
          <input name="file" type="filename" value="wood_BaseColor.jpg" colorspace="srgb_texture"/>
          <input name="uvtiling" type="vector2" value="2, 3"/>
          <input name="uvoffset" type="vector2" value="0.25, 0.5"/>
        </tiledimage>
        <output name="BaseColor_Map_out" type="color3" nodename="BaseColor_Map"/>
        <tiledimage name="AmbientOcclusion_Map" type="color3">
          <input name="file" type="filename" value="wood_AmbientOcclusion.jpg" colorspace="linear_texture"/>
          <input name="uvtiling" type="vector2" value="2, 3"/>
        </tiledimage>
        <output name="AmbientOcclusion_Map_out" type="color3" nodename="AmbientOcclusion_Map"/>
        <tiledimage name="ORM_Map" type="color3">
          <input name="file" type="filename" value="wood_ORM.png" colorspace="linear_texture"/>
        </tiledimage>
        <output name="ORM_Map_out" type="color3" nodename="ORM_Map"/>
        <tiledimage name="Metallic_Map" type="float">
          <input name="file" type="filename" value="wood_Metallic.jpg" colorspace="linear_texture"/>
        </tiledimage>
        <output name="Metallic_Map_out" type="float" nodename="Metallic_Map"/>
        <tiledimage name="Normal_Map" type="vector3">
          <input name="file" type="filename" value="wood_Normal.png" colorspace="srgb_texture"/>
        </tiledimage>
        <normalmap name="Normalmap" type="vector3">
          <input name="in" type="vector3" nodename="Normal_Map"/>
        </normalmap>
        <output name="Normalmap_out" type="vector3" nodename="Normalmap"/>
        <tiledimage name="Roughness_Map" type="float">
          <input name="file" type="filename" value="wood_Roughness.jpg" colorspace="linear_texture"/>
        </tiledimage>
        <output name="Roughness_Map_out" type="float" nodename="Roughness_Map"/>
        <tiledimage name="Displacement_Map" type="float">
          <input name="file" type="filename" value="wood_Displacement.png" colorspace="linear_texture"/>
        </tiledimage>
        <output name="Displacement_Map_out" type="float" nodename="Displacement_Map"/>
        <tiledimage name="Emission_Map" type="color3">
          <input name="file" type="filename" value="wood_Emission.png" colorspace="linear_texture"/>
        </tiledimage>
        <output name="Emission_Map_out" type="color3" nodename="Emission_Map"/>
      </nodegraph>
      <standard_surface name="Wood" type="surfaceshader">
        <input name="base_color" type="color3" nodegraph="Wood_NG" output="BaseColor_Map_out"/>
        <input name="ambient_occlusion" type="color3" nodegraph="Wood_NG" output="AmbientOcclusion_Map_out"/>
        <input name="orm" type="color3" nodegraph="Wood_NG" output="ORM_Map_out"/>
        <input name="metalness" type="float" value="0" nodegraph="Wood_NG" output="Metallic_Map_out"/>
        <input name="metalness" type="float" value="0"/>
        <input name="specular" type="float" value="1"/>
        <input name="specular_roughness" type="float" value="0.35" nodegraph="Wood_NG" output="Roughness_Map_out"/>
        <input name="specular_roughness" type="float" value="0.35"/>
        <input name="coat" type="float" value="0.6"/>
        <input name="coat_roughness" type="float" value="0.18"/>
        <input name="sheen" type="float" value="0.35"/>
        <input name="sheen_color" type="color3" value="0.9, 0.7, 0.6"/>
        <input name="sheen_roughness" type="float" value="0.42"/>
        <input name="anisotropy" type="float" value="0.65"/>
        <input name="anisotropy_rotation" type="float" value="1.2"/>
        <input name="transmission" type="float" value="0.4"/>
        <input name="ior" type="float" value="1.33"/>
        <input name="thickness" type="float" value="0.2"/>
        <input name="attenuation_color" type="color3" value="0.7, 0.9, 1.0"/>
        <input name="attenuation_distance" type="float" value="4"/>
        <input name="subsurface" type="float" value="0.25"/>
        <input name="subsurface_color" type="color3" value="0.8, 0.45, 0.35"/>
        <input name="subsurface_radius" type="float" value="0.12"/>
        <input name="emission_color" type="color3" nodegraph="Wood_NG" output="Emission_Map_out"/>
        <input name="normal" type="vector3" nodegraph="Wood_NG" output="Normalmap_out"/>
        <input name="displacement" type="float" nodegraph="Wood_NG" output="Displacement_Map_out"/>
      </standard_surface>
    </materialx>
    """
}

@MainActor
private final class MaterialXStubRenderer: Renderer {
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

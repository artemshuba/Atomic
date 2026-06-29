import Foundation
import Testing
import AtomicBase
@testable import AtomicEditor

@Suite("AtomicEditor Project Store")
struct AtomicEditorProjectStoreTests {
    @Test("Creates atomic project package with default layout")
    func createsProjectPackageWithDefaultLayout() throws {
        let tempDirectory = try TemporaryEditorDirectory()
        let fixedDate = Date(timeIntervalSince1970: 1_800_000_000)
        let store = AtomicEditorProjectStore(now: { fixedDate })
        let packageURL = try store.packageURL(forProjectNamed: "Sample Project", in: tempDirectory.url)

        let project = try store.createProject(name: "Sample Project", at: packageURL)

        #expect(packageURL.lastPathComponent == "Sample Project.atomicproject")
        #expect(project.metadata.schemaVersion == 1)
        #expect(project.metadata.name == "Sample Project")
        #expect(project.metadata.mainScenePath == "Scenes/Main.ascene")
        #expect(project.metadata.createdAt == fixedDate)
        #expect(project.metadata.updatedAt == fixedDate)

        #expect(FileManager.default.fileExists(atPath: packageURL.path))
        #expect(FileManager.default.fileExists(atPath: packageURL.appendingPathComponent("Project.json").path))
        #expect(FileManager.default.fileExists(atPath: packageURL.appendingPathComponent("Scenes").path))
        #expect(FileManager.default.fileExists(atPath: packageURL.appendingPathComponent("Assets").path))
        #expect(FileManager.default.fileExists(atPath: packageURL.appendingPathComponent("Generated").path))
        #expect(FileManager.default.fileExists(atPath: packageURL.appendingPathComponent("Cache").path))
        #expect(FileManager.default.fileExists(atPath: packageURL.appendingPathComponent("Scenes/Main.ascene").path))

        let mainSceneData = try Data(contentsOf: packageURL.appendingPathComponent("Scenes/Main.ascene"))
        let mainSceneText = String(decoding: mainSceneData, as: UTF8.self)
        #expect(mainSceneText.contains("\"nodes\": []"))
    }

    @Test("Loads saved project metadata")
    func loadsSavedProjectMetadata() throws {
        let tempDirectory = try TemporaryEditorDirectory()
        let store = AtomicEditorProjectStore(now: { Date(timeIntervalSince1970: 1_800_000_000) })
        let packageURL = try store.packageURL(forProjectNamed: "Load Test", in: tempDirectory.url)
        let createdProject = try store.createProject(name: "Load Test", at: packageURL)

        let loadedProject = try store.loadProject(at: packageURL)

        #expect(loadedProject == createdProject)
        #expect(store.mainSceneURL(for: loadedProject, at: packageURL).lastPathComponent == "Main.ascene")
    }

    @Test("Scans project asset directory")
    func scansProjectAssetDirectory() throws {
        let tempDirectory = try TemporaryEditorDirectory()
        let store = AtomicEditorProjectStore()
        let packageURL = try store.packageURL(forProjectNamed: "Asset Test", in: tempDirectory.url)
        let project = try store.createProject(name: "Asset Test", at: packageURL)
        let assetsURL = project.layout.assetsURL(in: packageURL)

        try FileManager.default.createDirectory(
            at: assetsURL.appendingPathComponent("Materials"),
            withIntermediateDirectories: true
        )
        try FileManager.default.createDirectory(
            at: assetsURL.appendingPathComponent("Textures"),
            withIntermediateDirectories: true
        )
        try Data("mesh".utf8).write(to: assetsURL.appendingPathComponent("Cube.amesh"))
        try Data("material".utf8).write(to: assetsURL.appendingPathComponent("Materials/Oak.mtlx"))
        try Data("texture".utf8).write(to: assetsURL.appendingPathComponent("Textures/Oak_BaseColor.png"))

        let index = try EditorProjectAssetScanner().scan(project: project, at: packageURL)

        #expect(index.assets.map(\.relativePath) == [
            "Cube.amesh",
            "Materials/Oak.mtlx",
            "Textures/Oak_BaseColor.png"
        ])
        #expect(index.assets.map(\.kind) == [.mesh, .material, .texture])
        #expect(index.assets.first?.byteSize == 4)
    }

    @Test("Classifies ModelIO-backed scene formats as mesh assets")
    func classifiesModelIOBackedSceneFormatsAsMeshAssets() {
        for fileExtension in ["obj", "usdz", "usd", "usda", "usdc", "abc", "ply", "stl"] {
            let url = URL(fileURLWithPath: "/tmp/model.\(fileExtension)")
            #expect(EditorProjectAsset.Kind.infer(from: url) == .mesh)
            #expect(EditorProjectAsset(
                relativePath: "Meshes/model.\(fileExtension)",
                kind: .mesh,
                byteSize: 0,
                modifiedAt: nil
            ).sceneInsertionKind == .sceneAsset)
        }
    }

    @Test("Imports assets into project package without overwriting existing files")
    func importsAssetsIntoProjectPackageWithoutOverwritingExistingFiles() throws {
        let tempDirectory = try TemporaryEditorDirectory()
        let store = AtomicEditorProjectStore()
        let packageURL = try store.packageURL(forProjectNamed: "Import Test", in: tempDirectory.url)
        let project = try store.createProject(name: "Import Test", at: packageURL)
        let sourceDirectoryURL = tempDirectory.url.appendingPathComponent("Source Assets")
        try FileManager.default.createDirectory(at: sourceDirectoryURL, withIntermediateDirectories: true)

        let firstTextureURL = sourceDirectoryURL.appendingPathComponent("Oak.png")
        let secondTextureURL = sourceDirectoryURL.appendingPathComponent("Nested/Oak.png")
        let materialURL = sourceDirectoryURL.appendingPathComponent("Wall.amaterial")
        try FileManager.default.createDirectory(
            at: secondTextureURL.deletingLastPathComponent(),
            withIntermediateDirectories: true
        )
        try Data("first".utf8).write(to: firstTextureURL)
        try Data("second".utf8).write(to: secondTextureURL)
        try Data("material".utf8).write(to: materialURL)

        let imports = try store.importAssets(
            from: [firstTextureURL, secondTextureURL, materialURL],
            into: project,
            at: packageURL
        )
        let index = try EditorProjectAssetScanner().scan(project: project, at: packageURL)

        #expect(imports.map(\.relativePath) == [
            "Textures/Oak.png",
            "Textures/Oak 2.png",
            "Materials/Wall.amaterial"
        ])
        #expect(imports.map(\.kind) == [.texture, .texture, .material])
        #expect(index.assets.map(\.relativePath) == [
            "Materials/Wall.amaterial",
            "Textures/Oak 2.png",
            "Textures/Oak.png"
        ])

        let importedFirstData = try Data(contentsOf: packageURL.appendingPathComponent("Assets/Textures/Oak.png"))
        let importedSecondData = try Data(contentsOf: packageURL.appendingPathComponent("Assets/Textures/Oak 2.png"))
        #expect(String(decoding: importedFirstData, as: UTF8.self) == "first")
        #expect(String(decoding: importedSecondData, as: UTF8.self) == "second")
    }

    @Test("Imports MaterialX as editable material with texture companions")
    func importsMaterialXAsEditableMaterialWithTextureCompanions() throws {
        let tempDirectory = try TemporaryEditorDirectory()
        let store = AtomicEditorProjectStore()
        let packageURL = try store.packageURL(forProjectNamed: "MaterialX Import Test", in: tempDirectory.url)
        let project = try store.createProject(name: "MaterialX Import Test", at: packageURL)
        let sourceDirectoryURL = tempDirectory.url.appendingPathComponent("Source Assets")
        let textureDirectoryURL = sourceDirectoryURL.appendingPathComponent("textures")
        try FileManager.default.createDirectory(at: textureDirectoryURL, withIntermediateDirectories: true)

        let materialURL = sourceDirectoryURL.appendingPathComponent("Wood.mtlx")
        try Data(Self.materialX.utf8).write(to: materialURL)
        try Data("base".utf8).write(to: textureDirectoryURL.appendingPathComponent("Wood_BaseColor.png"))
        try Data("normal".utf8).write(to: textureDirectoryURL.appendingPathComponent("Wood_Normal.png"))
        try Data("emission".utf8).write(to: textureDirectoryURL.appendingPathComponent("Wood_Emission.png"))
        try Data("height".utf8).write(to: textureDirectoryURL.appendingPathComponent("Wood_Height.png"))

        let imports = try store.importAssets(from: [materialURL], into: project, at: packageURL)
        let index = try EditorProjectAssetScanner().scan(project: project, at: packageURL)

        #expect(imports.map(\.relativePath) == ["Materials/Wood.amaterial"])
        #expect(imports.map(\.kind) == [.material])
        #expect(Set(index.assets.map(\.relativePath)) == Set([
            "Materials/Wood.amaterial",
            "Materials/textures/Wood_BaseColor.png",
            "Materials/textures/Wood_Emission.png",
            "Materials/textures/Wood_Height.png",
            "Materials/textures/Wood_Normal.png"
        ]))

        let document = try store.loadMaterialDocument(at: "Materials/Wood.amaterial", in: project, at: packageURL)
        #expect(document.type == "textured")
        #expect(document.diffuseTexture == "textures/Wood_BaseColor.png")
        #expect(document.normalTexture == "textures/Wood_Normal.png")
        #expect(document.emissionTexture == "textures/Wood_Emission.png")
        #expect(document.displacementTexture == "textures/Wood_Height.png")
        #expect(document.roughness == 0.35)
        #expect(document.clearcoat == 0.6)
        #expect(document.uvTransform?.scale == [2, 3])

        let importedBaseColor = try Data(
            contentsOf: packageURL.appendingPathComponent("Assets/Materials/textures/Wood_BaseColor.png")
        )
        let importedNormal = try Data(
            contentsOf: packageURL.appendingPathComponent("Assets/Materials/textures/Wood_Normal.png")
        )
        let importedEmission = try Data(
            contentsOf: packageURL.appendingPathComponent("Assets/Materials/textures/Wood_Emission.png")
        )
        let importedHeight = try Data(
            contentsOf: packageURL.appendingPathComponent("Assets/Materials/textures/Wood_Height.png")
        )
        #expect(String(decoding: importedBaseColor, as: UTF8.self) == "base")
        #expect(String(decoding: importedNormal, as: UTF8.self) == "normal")
        #expect(String(decoding: importedEmission, as: UTF8.self) == "emission")
        #expect(String(decoding: importedHeight, as: UTF8.self) == "height")
    }

    @Test("Imports OBJ companion material and texture files")
    func importsOBJCompanionFiles() throws {
        let tempDirectory = try TemporaryEditorDirectory()
        let store = AtomicEditorProjectStore()
        let packageURL = try store.packageURL(forProjectNamed: "OBJ Import Test", in: tempDirectory.url)
        let project = try store.createProject(name: "OBJ Import Test", at: packageURL)
        let sourceDirectoryURL = tempDirectory.url.appendingPathComponent("Source Assets")
        try FileManager.default.createDirectory(at: sourceDirectoryURL, withIntermediateDirectories: true)

        let objURL = sourceDirectoryURL.appendingPathComponent("Chair.obj")
        let materialURL = sourceDirectoryURL.appendingPathComponent("Materials/Chair.mtl")
        let textureURL = sourceDirectoryURL.appendingPathComponent("Materials/Textures/Chair_BaseColor.png")
        try FileManager.default.createDirectory(
            at: textureURL.deletingLastPathComponent(),
            withIntermediateDirectories: true
        )
        try Data("mtllib Materials/Chair.mtl\nusemtl Chair\n".utf8).write(to: objURL)
        try Data("newmtl Chair\nmap_Kd Textures/Chair_BaseColor.png\n".utf8).write(to: materialURL)
        try Data("texture".utf8).write(to: textureURL)

        let imports = try store.importAssets(from: [objURL], into: project, at: packageURL)
        let meshesURL = packageURL.appendingPathComponent("Assets/Meshes")

        #expect(imports.map(\.relativePath) == ["Meshes/Chair.obj"])
        #expect(FileManager.default.fileExists(atPath: meshesURL.appendingPathComponent("Chair.obj").path))
        #expect(FileManager.default.fileExists(atPath: meshesURL.appendingPathComponent("Materials/Chair.mtl").path))
        #expect(FileManager.default.fileExists(atPath: meshesURL.appendingPathComponent("Materials/Textures/Chair_BaseColor.png").path))
    }

    @Test("Creates edits duplicates and deletes native material assets")
    func createsEditsDuplicatesAndDeletesNativeMaterialAssets() throws {
        let tempDirectory = try TemporaryEditorDirectory()
        let store = AtomicEditorProjectStore()
        let packageURL = try store.packageURL(forProjectNamed: "Material Asset Test", in: tempDirectory.url)
        let project = try store.createProject(name: "Material Asset Test", at: packageURL)

        let created = try store.createMaterialAsset(named: "Oak", in: project, at: packageURL)
        #expect(created.relativePath == "Materials/Oak.amaterial")
        #expect(created.kind == .material)

        var document = try store.loadMaterialDocument(at: created.relativePath, in: project, at: packageURL)
        document.color = [0.3, 0.5, 0.7]
        document.roughness = 0.25
        document.clearcoat = 0.6
        document.clearcoatRoughness = 0.18
        document.sheen = 0.35
        document.sheenTint = [0.9, 0.7, 0.6]
        document.sheenRoughness = 0.42
        document.anisotropy = 0.65
        document.anisotropyRotation = 1.2
        document.transmission = 0.4
        document.ior = 1.33
        document.thickness = 0.2
        document.attenuationColor = [0.7, 0.9, 1.0]
        document.attenuationDistance = 4
        document.subsurface = 0.25
        document.subsurfaceColor = [0.8, 0.45, 0.35]
        document.subsurfaceRadius = 0.12
        try store.saveMaterialDocument(document, at: created.relativePath, in: project, at: packageURL)

        let saved = try store.loadMaterialDocument(at: created.relativePath, in: project, at: packageURL)
        #expect(saved.color == [0.3, 0.5, 0.7])
        #expect(saved.roughness == 0.25)
        #expect(saved.clearcoat == 0.6)
        #expect(saved.clearcoatRoughness == 0.18)
        #expect(saved.sheen == 0.35)
        #expect(saved.sheenTint == [0.9, 0.7, 0.6])
        #expect(saved.sheenRoughness == 0.42)
        #expect(saved.anisotropy == 0.65)
        #expect(saved.anisotropyRotation == 1.2)
        #expect(saved.transmission == 0.4)
        #expect(saved.ior == 1.33)
        #expect(saved.thickness == 0.2)
        #expect(saved.attenuationColor == [0.7, 0.9, 1.0])
        #expect(saved.attenuationDistance == 4)
        #expect(saved.subsurface == 0.25)
        #expect(saved.subsurfaceColor == [0.8, 0.45, 0.35])
        #expect(saved.subsurfaceRadius == 0.12)

        let duplicated = try store.duplicateAsset(relativePath: created.relativePath, in: project, at: packageURL)
        #expect(duplicated.relativePath == "Materials/Oak 2.amaterial")

        try store.deleteAsset(relativePath: created.relativePath, in: project, at: packageURL)
        let index = try EditorProjectAssetScanner().scan(project: project, at: packageURL)
        #expect(index.assets.map(\.relativePath) == ["Materials/Oak 2.amaterial"])
    }

    @Test("Save returns project with updated metadata")
    func saveReturnsProjectWithUpdatedMetadata() throws {
        let tempDirectory = try TemporaryEditorDirectory()
        let createdAt = Date(timeIntervalSince1970: 1_800_000_000)
        let updatedAt = Date(timeIntervalSince1970: 1_800_000_100)
        let createStore = AtomicEditorProjectStore(now: { createdAt })
        let saveStore = AtomicEditorProjectStore(now: { updatedAt })
        let packageURL = try createStore.packageURL(forProjectNamed: "Save Test", in: tempDirectory.url)
        let createdProject = try createStore.createProject(name: "Save Test", at: packageURL)

        let savedProject = try saveStore.save(createdProject, at: packageURL)
        let loadedProject = try saveStore.loadProject(at: packageURL)

        #expect(savedProject.metadata.createdAt == createdProject.metadata.createdAt)
        #expect(savedProject.metadata.updatedAt == updatedAt)
        #expect(loadedProject == savedProject)
    }

    @Test("Save can replace main scene payload")
    func saveCanReplaceMainScenePayload() throws {
        let tempDirectory = try TemporaryEditorDirectory()
        let store = AtomicEditorProjectStore()
        let packageURL = try store.packageURL(forProjectNamed: "Scene Save Test", in: tempDirectory.url)
        let createdProject = try store.createProject(name: "Scene Save Test", at: packageURL)
        let sceneData = Data("""
        {
          "version": 1,
          "nodes": [
            { "name": "Saved Empty Group" }
          ]
        }
        """.utf8)

        try store.save(createdProject, at: packageURL, sceneData: sceneData)

        let savedSceneData = try Data(contentsOf: packageURL.appendingPathComponent("Scenes/Main.ascene"))
        #expect(savedSceneData == sceneData)
    }

    @Test("Save writes the active scene to its own path and leaves the main scene untouched")
    func saveTargetsActiveSceneRelativePath() throws {
        let tempDirectory = try TemporaryEditorDirectory()
        let store = AtomicEditorProjectStore()
        let packageURL = try store.packageURL(forProjectNamed: "Multi Scene", in: tempDirectory.url)
        let createdProject = try store.createProject(name: "Multi Scene", at: packageURL)

        let mainSceneURL = packageURL.appendingPathComponent("Scenes/Main.ascene")
        let mainBefore = try Data(contentsOf: mainSceneURL)
        let level2Data = Data("""
        {
          "version": 1,
          "nodes": [
            { "name": "Level 2 Root" }
          ]
        }
        """.utf8)

        try store.save(
            createdProject,
            at: packageURL,
            sceneData: level2Data,
            sceneRelativePath: "Scenes/Level2.ascene"
        )

        let level2Written = try Data(contentsOf: packageURL.appendingPathComponent("Scenes/Level2.ascene"))
        #expect(level2Written == level2Data)
        // Saving a non-main scene must not clobber the main scene.
        let mainAfter = try Data(contentsOf: mainSceneURL)
        #expect(mainAfter == mainBefore)
    }

    @Test("Save As copies the full project package and updates metadata")
    func saveAsCopiesFullProjectPackageAndUpdatesMetadata() throws {
        let tempDirectory = try TemporaryEditorDirectory()
        let sourceStore = AtomicEditorProjectStore(now: { Date(timeIntervalSince1970: 1_800_000_000) })
        let saveAsStore = AtomicEditorProjectStore(now: { Date(timeIntervalSince1970: 1_800_000_200) })
        let sourceURL = try sourceStore.packageURL(forProjectNamed: "Original", in: tempDirectory.url)
        let destinationURL = try sourceStore.packageURL(forProjectNamed: "Copy", in: tempDirectory.url)
        let project = try sourceStore.createProject(name: "Original", at: sourceURL)
        _ = try sourceStore.createMaterialAsset(named: "Wall Paint", in: project, at: sourceURL)
        let sceneData = Data("""
        {
          "version": 1,
          "nodes": [
            { "name": "Copied Scene" }
          ]
        }
        """.utf8)

        let copiedProject = try saveAsStore.saveAs(
            project,
            from: sourceURL,
            to: destinationURL,
            sceneData: sceneData
        )

        let loadedCopy = try saveAsStore.loadProject(at: destinationURL)
        #expect(copiedProject == loadedCopy)
        #expect(loadedCopy.metadata.name == "Copy")
        #expect(loadedCopy.metadata.createdAt == project.metadata.createdAt)
        #expect(loadedCopy.metadata.updatedAt == Date(timeIntervalSince1970: 1_800_000_200))
        #expect(FileManager.default.fileExists(atPath: destinationURL.appendingPathComponent("Assets/Materials/Wall Paint.amaterial").path))
        #expect(try Data(contentsOf: destinationURL.appendingPathComponent("Scenes/Main.ascene")) == sceneData)
        #expect(try Data(contentsOf: sourceURL.appendingPathComponent("Scenes/Main.ascene")) != sceneData)
    }

    @Test("Save reports missing main scene when no replacement payload is provided")
    func saveReportsMissingMainSceneWhenNoReplacementPayloadIsProvided() throws {
        let tempDirectory = try TemporaryEditorDirectory()
        let store = AtomicEditorProjectStore()
        let packageURL = try store.packageURL(forProjectNamed: "Broken Save", in: tempDirectory.url)
        let project = try store.createProject(name: "Broken Save", at: packageURL)
        let mainSceneURL = packageURL.appendingPathComponent("Scenes/Main.ascene")
        try FileManager.default.removeItem(at: mainSceneURL)

        #expect(throws: AtomicEditorProjectStoreError.missingMainScene(mainSceneURL)) {
            try store.save(project, at: packageURL)
        }
    }

    @Test("Rejects non atomic project package URLs")
    func rejectsNonAtomicProjectPackageURLs() throws {
        let tempDirectory = try TemporaryEditorDirectory()
        let store = AtomicEditorProjectStore()
        let invalidURL = tempDirectory.url.appendingPathComponent("PlainFolder")

        #expect(throws: AtomicEditorProjectStoreError.invalidProjectExtension(invalidURL)) {
            try store.createProject(name: "Invalid", at: invalidURL)
        }
    }

    @Test("Reports missing main scene on load")
    func reportsMissingMainSceneOnLoad() throws {
        let tempDirectory = try TemporaryEditorDirectory()
        let store = AtomicEditorProjectStore()
        let packageURL = try store.packageURL(forProjectNamed: "Broken", in: tempDirectory.url)
        try store.createProject(name: "Broken", at: packageURL)

        let mainSceneURL = packageURL.appendingPathComponent("Scenes/Main.ascene")
        try FileManager.default.removeItem(at: mainSceneURL)

        #expect(throws: AtomicEditorProjectStoreError.missingMainScene(mainSceneURL)) {
            try store.loadProject(at: packageURL)
        }
    }

    @Test("Rejects asset paths that resolve outside the Assets directory")
    func rejectsAssetPathsThatResolveOutsideAssetsDirectory() throws {
        let tempDirectory = try TemporaryEditorDirectory()
        let store = AtomicEditorProjectStore()
        let packageURL = try store.packageURL(forProjectNamed: "Traversal", in: tempDirectory.url)
        let project = try store.createProject(name: "Traversal", at: packageURL)

        let escapingPaths = [
            "../Project.json",
            "Materials/../../Project.json",
            "..",
            ""
        ]
        for escapingPath in escapingPaths {
            #expect(throws: AtomicEditorProjectStoreError.assetPathEscapesAssetsDirectory(escapingPath)) {
                try store.deleteAsset(relativePath: escapingPath, in: project, at: packageURL)
            }
        }

        // The metadata file targeted by the escaping paths must survive.
        #expect(FileManager.default.fileExists(atPath: packageURL.appendingPathComponent("Project.json").path))

        // Loading and saving through escaping paths must fail the same way.
        #expect(throws: AtomicEditorProjectStoreError.assetPathEscapesAssetsDirectory("../Project.json")) {
            _ = try store.loadMaterialDocument(at: "../Project.json", in: project, at: packageURL)
        }
        #expect(throws: AtomicEditorProjectStoreError.assetPathEscapesAssetsDirectory("../Scenes/Main.ascene")) {
            try store.saveMaterialDocument(
                AtomicMaterialAssetDocument(),
                at: "../Scenes/Main.ascene",
                in: project,
                at: packageURL
            )
        }

        // A normal nested path keeps working.
        let created = try store.createMaterialAsset(named: "Wood", in: project, at: packageURL)
        _ = try store.loadMaterialDocument(at: created.relativePath, in: project, at: packageURL)
        #expect(created.relativePath == "Materials/Wood.amaterial")
    }

    static let materialX = """
    <?xml version="1.0"?>
    <materialx version="1.38">
      <nodegraph name="Wood_NG">
        <tiledimage name="BaseColor_Map" type="color3">
          <input name="file" type="filename" value="textures/Wood_BaseColor.png" colorspace="srgb_texture"/>
          <input name="uvtiling" type="vector2" value="2, 3"/>
        </tiledimage>
        <output name="BaseColor_Map_out" type="color3" nodename="BaseColor_Map"/>
        <tiledimage name="Normal_Map" type="vector3">
          <input name="file" type="filename" value="textures/Wood_Normal.png" colorspace="linear_texture"/>
        </tiledimage>
        <normalmap name="Normalmap" type="vector3">
          <input name="in" type="vector3" nodename="Normal_Map"/>
        </normalmap>
        <output name="Normalmap_out" type="vector3" nodename="Normalmap"/>
        <tiledimage name="Height_Map" type="float">
          <input name="file" type="filename" value="textures/Wood_Height.png" colorspace="linear_texture"/>
        </tiledimage>
        <output name="Height_Map_out" type="float" nodename="Height_Map"/>
        <tiledimage name="Emission_Map" type="color3">
          <input name="file" type="filename" value="textures/Wood_Emission.png" colorspace="linear_texture"/>
        </tiledimage>
        <output name="Emission_Map_out" type="color3" nodename="Emission_Map"/>
      </nodegraph>
      <standard_surface name="Wood" type="surfaceshader">
        <input name="base_color" type="color3" nodegraph="Wood_NG" output="BaseColor_Map_out"/>
        <input name="specular_roughness" type="float" value="0.35"/>
        <input name="coat" type="float" value="0.6"/>
        <input name="emission_color" type="color3" nodegraph="Wood_NG" output="Emission_Map_out"/>
        <input name="normal" type="vector3" nodegraph="Wood_NG" output="Normalmap_out"/>
        <input name="displacement" type="float" nodegraph="Wood_NG" output="Height_Map_out"/>
      </standard_surface>
    </materialx>
    """
}

private struct TemporaryEditorDirectory {
    let url: URL

    init() throws {
        url = FileManager.default.temporaryDirectory
            .appendingPathComponent("AtomicEditorProjectStoreTests")
            .appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
    }
}

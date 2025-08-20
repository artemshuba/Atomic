import Foundation
import Metal
import MetalKit

/// Manages loading and caching of all game assets (meshes, textures, shaders)
class AssetManager {
    private let device: MTLDevice
    
    // MARK: - Asset Caches
    private var loadedMeshes: [String: Mesh] = [:]
    private var loadedTextures: [String: MTLTexture] = [:]
    private var loadedShaders: [String: MTLLibrary] = [:]
    
    init(device: MTLDevice) {
        self.device = device
    }
    
    // MARK: - Mesh Loading
    
    /// Load a mesh from file name, returns cached version if already loaded
    func loadMesh(named fileName: String) async throws -> Mesh {
        // Return cached mesh if available
        if let cachedMesh = loadedMeshes[fileName] {
            return cachedMesh
        }
        
        // Load mesh based on file extension
        let mesh: Mesh
        if fileName.hasSuffix(".obj") {
            // Remove .obj extension since OBJLoader.loadMesh expects filename without extension
            let fileNameWithoutExtension = String(fileName.dropLast(4))
            mesh = try await OBJLoader.loadMesh(from: fileNameWithoutExtension)
        } else {
            throw AssetError.unsupportedFileType(fileName)
        }
        
        // Cache the mesh
        loadedMeshes[fileName] = mesh
        
        return mesh
    }
    
    /// Load BSP map and return scene objects
    func loadBspMap(from fileName: String) async throws -> [SceneObject] {
        // Remove .bsp extension since BSPLoader.loadMap expects filename without extension
        let fileNameWithoutExtension = String(fileName.dropLast(4))
        let bspMap = try await BSPLoader.loadMap(from: fileNameWithoutExtension)
        
        // Convert BSP to SceneObjects
        let objects = BSPLoader.convertToSceneObjects(bspMap)
        
        return objects
    }
    
    // MARK: - Texture Loading
    
    /// Load a texture from file name, returns cached version if already loaded
    func loadTexture(named fileName: String) async throws -> MTLTexture {
        // Return cached texture if available
        if let cachedTexture = loadedTextures[fileName] {
            return cachedTexture
        }
        
        // Load texture using MTKTextureLoader
        let textureLoader = MTKTextureLoader(device: device)
        let options: [MTKTextureLoader.Option: Any] = [
            .textureUsage: MTLTextureUsage.shaderRead.rawValue,
            .generateMipmaps: true
        ]
        
        do {
            let texture = try await textureLoader.newTexture(name: fileName, scaleFactor: 1.0, bundle: Bundle.main, options: options)
            loadedTextures[fileName] = texture
            return texture
        } catch {
            throw AssetError.textureLoadFailed(fileName, error)
        }
    }
    
    // MARK: - Shader Loading
    
    /// Load a shader library from file name, returns cached version if already loaded
    func loadShader(named fileName: String) async throws -> MTLLibrary {
        // Return cached shader if available
        if let cachedShader = loadedShaders[fileName] {
            return cachedShader
        }
        
        // Load shader from bundle
        guard Bundle.main.url(forResource: fileName, withExtension: "metal") != nil else {
            throw AssetError.shaderNotFound(fileName)
        }
        
        do {
            guard let library = device.makeDefaultLibrary() else {
                throw AssetError.shaderLoadFailed(fileName, NSError(domain: "AssetManager", code: -1, userInfo: [NSLocalizedDescriptionKey: "Failed to create default library"]))
            }
            loadedShaders[fileName] = library
            return library
        } catch {
            throw AssetError.shaderLoadFailed(fileName, error)
        }
    }
    
    // MARK: - Resource Management
    
    /// Preload an asset without returning it (useful for background loading)
    func preloadAsset(named fileName: String) async throws {
        if fileName.hasSuffix(".obj") || fileName.hasSuffix(".bsp") {
            _ = try await loadMesh(named: fileName)
        } else if fileName.hasSuffix(".png") || fileName.hasSuffix(".jpg") {
            _ = try await loadTexture(named: fileName)
        } else if fileName.hasSuffix(".metal") {
            _ = try await loadShader(named: fileName)
        } else {
            throw AssetError.unsupportedFileType(fileName)
        }
    }
    
    /// Unload a specific asset from cache
    func unloadAsset(named fileName: String) {
        loadedMeshes.removeValue(forKey: fileName)
        loadedTextures.removeValue(forKey: fileName)
        loadedShaders.removeValue(forKey: fileName)
    }
    
    /// Clear all loaded assets
    func clearCache() {
        loadedMeshes.removeAll()
        loadedTextures.removeAll()
        loadedShaders.removeAll()
    }
    
    /// Get information about a loaded asset
    func getAssetInfo(named fileName: String) -> AssetInfo? {
        if loadedMeshes[fileName] != nil {
            return AssetInfo(type: .mesh, fileName: fileName)
        } else if loadedTextures[fileName] != nil {
            return AssetInfo(type: .texture, fileName: fileName)
        } else if loadedShaders[fileName] != nil {
            return AssetInfo(type: .shader, fileName: fileName)
        }
        return nil
    }
}

// MARK: - Supporting Types

/// Information about a loaded asset
struct AssetInfo {
    let type: AssetType
    let fileName: String
}

/// Types of assets that can be loaded
enum AssetType {
    case mesh
    case texture
    case shader
}

/// Errors that can occur during asset loading
enum AssetError: Error, LocalizedError {
    case unsupportedFileType(String)
    case textureLoadFailed(String, Error)
    case shaderNotFound(String)
    case shaderLoadFailed(String, Error)
    
    var errorDescription: String? {
        switch self {
        case .unsupportedFileType(let fileName):
            return "Unsupported file type for: \(fileName)"
        case .textureLoadFailed(let fileName, let error):
            return "Failed to load texture \(fileName): \(error.localizedDescription)"
        case .shaderNotFound(let fileName):
            return "Shader file not found: \(fileName)"
        case .shaderLoadFailed(let fileName, let error):
            return "Failed to load shader \(fileName): \(error.localizedDescription)"
        }
    }
}

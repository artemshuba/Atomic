import Foundation

/// Manages loading and caching of all game assets (meshes, textures, shaders)
/// This class is completely graphics API agnostic
class AssetManager {
    private let graphicsDevice: GraphicsDevice
    
    // MARK: - Asset Caches
    private var loadedMeshes: [String: Mesh] = [:]
    private var loadedTextures: [String: Texture] = [:]
    private var loadedShaders: [String: Shader] = [:]
    
    init(graphicsDevice: GraphicsDevice) {
        self.graphicsDevice = graphicsDevice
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
        
        // Create BSPLoader with graphics device
        let bspLoader = BSPLoader(graphicsDevice: graphicsDevice)
        
        // Load and convert BSP to SceneObjects
        let objects = try await bspLoader.load(from: fileNameWithoutExtension)
        
        return objects
    }
    
    // MARK: - Texture Loading
    
    /// Load a texture from file name, returns cached version if already loaded
    func loadTexture(named fileName: String) async throws -> Texture {
        // Return cached texture if available
        if let cachedTexture = loadedTextures[fileName] {
            return cachedTexture
        }
        
        // Load texture data from bundle
        guard let url = Bundle.main.url(forResource: fileName, withExtension: nil) else {
            throw AssetError.textureNotFound(fileName)
        }
        
        let data = try Data(contentsOf: url)
        
        // Create texture through graphics device
        let texture = graphicsDevice.createTexture(from: data, width: 0, height: 0) // TODO: Get actual dimensions
        
        // Cache the texture
        loadedTextures[fileName] = texture
        
        return texture
    }

    // MARK: - Shader Loading
    
    /// Load a shader from file name, returns cached version if already loaded
    func loadShader(named fileName: String) async throws -> Shader {
        // Return cached shader if available
        if let cachedShader = loadedShaders[fileName] {
            return cachedShader
        }
        
        // Load shader source from bundle
        guard let url = Bundle.main.url(forResource: fileName, withExtension: "metal") else {
            throw AssetError.shaderNotFound(fileName)
        }
        
        let source = try String(contentsOf: url, encoding: .utf8)
        
        // Create shader through graphics device
        let shader = graphicsDevice.createShader(from: source, type: .fragment) // TODO: Determine shader type
        
        // Cache the shader
        loadedShaders[fileName] = shader
        
        return shader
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
    case textureNotFound(String)
    case shaderNotFound(String)
    
    var errorDescription: String? {
        switch self {
        case .unsupportedFileType(let fileName):
            return "Unsupported file type for: \(fileName)"
        case .textureNotFound(let fileName):
            return "Texture file not found: \(fileName)"
        case .shaderNotFound(let fileName):
            return "Shader file not found: \(fileName)"
        }
    }
}

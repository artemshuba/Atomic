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
    
    // Cached palette
    private var cachedPalette: [SIMD4<UInt8>]?
    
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
        
        // Convert BSP to SceneObjects with textures
        let objects = try BSPLoader.convertToSceneObjects(bspMap, assetManager: self)
        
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
    
    /// Create Metal texture from BSP texture data (RGBA format for compatibility)
    func createTextureFromBSP(_ bspTexture: BSPLoader.BSPTexture) throws -> MTLTexture {
        // Check if already cached
        let cacheKey = "bsp_\(bspTexture.name)"
        if let cachedTexture = loadedTextures[cacheKey] {
            return cachedTexture
        }
        
        // Convert BSP grayscale to RGBA for maximum compatibility
        let textureDescriptor = MTLTextureDescriptor()
        textureDescriptor.textureType = .type2D
        textureDescriptor.pixelFormat = .rgba8Unorm // Use RGBA for compatibility
        textureDescriptor.width = Int(bspTexture.width)
        textureDescriptor.height = Int(bspTexture.height)
        textureDescriptor.mipmapLevelCount = max(1, bspTexture.mipData.count)
        textureDescriptor.usage = MTLTextureUsage.shaderRead
        
        guard let texture = device.makeTexture(descriptor: textureDescriptor) else {
            throw AssetError.textureLoadFailed(bspTexture.name, NSError(domain: "AssetManager", code: -1, userInfo: [NSLocalizedDescriptionKey: "Failed to create Metal texture"]))
        }
        
        // Convert grayscale mip data to RGBA
        for (level, mipData) in bspTexture.mipData.enumerated() {
            let mipWidth = max(1, Int(bspTexture.width) >> level)
            let mipHeight = max(1, Int(bspTexture.height) >> level)
            
            // Convert grayscale to RGBA using color palette
            let palette = loadQuakePalette()
            var rgbaData = Data(capacity: mipWidth * mipHeight * 4)
            for byte in mipData {
                let color = palette[Int(byte)]
                rgbaData.append(color.x)  // R
                rgbaData.append(color.y)  // G  
                rgbaData.append(color.z)  // B
                rgbaData.append(color.w)  // A
            }
            
            let bytesPerRow = mipWidth * 4 // 4 bytes per pixel for RGBA
            
            texture.replace(
                region: MTLRegionMake2D(0, 0, mipWidth, mipHeight),
                mipmapLevel: level,
                withBytes: rgbaData.withUnsafeBytes { $0.baseAddress! },
                bytesPerRow: bytesPerRow
            )
        }
        

        
        // Cache the texture
        loadedTextures[cacheKey] = texture
        
        return texture
    }
    
    // MARK: - Color Palette Helper
    
    /// Load Quake color palette from palette.lmp file, with fallback to hardcoded palette
    private func loadQuakePalette() -> [SIMD4<UInt8>] {
        // Return cached palette if available
        if let cached = cachedPalette {
            return cached
        }
        
        // Try to load palette from file first
        if let palette = loadPaletteFromFile() {
            cachedPalette = palette
            return palette
        }
        
        // Fallback to hardcoded palette
        let palette = getHardcodedQuakePalette()
        cachedPalette = palette
        return palette
    }
    
    /// Load palette from palette.lmp file
    private func loadPaletteFromFile() -> [SIMD4<UInt8>]? {
        guard let url = Bundle.main.url(forResource: "palette", withExtension: "lmp") else {
            return nil
        }
        
        do {
            let data = try Data(contentsOf: url)
            
            // palette.lmp contains 256 RGB entries (3 bytes each = 768 bytes total)
            guard data.count == 768 else {
                return nil
            }
            
            var palette: [SIMD4<UInt8>] = []
            
            // Read 256 RGB triplets
            for i in 0..<256 {
                let offset = i * 3
                let r = data[offset]
                let g = data[offset + 1]
                let b = data[offset + 2]
                palette.append(SIMD4<UInt8>(r, g, b, 255))
            }
            
            return palette
            
        } catch {
            return nil
        }
    }
    
    /// Get the hardcoded Quake color palette as fallback
    private func getHardcodedQuakePalette() -> [SIMD4<UInt8>] {
        // Original Quake palette (256 RGB colors)
        // This is a subset of the full palette focusing on common colors
        let quakePalette: [(UInt8, UInt8, UInt8)] = [
            // Colors 0-15: Black to dark greys
            (0,0,0), (15,15,15), (31,31,31), (47,47,47), (63,63,63), (75,75,75), (91,91,91), (107,107,107),
            (123,123,123), (139,139,139), (155,155,155), (171,171,171), (187,187,187), (203,203,203), (219,219,219), (235,235,235),
            
            // Colors 16-31: Browns and earth tones
            (15,11,7), (23,15,11), (31,23,11), (39,27,15), (47,35,19), (55,43,23), (63,47,23), (75,55,27),
            (83,59,27), (91,67,31), (99,75,31), (107,83,31), (115,87,31), (123,95,35), (131,103,35), (143,111,35),
            
            // Colors 32-47: More earth tones and oranges
            (11,7,0), (19,15,0), (27,23,0), (35,31,0), (43,35,15), (51,47,19), (59,55,23), (67,59,31),
            (75,67,35), (83,75,39), (91,83,47), (99,91,51), (107,99,55), (115,107,59), (123,115,67), (131,123,71),
            
            // Colors 48-63: Reds
            (23,7,0), (35,15,0), (47,27,0), (55,31,7), (67,39,11), (75,47,15), (87,55,23), (95,63,31),
            (103,75,39), (111,83,47), (123,95,55), (131,107,63), (143,119,75), (151,131,87), (163,143,95), (171,151,103),
            
            // Colors 64-79: More reds and pinks
            (35,19,7), (47,23,11), (59,31,15), (75,39,23), (87,51,31), (99,63,39), (115,75,51), (127,87,63),
            (143,99,75), (155,115,87), (171,131,99), (187,147,115), (199,159,127), (215,175,143), (227,191,159), (239,207,171),
            
            // Colors 80-95: Yellows and golds
            (15,15,7), (23,23,11), (31,31,15), (39,39,23), (47,47,31), (55,55,39), (63,63,47), (71,71,55),
            (79,79,63), (91,91,71), (99,99,79), (107,107,87), (115,115,95), (127,127,103), (135,135,111), (143,143,119),
            
            // Colors 96-111: Greens
            (7,23,7), (15,31,15), (23,39,23), (31,47,31), (39,55,39), (47,63,47), (55,75,55), (63,83,63),
            (71,95,71), (79,103,79), (91,111,91), (99,123,99), (107,131,107), (119,139,119), (127,151,127), (135,159,135),
            
            // Colors 112-127: More greens and cyans
            (7,15,23), (15,23,31), (23,31,39), (31,39,47), (39,47,55), (47,55,63), (55,67,71), (63,75,79),
            (71,83,91), (79,95,99), (91,107,107), (99,115,119), (107,127,127), (119,135,139), (127,147,147), (135,155,155),
            
            // Colors 128-143: Blues
            (7,7,15), (15,15,23), (23,23,31), (31,31,39), (39,39,47), (47,47,55), (55,55,67), (63,63,75),
            (71,71,83), (79,79,95), (91,91,103), (99,99,115), (107,107,127), (115,115,135), (127,127,147), (135,135,155),
            
            // Colors 144-159: More blues and purples
            (15,7,23), (23,15,31), (31,23,39), (39,31,47), (47,39,55), (55,47,63), (67,55,75), (75,63,83),
            (83,75,95), (95,87,107), (103,99,115), (115,107,127), (127,119,139), (139,131,151), (151,143,163), (159,155,171),
            
            // Colors 160-175: Purples and magentas
            (23,7,15), (31,15,23), (39,23,31), (47,31,39), (55,39,47), (67,47,55), (75,55,67), (87,67,75),
            (95,75,87), (107,87,99), (119,99,111), (131,111,123), (143,127,135), (159,143,147), (171,159,159), (187,175,171),
            
            // Colors 176-191: Light colors
            (199,199,199), (207,207,207), (215,215,215), (223,223,223), (231,231,231), (239,239,239), (247,247,247), (255,255,255),
            (255,243,227), (255,235,199), (255,227,171), (255,215,143), (255,207,115), (255,195,87), (255,187,59), (255,175,31),
            
            // Colors 192-207: Bright yellows and oranges
            (255,167,7), (255,155,0), (239,143,0), (223,135,0), (207,127,0), (191,119,0), (175,111,0), (159,103,0),
            (143,95,0), (127,87,0), (111,79,0), (95,71,0), (79,63,0), (67,55,0), (55,47,0), (39,39,0),
            
            // Colors 208-223: Bright reds
            (255,0,0), (239,0,0), (227,0,0), (215,0,0), (203,0,0), (191,0,0), (179,0,0), (167,0,0),
            (155,0,0), (139,0,0), (127,0,0), (115,0,0), (103,0,0), (87,0,0), (75,0,0), (63,0,0),
            
            // Colors 224-239: Bright greens
            (0,255,0), (0,239,0), (0,227,0), (0,215,0), (0,203,0), (0,191,0), (0,179,0), (0,167,0),
            (0,155,0), (0,143,0), (0,131,0), (0,119,0), (0,107,0), (0,95,0), (0,83,0), (0,71,0),
            
            // Colors 240-255: Bright blues and special colors
            (0,0,255), (0,0,239), (0,0,227), (0,0,215), (0,0,203), (0,0,191), (0,0,179), (0,0,167),
            (0,0,155), (0,0,143), (0,0,131), (0,0,119), (0,0,107), (0,0,95), (0,0,83), (255,255,255)
        ]
        
        // Convert to SIMD4<UInt8> format
        return quakePalette.map { SIMD4<UInt8>($0.0, $0.1, $0.2, 255) }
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

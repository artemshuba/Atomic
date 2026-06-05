import Foundation
import HardcoreEngine

public class TerrainChunk: Node {
    public let chunkX: Int
    public let chunkZ: Int
    public let size: Float
    public let resolution: Int
    
    private var heights: [Float] = []
    
    public init(chunkX: Int, chunkZ: Int, size: Float = 32.0, resolution: Int = 32) {
        self.chunkX = chunkX
        self.chunkZ = chunkZ
        self.size = size
        self.resolution = resolution
        super.init(name: "TerrainChunk_\(chunkX)_\(chunkZ)")
        
        self.position = Vector3(Float(chunkX) * size, 0, Float(chunkZ) * size)
        generateMesh()
    }
    
    public func getHeight(localX: Float, localZ: Float) -> Float {
        // Map local coordinates (0...size) to grid coordinates (0...resolution)
        let gridX = (localX / size) * Float(resolution)
        let gridZ = (localZ / size) * Float(resolution)
        
        // Clamp to grid
        if gridX < 0 || gridX > Float(resolution) || gridZ < 0 || gridZ > Float(resolution) {
            return 0 // Should not happen if we check bounds correctly before calling
        }
        
        let x0 = Int(floor(gridX))
        let z0 = Int(floor(gridZ))
        let x1 = min(x0 + 1, resolution)
        let z1 = min(z0 + 1, resolution)
        
        let tx = gridX - Float(x0)
        let tz = gridZ - Float(z0)
        
        // Bilinear interpolation
        let h00 = getHeightAt(x: x0, z: z0)
        let h10 = getHeightAt(x: x1, z: z0)
        let h01 = getHeightAt(x: x0, z: z1)
        let h11 = getHeightAt(x: x1, z: z1)
        
        let h0 = h00 * (1 - tx) + h10 * tx
        let h1 = h01 * (1 - tx) + h11 * tx
        
        return h0 * (1 - tz) + h1 * tz
    }
    
    private func getHeightAt(x: Int, z: Int) -> Float {
        let index = z * (resolution + 1) + x
        if index >= 0 && index < heights.count {
            return heights[index]
        }
        return 0
    }
    
    private func generateMesh() {
        var vertices: [Vertex] = []
        var indices: [UInt16] = []
        heights = []
        
        let step = size / Float(resolution)
        let uvStep = 1.0 / Float(resolution)
        
        // Generate Vertices
        for z in 0...resolution {
            for x in 0...resolution {
                let xPos = Float(x) * step
                let zPos = Float(z) * step
                
                // World coordinates for noise
                let worldX = position.x + xPos
                let worldZ = position.z + zPos
                
                // Biome Noise (Low frequency)
                let biomeScale: Float = 0.002 // Even larger biomes
                let biome = Noise.perlin2D(x: worldX * biomeScale, y: worldZ * biomeScale)
                
                var height: Float = 0
                
                if biome < 0.0 {
                    // Plains / Hills (Smoother)
                    let noiseScale: Float = 0.02 // Lower frequency for smoother hills
                    height = Noise.fbm(x: worldX * noiseScale, y: worldZ * noiseScale, octaves: 2, persistence: 0.4, lacunarity: 2.0) * 4.0
                    // Flatten out water level
                    if height < 0 { height *= 0.2 }
                } else {
                    // Mountains (Smoother base, sharp ridges)
                    let noiseScale: Float = 0.01 // Large mountains
                    let baseHeight = Noise.fbm(x: worldX * noiseScale, y: worldZ * noiseScale, octaves: 3, persistence: 0.5, lacunarity: 2.0) * 30.0
                    let ridges = Noise.ridge(x: worldX * noiseScale, y: worldZ * noiseScale, octaves: 4) * 40.0
                    
                    // Blend based on biome strength
                    height = baseHeight + ridges * biome
                }
                
                heights.append(height)
                
                // Calculate Normal (Finite Difference)
                // Note: This is expensive to re-calculate noise 4 times per vertex.
                // Ideally we'd generate a heightmap array first, then compute normals from that.
                // For now, let's just use Up normal for flat shading look or approximate.
                // Or keep it simple.
                
                let normal = Vector3(0, 1, 0) // Placeholder, we'll use flat shading via vertex duplication or just smooth normals
                
                // Vertex Coloring based on Height and Slope
                var color = Vector3(0.2, 0.8, 0.2) // Default Grass
                
                if height < 0.5 {
                    color = Vector3(0.2, 0.4, 0.8) // Water/Blue
                } else if height < 2.0 {
                    color = Vector3(0.8, 0.7, 0.4) // Sand/Dirt
                } else if height < 20.0 {
                    color = Vector3(0.2, 0.6, 0.1) // Grass
                } else if height < 45.0 {
                    color = Vector3(0.5, 0.5, 0.5) // Rock
                } else {
                    color = Vector3(1.0, 1.0, 1.0) // Snow
                }
                
                // Add some noise to color to break tiling
                let colorNoise = Noise.perlin2D(x: worldX * 0.1, y: worldZ * 0.1) * 0.1 // Lower frequency color noise
                color = color + Vector3(colorNoise, colorNoise, colorNoise)
                
                let vertex = Vertex(
                    position: Vector3(xPos, height, zPos),
                    color: color,
                    normal: normal,
                    uv: Vector2(Float(x) * uvStep, Float(z) * uvStep)
                )
                
                vertices.append(vertex)
            }
        }
        
        // Generate Indices
        for z in 0..<resolution {
            for x in 0..<resolution {
                let topLeft = UInt16(z * (resolution + 1) + x)
                let topRight = topLeft + 1
                let bottomLeft = UInt16((z + 1) * (resolution + 1) + x)
                let bottomRight = bottomLeft + 1
                
                // Triangle 1
                indices.append(topLeft)
                indices.append(bottomLeft)
                indices.append(topRight)
                
                // Triangle 2
                indices.append(topRight)
                indices.append(bottomLeft)
                indices.append(bottomRight)
            }
        }
        
        let mesh = Mesh(vertices: vertices, indices: indices)
        let material = BasicMaterial() // Default white, uses vertex colors
        let meshComp = MeshComponent(mesh: mesh, material: material)
        self.addComponent(meshComp)
    }
}

import Foundation
import HardcoreEngine

public class EngineVerification {
    public static func runTests() async {
        print("🧪 Starting Engine Verification...")
        
        // 1. Verify Vertex Layout
        let vertexStride = MemoryLayout<Vertex>.stride
        if vertexStride == 44 {
            print("✅ Vertex Stride is 44 bytes (Correct)")
        } else {
            print("❌ Vertex Stride is \(vertexStride) bytes (Expected 44)")
        }
        
        // 2. Verify Primitives
        let cube = Primitives.cube()
        if cube.vertices.count == 24 && cube.indices.count == 36 {
            print("✅ Primitives.cube() generated correct geometry")
        } else {
            print("❌ Primitives.cube() failed: \(cube.vertices.count) verts, \(cube.indices.count) indices")
        }
        
        // 3. Verify BSP Loader
        do {
            let map = try await BSPLoader.loadMap(from: "dm1.bsp")
            if map.isValid {
                print("✅ BSP Map 'dm1.bsp' loaded successfully")
                print("   - Vertices: \(map.vertices.count)")
                print("   - Faces: \(map.faces.count)")
                print("   - Textures: \(map.textures.count)")
                print("   - SurfEdges: \(map.surfEdges.count)")
            } else {
                print("❌ BSP Map loaded but is invalid")
            }
        } catch {
            print("❌ BSP Load Failed: \(error)")
        }
        
        print("🏁 Verification Complete")
    }
}

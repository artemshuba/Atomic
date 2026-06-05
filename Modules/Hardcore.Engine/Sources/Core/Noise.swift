import Foundation
import simd

public class Noise {
    // Simple 2D Perlin Noise implementation
    
    private static let permutation: [Int] = {
        var p = Array(0...255)
        p.shuffle()
        return p + p
    }()
    
    public static func seed(_ value: Int) {
        var generator =  SystemRandomNumberGenerator() // Not seedable easily in Swift stdlib without extra work
        // For simplicity, let's just re-shuffle with a fixed seed logic if needed, 
        // but for now random shuffle on init is fine for "random" terrain.
        // If we want deterministic terrain, we'd need a seedable RNG.
    }
    
    private static func fade(_ t: Float) -> Float {
        return t * t * t * (t * (t * 6 - 15) + 10)
    }
    
    private static func lerp(_ t: Float, _ a: Float, _ b: Float) -> Float {
        return a + t * (b - a)
    }
    
    private static func grad(_ hash: Int, _ x: Float, _ y: Float) -> Float {
        let h = hash & 15
        let u = h < 8 ? x : y
        let v = h < 4 ? y : (h == 12 || h == 14 ? x : 0)
        return ((h & 1) == 0 ? u : -u) + ((h & 2) == 0 ? v : -v)
    }
    
    public static func perlin2D(x: Float, y: Float) -> Float {
        // Find unit grid cell containing point
        let X = Int(floor(x)) & 255
        let Y = Int(floor(y)) & 255
        
        // Get relative xy coordinates of point within that cell
        let xf = x - floor(x)
        let yf = y - floor(y)
        
        // Compute fade curves for each x, y
        let u = fade(xf)
        let v = fade(yf)
        
        // Hash coordinates of the 4 square corners
        let A = permutation[X] + Y
        let AA = permutation[A]
        let AB = permutation[A + 1]
        let B = permutation[X + 1] + Y
        let BA = permutation[B]
        let BB = permutation[B + 1]
        
        // Add blended results from 8 corners of cube
        return lerp(v, lerp(u, grad(permutation[AA], xf, yf),
                               grad(permutation[BA], xf - 1, yf)),
                       lerp(u, grad(permutation[AB], xf, yf - 1),
                               grad(permutation[BB], xf - 1, yf - 1)))
    }
    
    // Fractal Brownian Motion (Octaves)
    public static func fbm(x: Float, y: Float, octaves: Int, persistence: Float = 0.5, lacunarity: Float = 2.0) -> Float {
        var total: Float = 0
        var frequency: Float = 1
        var amplitude: Float = 1
        var maxValue: Float = 0  // Used for normalizing result to 0.0 - 1.0
        
        for _ in 0..<octaves {
            total += perlin2D(x: x * frequency, y: y * frequency) * amplitude
            
            maxValue += amplitude
            
            amplitude *= persistence
            frequency *= lacunarity
        }
        
        return total / maxValue
    }
    
    // Ridge Noise (Absolute value of noise, inverted)
    public static func ridge(x: Float, y: Float, octaves: Int, persistence: Float = 0.5, lacunarity: Float = 2.0) -> Float {
        var total: Float = 0
        var frequency: Float = 1
        var amplitude: Float = 1
        var maxValue: Float = 0
        
        for _ in 0..<octaves {
            // 1.0 - abs(noise) creates sharp ridges
            let n = perlin2D(x: x * frequency, y: y * frequency)
            let v = 1.0 - abs(n)
            total += v * v * amplitude // Square it for sharper ridges
            
            maxValue += amplitude
            
            amplitude *= persistence
            frequency *= lacunarity
        }
        
        return total / maxValue
    }
}

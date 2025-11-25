//
//  CoordinateSystemTests.swift
//  DemoAppTests
//
//  Created by Artem Shuba on 27/01/2025.
//

import Foundation
import Testing
import HardcoreEngine

@Suite("Coordinate System Converter Tests")
struct CoordinateSystemTests {
    
    // MARK: - Single Point Conversion Tests
    
    @Test("Quake to Metal position conversion")
    func quakeToMetalPosition() {
        let quakePos = Vector3(1, 2, 3)
        let metalPos = CoordinateSystemConverter.quakeToMetal(quakePos)
        
        #expect(metalPos.x == 1)   // X remains the same
        #expect(metalPos.y == 3)   // Y in Metal = Z in Quake
        #expect(metalPos.z == -2)  // Z in Metal = -Y in Quake
    }
    
    @Test("Metal to Quake position conversion")
    func metalToQuakePosition() {
        let metalPos = Vector3(1, 3, -2)
        let quakePos = CoordinateSystemConverter.metalToQuake(metalPos)
        
        #expect(quakePos.x == 1)   // X remains the same
        #expect(quakePos.y == 2)   // Y in Quake = -Z in Metal
        #expect(quakePos.z == 3)   // Z in Quake = Y in Metal
    }
    
    @Test("Position conversion is reversible")
    func positionConversionReversible() {
        let original = Vector3(5, -3, 7)
        let converted = CoordinateSystemConverter.quakeToMetal(original)
        let backConverted = CoordinateSystemConverter.metalToQuake(converted)
        
        #expect(CoordinateSystemConverter.isConversionReversible(original))
        #expect(original.x == backConverted.x)
        #expect(original.y == backConverted.y)
        #expect(original.z == backConverted.z)
    }
    
    // MARK: - Normal Conversion Tests
    
    @Test("Quake to Metal normal conversion")
    func quakeToMetalNormal() {
        let quakeNormal = Vector3(0, 1, 0) // Up in Quake
        let metalNormal = CoordinateSystemConverter.quakeNormalToMetal(quakeNormal)
        
        #expect(metalNormal.x == 0)   // X remains the same
        #expect(metalNormal.y == 0)   // Y in Metal = Z in Quake
        #expect(metalNormal.z == -1)  // Z in Metal = -Y in Quake
    }
    
    @Test("Metal to Quake normal conversion")
    func metalToQuakeNormal() {
        let metalNormal = Vector3(0, 0, -1) // Up in Metal
        let quakeNormal = CoordinateSystemConverter.metalNormalToQuake(metalNormal)
        
        #expect(quakeNormal.x == 0)   // X remains the same
        #expect(quakeNormal.y == 1)   // Y in Quake = -Z in Metal
        #expect(quakeNormal.z == 0)   // Z in Quake = Y in Metal
    }
    
    @Test("Normal conversion preserves length")
    func normalConversionPreservesLength() {
        let original = Vector3(1, 2, 3).normalized()
        #expect(CoordinateSystemConverter.isNormalLengthPreserved(original))
        
        let converted = CoordinateSystemConverter.quakeNormalToMetal(original)
        let backConverted = CoordinateSystemConverter.metalNormalToQuake(converted)
        
        #expect(abs(original.length() - converted.length()) < 0.001)
        #expect(abs(original.length() - backConverted.length()) < 0.001)
    }
    
    // MARK: - UV Coordinate Tests
    
    @Test("UV coordinates are identical in both systems")
    func uvCoordinatesIdentical() {
        let quakeUV = Vector2(0.5, 0.3)
        let metalUV = CoordinateSystemConverter.quakeUVToMetal(quakeUV)
        
        #expect(metalUV.x == quakeUV.x)
        #expect(metalUV.y == quakeUV.y)
        
        let backConverted = CoordinateSystemConverter.metalUVToQuake(metalUV)
        #expect(backConverted.x == quakeUV.x)
        #expect(backConverted.y == quakeUV.y)
    }
    
    // MARK: - Batch Conversion Tests
    
    @Test("Batch position conversion")
    func batchPositionConversion() {
        let quakePositions = [
            Vector3(1, 2, 3),
            Vector3(0, 0, 0),
            Vector3(-1, -2, -3)
        ]
        
        let metalPositions = CoordinateSystemConverter.quakeToMetal(quakePositions)
        
        #expect(metalPositions.count == quakePositions.count)
        #expect(metalPositions[0].x == 1)
        #expect(metalPositions[0].y == 3)
        #expect(metalPositions[0].z == -2)
        
        let backConverted = CoordinateSystemConverter.metalToQuake(metalPositions)
        for i in 0..<quakePositions.count {
            #expect(backConverted[i].x == quakePositions[i].x)
            #expect(backConverted[i].y == quakePositions[i].y)
            #expect(backConverted[i].z == quakePositions[i].z)
        }
    }
    
    @Test("Batch normal conversion")
    func batchNormalConversion() {
        let quakeNormals = [
            Vector3(1, 0, 0),  // Right
            Vector3(0, 1, 0),  // Up
            Vector3(0, 0, 1)   // Forward
        ]
        
        let metalNormals = CoordinateSystemConverter.quakeNormalsToMetal(quakeNormals)
        
        #expect(metalNormals.count == quakeNormals.count)
        #expect(metalNormals[0].x == 1)   // Right remains
        #expect(metalNormals[1].z == -1)  // Up becomes -Z
        #expect(metalNormals[2].y == 1)   // Forward becomes Y
    }
    
    @Test("Batch UV conversion")
    func batchUVConversion() {
        let quakeUVs = [
            Vector2(0, 0),
            Vector2(1, 1),
            Vector2(0.5, 0.5)
        ]
        
        let metalUVs = CoordinateSystemConverter.quakeUVsToMetal(quakeUVs)
        
        #expect(metalUVs.count == quakeUVs.count)
        for i in 0..<quakeUVs.count {
            #expect(metalUVs[i].x == quakeUVs[i].x)
            #expect(metalUVs[i].y == quakeUVs[i].y)
        }
    }
    
    // MARK: - BSP Vertex Conversion Tests
    
    @Test("BSP vertex conversion")
    func bspVertexConversion() {
        let quakeVertex = BSPVertex(
            position: Vector3(1, 2, 3),
            normal: Vector3(0, 1, 0),
            uv: Vector2(0.5, 0.5),
            color: Vector3(1, 0, 0)
        )
        
        let metalVertex = CoordinateSystemConverter.quakeBSPVertexToMetal(quakeVertex)
        
        #expect(metalVertex.position.x == 1)
        #expect(metalVertex.position.y == 3)
        #expect(metalVertex.position.z == -2)
        #expect(metalVertex.normal.x == 0)
        #expect(metalVertex.normal.y == 0)
        #expect(metalVertex.normal.z == -1)
        #expect(metalVertex.uv.x == 0.5)
        #expect(metalVertex.uv.y == 0.5)
        #expect(metalVertex.color.x == 1) // Color unchanged
    }
    
    @Test("BSP vertex conversion is reversible")
    func bspVertexConversionReversible() {
        let original = BSPVertex(
            position: Vector3(5, -3, 7),
            normal: Vector3(0, 1, 0).normalized(),
            uv: Vector2(0.2, 0.8),
            color: Vector3(0, 1, 0)
        )
        
        let converted = CoordinateSystemConverter.quakeBSPVertexToMetal(original)
        let backConverted = CoordinateSystemConverter.metalBSPVertexToQuake(converted)
        
        #expect(backConverted.position.x == original.position.x)
        #expect(backConverted.position.y == original.position.y)
        #expect(backConverted.position.z == original.position.z)
        #expect(backConverted.normal.x == original.normal.x)
        #expect(backConverted.normal.y == original.normal.y)
        #expect(backConverted.normal.z == original.normal.z)
        #expect(backConverted.uv.x == original.uv.x)
        #expect(backConverted.uv.y == original.uv.y)
        #expect(backConverted.color.x == original.color.x)
    }
    
    @Test("Batch BSP vertex conversion")
    func batchBSPVertexConversion() {
        let quakeVertices = [
            BSPVertex(position: Vector3(1, 0, 0), normal: Vector3(1, 0, 0), uv: Vector2(0, 0), color: Vector3(1, 0, 0)),
            BSPVertex(position: Vector3(0, 1, 0), normal: Vector3(0, 1, 0), uv: Vector2(1, 0), color: Vector3(0, 1, 0)),
            BSPVertex(position: Vector3(0, 0, 1), normal: Vector3(0, 0, 1), uv: Vector2(0, 1), color: Vector3(0, 0, 1))
        ]
        
        let metalVertices = CoordinateSystemConverter.quakeBSPVerticesToMetal(quakeVertices)
        
        #expect(metalVertices.count == quakeVertices.count)
        #expect(metalVertices[0].position.x == 1)  // Right remains
        #expect(metalVertices[1].position.y == 0)  // Up becomes Z=0
        #expect(metalVertices[1].position.z == -1) // Up becomes -Y
        #expect(metalVertices[2].position.y == 1)  // Forward becomes Y
    }
    
    // MARK: - System Information Tests
    
    @Test("Quake system information")
    func quakeSystemInfo() {
        let quakeSystem = CoordinateSystemConverter.quakeSystem
        
        #expect(quakeSystem.name == "Quake")
        #expect(quakeSystem.upAxis.x == 0)
        #expect(quakeSystem.upAxis.y == 1)
        #expect(quakeSystem.upAxis.z == 0)
        #expect(quakeSystem.forwardAxis.x == 0)
        #expect(quakeSystem.forwardAxis.y == 0)
        #expect(quakeSystem.forwardAxis.z == 1)
        #expect(quakeSystem.rightAxis.x == 1)
        #expect(quakeSystem.rightAxis.y == 0)
        #expect(quakeSystem.rightAxis.z == 0)
        #expect(quakeSystem.isRightHanded == true)
    }
    
    @Test("Metal system information")
    func metalSystemInfo() {
        let metalSystem = CoordinateSystemConverter.metalSystem
        
        #expect(metalSystem.name == "Metal")
        #expect(metalSystem.upAxis.x == 0)
        #expect(metalSystem.upAxis.y == 1)
        #expect(metalSystem.upAxis.z == 0)
        #expect(metalSystem.forwardAxis.x == 0)
        #expect(metalSystem.forwardAxis.y == 0)
        #expect(metalSystem.forwardAxis.z == -1)
        #expect(metalSystem.rightAxis.x == 1)
        #expect(metalSystem.rightAxis.y == 0)
        #expect(metalSystem.rightAxis.z == 0)
        #expect(metalSystem.isRightHanded == true)
    }
    
    // MARK: - Edge Cases
    
    @Test("Zero vector conversion")
    func zeroVectorConversion() {
        let zero = Vector3.zero
        let converted = CoordinateSystemConverter.quakeToMetal(zero)
        let backConverted = CoordinateSystemConverter.metalToQuake(converted)
        
        #expect(converted.x == 0)
        #expect(converted.y == 0)
        #expect(converted.z == 0)
        #expect(backConverted.x == 0)
        #expect(backConverted.y == 0)
        #expect(backConverted.z == 0)
    }
    
    @Test("Large values conversion")
    func largeValuesConversion() {
        let large = Vector3(1000, -2000, 3000)
        let converted = CoordinateSystemConverter.quakeToMetal(large)
        let backConverted = CoordinateSystemConverter.metalToQuake(converted)
        
        #expect(converted.x == 1000)
        #expect(converted.y == 3000)
        #expect(converted.z == 2000)
        #expect(backConverted.x == large.x)
        #expect(backConverted.y == large.y)
        #expect(backConverted.z == large.z)
    }
}


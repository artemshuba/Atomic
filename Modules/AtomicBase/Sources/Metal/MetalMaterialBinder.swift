import Metal

@MainActor
final class MetalMaterialBinder {
    private let resourceCache: MetalResourceCache

    init(resourceCache: MetalResourceCache) {
        self.resourceCache = resourceCache
    }

    func bind(_ material: (any Material)?, encoder: MTLRenderCommandEncoder, stats: inout RendererStats) {
        guard let material else {
            bindDefaultMaterial(encoder: encoder)
            return
        }

        switch material {
        case let material as BasicMaterial:
            bindBasicMaterial(material, encoder: encoder)
        case let material as GridMaterial:
            bindGridMaterial(material, encoder: encoder)
        case let material as TextureMaterial:
            bindTextureMaterial(material, encoder: encoder, stats: &stats)
        default:
            bindDefaultMaterial(encoder: encoder)
        }
    }

    static func metalCullMode(for mode: MaterialCullMode) -> MTLCullMode {
        switch mode {
        case .none:
            return .none
        case .front:
            return .front
        case .back:
            return .back
        }
    }

    private func bindBasicMaterial(_ material: BasicMaterial, encoder: MTLRenderCommandEncoder) {
        var uniforms = MaterialUniforms.surface(
            color: material.color,
            colorEncoding: material.colorEncoding,
            roughness: material.roughness,
            metallic: material.metallic,
            lightingEnabled: material.lightingEnabled,
            isEmissive: material.isEmissive,
            usesVertexColor: material.usesVertexColor,
            specularStrength: material.specularStrength,
            shininess: material.shininess
        )
        encoder.setFragmentBytes(&uniforms, length: MemoryLayout<MaterialUniforms>.stride, index: 0)
    }

    private func bindGridMaterial(_ material: GridMaterial, encoder: MTLRenderCommandEncoder) {
        var uniforms = MaterialUniforms.surface(
            color: material.color,
            colorEncoding: material.colorEncoding,
            roughness: material.roughness,
            metallic: material.metallic,
            lightingEnabled: material.lightingEnabled,
            specularStrength: material.specularStrength,
            grid: material.grid
        )
        encoder.setFragmentBytes(&uniforms, length: MemoryLayout<MaterialUniforms>.stride, index: 0)
    }

    private func bindTextureMaterial(
        _ material: TextureMaterial,
        encoder: MTLRenderCommandEncoder,
        stats: inout RendererStats
    ) {
        let diffuseTexture = resourceCache.resolveTexture(material.diffuseTexture, stats: &stats)
        let specularTexture = resourceCache.resolveTexture(material.specularTexture, stats: &stats)
        let normalTexture = resourceCache.resolveTexture(material.normalTexture, stats: &stats)
        let roughnessTexture = resourceCache.resolveTexture(material.roughnessTexture, stats: &stats)
        let metallicTexture = resourceCache.resolveTexture(material.metallicTexture, stats: &stats)
        let ambientOcclusionTexture = resourceCache.resolveTexture(material.ambientOcclusionTexture, stats: &stats)
        let occlusionRoughnessMetallicTexture = resourceCache.resolveTexture(
            material.occlusionRoughnessMetallicTexture,
            stats: &stats
        )
        let displacementTexture = resourceCache.resolveTexture(material.displacementTexture, stats: &stats)

        if let diffuseTexture {
            encoder.setFragmentTexture(diffuseTexture, index: 0)
        }
        if let specularTexture {
            encoder.setFragmentTexture(specularTexture, index: 1)
        }
        if let normalTexture {
            encoder.setFragmentTexture(normalTexture, index: 2)
        }
        if let roughnessTexture {
            encoder.setFragmentTexture(roughnessTexture, index: 4)
        }
        if let metallicTexture {
            encoder.setFragmentTexture(metallicTexture, index: 5)
        }
        if let ambientOcclusionTexture {
            encoder.setFragmentTexture(ambientOcclusionTexture, index: 6)
        }
        if let occlusionRoughnessMetallicTexture {
            encoder.setFragmentTexture(occlusionRoughnessMetallicTexture, index: 7)
        }
        if let displacementTexture {
            encoder.setFragmentTexture(displacementTexture, index: 13)
        }

        var uniforms = MaterialUniforms.surface(
            color: material.color,
            colorEncoding: material.colorEncoding,
            roughness: material.roughness,
            metallic: material.metallic,
            hasDiffuseTexture: diffuseTexture != nil,
            hasSpecularTexture: specularTexture != nil,
            hasNormalTexture: normalTexture != nil,
            hasRoughnessTexture: roughnessTexture != nil,
            hasMetallicTexture: metallicTexture != nil,
            hasAmbientOcclusionTexture: ambientOcclusionTexture != nil,
            hasOcclusionRoughnessMetallicTexture: occlusionRoughnessMetallicTexture != nil,
            hasDisplacementTexture: displacementTexture != nil,
            uvTransform: material.uvTransform,
            textureFactors: material.textureFactors,
            lightingEnabled: material.lightingEnabled,
            usesVertexColor: material.usesVertexColor,
            specularStrength: material.specularStrength,
            shininess: material.shininess
        )
        encoder.setFragmentBytes(&uniforms, length: MemoryLayout<MaterialUniforms>.stride, index: 0)
    }

    private func bindDefaultMaterial(encoder: MTLRenderCommandEncoder) {
        var uniforms = MaterialUniforms.surface()
        encoder.setFragmentBytes(&uniforms, length: MemoryLayout<MaterialUniforms>.stride, index: 0)
    }
}

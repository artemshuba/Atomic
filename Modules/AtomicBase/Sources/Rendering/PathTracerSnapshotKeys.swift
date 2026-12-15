// Snapshot-derived cache keys shared by the GPU path-tracer pass (MetalPathTracerPass) and the
// Metal RT acceleration builder to decide when geometry/lighting/camera state has changed and the
// progressive accumulation must restart. (Extracted from the removed CPU PathTracerWorker.)
import Foundation
import simd

struct PathTracerAccelerationKey: Equatable, Sendable {
    struct Item: Equatable, Sendable {
        var meshID: UUID
        var meshContentVersion: UInt64
        /// Bumps only on an index-buffer edit — never on a vertex-position edit — so a deforming or
        /// keyframed mesh holds it steady while it animates. See ``RenderGeometrySnapshot/meshTopologyVersion``.
        var meshTopologyVersion: UInt64
        /// Vertex count, so a resized vertex array (which topology versioning does not catch) still reads
        /// as a correspondence break.
        var vertexCount: Int
        var worldMatrix: simd_float4x4
        var material: RenderMaterialSnapshot
        /// Allocation-stable TextureReference equality intentionally ignores dynamic revisions. The path
        /// tracer, however, must rebuild texture atlases/triangle bindings and reset accumulation when a
        /// captured dynamic source advances, so those revisions participate through explicit content keys.
        var materialTextureContentKeys: [TextureReferenceContentKey]
    }

    var items: [Item]

    init(snapshot: SceneRenderSnapshot) {
        self.items = snapshot.items.map { item in
            Item(
                meshID: item.meshID,
                meshContentVersion: item.meshContentVersion,
                meshTopologyVersion: item.meshTopologyVersion,
                vertexCount: item.vertices.count,
                worldMatrix: item.worldMatrix.simdMatrix,
                material: item.material.unpinnedTextureIdentity,
                materialTextureContentKeys: Self.textureContentKeys(in: item.material)
            )
        }
    }

    /// This key with everything a temporal history can be **reprojected across** normalized away, leaving
    /// only genuine discontinuities.
    ///
    /// Reprojectable (normalized out):
    /// - `meshContentVersion` — a keyframed or deforming mesh advancing a frame. Topology and vertex count
    ///   are kept, so per-vertex correspondence is still required.
    /// - `worldMatrix` — a rigid mover. Per-object motion vectors exist precisely to reproject these;
    /// resetting history on them threw that work away.
    /// - `materialTextureContentKeys` — a captured dynamic texture advancing its content (an animated
    ///   surface). Material *identity* is kept, so swapping in a different texture is still a cut.
    ///
    /// Everything else — the mesh set, mesh identity, topology, material identity, lights, environment,
    /// exposure — has no correspondence to reproject and resets the history.
    var temporalContinuityKey: PathTracerAccelerationKey {
        var normalized = self
        for index in normalized.items.indices {
            normalized.items[index].meshContentVersion = 0
            normalized.items[index].worldMatrix = matrix_identity_float4x4
            normalized.items[index].materialTextureContentKeys = []
        }
        return normalized
    }

    private static func textureContentKeys(
        in material: RenderMaterialSnapshot
    ) -> [TextureReferenceContentKey] {
        if case .basic(let basic) = material, let panel = basic.panel {
            return panel.maps.map(\.contentKey)
        }
        if case .portalBackdrop(let backdrop) = material {
            return backdrop.layers.compactMap { $0.texture?.contentKey }
        }
        guard case .texture(let texture) = material else { return [] }
        var references: [TextureReference] = [
            texture.diffuseTexture,
            texture.specularTexture,
            texture.normalTexture,
            texture.roughnessTexture,
            texture.metallicTexture,
            texture.ambientOcclusionTexture,
            texture.occlusionRoughnessMetallicTexture,
            texture.emissionTexture,
            texture.lightmapTexture,
        ].compactMap { $0 }
        references.append(contentsOf: texture.lightmapLayerTextures)
        if let displacement = texture.displacementTexture {
            references.append(displacement)
        }
        if texture.surface.subsurface > 0, let subsurface = texture.subsurfaceTexture {
            references.append(subsurface)
        }
        return references.map(\.contentKey)
    }
}

struct PathTracerGeometryKey: Equatable, Sendable {
    struct Item: Equatable, Sendable {
        var meshID: UUID
        var meshContentVersion: UInt64
        var worldMatrix: simd_float4x4
        /// Its instance carries the bit (``MetalRTAccelerationStructureBuilder``).
        var isHiddenFromCamera: Bool
        var castsRasterShadows: Bool
    }

    var items: [Item]

    init(snapshot: SceneRenderSnapshot) {
        self.items = snapshot.items.map { item in
            Item(
                meshID: item.meshID,
                meshContentVersion: item.meshContentVersion,
                worldMatrix: item.worldMatrix.simdMatrix,
                isHiddenFromCamera: item.isHiddenFromCamera,
                castsRasterShadows: item.castsRasterShadows
            )
        }
    }
}

/// Topology identity of the traced scene: which meshes are present, in snapshot order, and the content
/// version each one carries.
///
/// This is the *geometry* half of the acceleration lifecycle. It decides whether triangle data and the
/// acceleration structure must be built from scratch. Object placement is deliberately absent: a rigid
/// mover changes ``PathTracerInstancePlacementKey``, never this key, so movement cannot be mistaken for
/// a topology change (the mistake that made every moving object cost a full-scene rebuild).
struct PathTracerGeometryContentKey: Equatable, Sendable {
    struct Item: Equatable, Sendable {
        var meshID: UUID
        var meshContentVersion: UInt64
    }

    var items: [Item]

    init(snapshot: SceneRenderSnapshot) {
        self.items = snapshot.items.map { item in
            Item(meshID: item.meshID, meshContentVersion: item.meshContentVersion)
        }
    }
}

/// Per-instance placement of the traced scene: everything the software acceleration structure *bakes*
/// into its world-space triangles but that leaves topology intact — the world transform (positions,
/// normals, bounds) and the material UV transform (per-corner UVs).
///
/// A frame in which only this key changed can refit the cached structure — recompute the baked triangle
/// attributes and the node bounds while keeping the tree — instead of rebuilding it. The hardware
/// backend expresses the same split natively: the transform lives on the top-level instance descriptor.
struct PathTracerInstancePlacementKey: Equatable, Sendable {
    struct Item: Equatable, Sendable {
        var worldMatrix: simd_float4x4
        var uvScale: SIMD2<Float>
        var uvOffset: SIMD2<Float>
        var horizontalRotation: Float
    }

    var items: [Item]

    init(snapshot: SceneRenderSnapshot) {
        self.items = snapshot.items.map { item in
            let uvTransform = Self.uvTransform(of: item.material)
            return Item(
                worldMatrix: item.worldMatrix.simdMatrix,
                uvScale: uvTransform.scale,
                uvOffset: uvTransform.offset,
                horizontalRotation: Self.horizontalRotation(of: item.material)
            )
        }
    }

    /// The UV scale/offset the acceleration structure bakes into triangle corners, or the identity for
    /// materials that carry no UV transform.
    static func uvTransform(of material: RenderMaterialSnapshot) -> (scale: SIMD2<Float>, offset: SIMD2<Float>) {
        guard case .texture(let texture) = material else {
            return (SIMD2<Float>(1, 1), SIMD2<Float>(0, 0))
        }
        return (
            SIMD2<Float>(texture.uvTransform.scale.x, texture.uvTransform.scale.y),
            SIMD2<Float>(texture.uvTransform.offset.x, texture.uvTransform.offset.y)
        )
    }

    /// The radians a world-mapped material's maps turn on up-facing faces
    /// (``MaterialUVTransform/horizontalRotation``), none for any other material.
    static func horizontalRotation(of material: RenderMaterialSnapshot) -> Float {
        guard case .texture(let texture) = material else { return 0 }

        let rotation = texture.uvTransform.horizontalRotation
        return rotation.isFinite ? rotation : 0
    }
}

/// Scene inputs consumed by progressive tracing. The pass uses the default linear display identity;
/// resolve/display history is compared separately so exposure edits do not discard HDR samples.
struct PathTracerFrameKey: Equatable, Sendable {
    struct VolumetricTransport: Equatable, Sendable {
        var boundsMin: SIMD4<Float>
        var boundsMax: SIMD4<Float>
        var footprint: SIMD32<UInt32>
        var localLightAnisotropy: Float
        var params: SIMD4<Float>
        var ambient: SIMD4<Float>
        var options: SIMD4<Float>

        init(_ settings: RendererVolumetricSettings) {
            // Use the exact shared shader packing; raster reconstruction/jitter are not PT inputs.
            boundsMin = settings.gpuBoundsMin
            boundsMax = settings.gpuBoundsMax
            footprint = settings.footprintMask ?? .zero
            localLightAnisotropy = settings.resolvedLocalLightAnisotropy
            params = settings.gpuParams
            ambient = settings.gpuAmbient
            options = settings.gpuOptions
        }
    }

    struct Camera: Equatable, Sendable {
        var position: Vector3
        var forward: Vector3
        var right: Vector3
        var up: Vector3
        var fieldOfViewYRadians: Float
        var aspectRatio: Float
        var nearClip: Float
        var farClip: Float
        var principalPointOffset: SIMD2<Float>
        // Lens params: a depth-of-field change must invalidate the accumulated buffer so the new bokeh
        // re-converges instead of blending onto stale samples.
        var aperture: Float
        var focusDistance: Float
    }

    var accelerationKey: PathTracerAccelerationKey
    var camera: Camera
    var lights: [RenderLight]
    var environment: SceneEnvironment
    var ambientLight: Vector3
    var volumetric: VolumetricTransport
    var exposure: Float
    var toneMappingMode: RendererToneMappingMode

    /// This key reduced to what a temporal history cannot survive — see
    /// ``PathTracerAccelerationKey/temporalContinuityKey``. Progressive *accumulation* still restarts on
    /// any change to the full key; only the reprojecting histories (ReSTIR reservoirs, the SVGF-class
    /// denoiser, the MetalFX temporal scaler) consult this one.
    var temporalContinuityKey: PathTracerFrameKey {
        var normalized = self
        normalized.accelerationKey = accelerationKey.temporalContinuityKey
        return normalized
    }

    init(snapshot: SceneRenderSnapshot, exposure: Float = 0, toneMappingMode: RendererToneMappingMode = .none) {
        self.accelerationKey = PathTracerAccelerationKey(snapshot: snapshot)
        self.camera = Camera(
            position: snapshot.camera.position,
            forward: snapshot.camera.forward,
            right: snapshot.camera.right,
            up: snapshot.camera.up,
            fieldOfViewYRadians: snapshot.camera.fieldOfViewYRadians,
            aspectRatio: snapshot.camera.aspectRatio,
            nearClip: snapshot.camera.nearClip,
            farClip: snapshot.camera.farClip,
            principalPointOffset: snapshot.camera.principalPointOffset,
            aperture: snapshot.camera.aperture,
            focusDistance: snapshot.camera.focusDistance
        )
        self.lights = snapshot.lights
        self.environment = snapshot.environment
        self.ambientLight = snapshot.ambientLight
        self.volumetric = VolumetricTransport(snapshot.volumetric)
        self.exposure = exposure
        self.toneMappingMode = toneMappingMode
    }
}

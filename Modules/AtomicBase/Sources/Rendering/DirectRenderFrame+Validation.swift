import Foundation

extension DirectRenderFrame {
    /// Why the frame cannot render, checked before anything is encoded; nil when it can. `isResident`
    /// tells whether a mesh resource is on the GPU.
    func failure(isResident: (RenderMeshResourceKey) -> Bool) -> RenderFailure? {
        for item in items {
            switch item.material {
            case .basic, .fallback:
                continue
            default:
                return RenderFailure(stage: "direct frame",
                                     message: "Item \(item.id) has a material direct frames do not support yet.")
            }
        }

        return residencyFailure(isResident: isResident)
    }

    /// Why a direct view, or a still of its kind, cannot draw the frame; nil when it can.
    func directViewFailure(isResident: (RenderMeshResourceKey) -> Bool) -> RenderFailure? {
        if case .cubemap = environment.background {
            return RenderFailure(stage: "direct frame", message: "Direct views do not draw environment maps yet.")
        }

        return failure(isResident: isResident)
    }

    /// The failure of a frame whose meshes are not all resident; nil when they are. A direct frame never
    /// uploads: its meshes are prepared ahead and kept by their tickets.
    func residencyFailure(isResident: (RenderMeshResourceKey) -> Bool) -> RenderFailure? {
        let missing = items.filter { $0.mesh.vertexCount > 0 && !isResident($0.mesh.key) }
        guard !missing.isEmpty else { return nil }

        return RenderFailure(stage: "direct frame residency",
                             message: "\(missing.count) of the frame's items draw meshes that are not resident: "
                                + "prepare them with prepareResources(for:) and keep the ticket.")
    }
}

extension SceneEnvironment {
    /// The ambient fill the environment resolves to for a frame given as values, as a scene's collection
    /// resolves it.
    func resolvedAmbientLight(rendererDefault: Vector3) -> Vector3 {
        let ambient = ambientLight.resolved(rendererDefault: rendererDefault)
        return Vector3(min(ambient.x, 1), min(ambient.y, 1), min(ambient.z, 1))
    }
}

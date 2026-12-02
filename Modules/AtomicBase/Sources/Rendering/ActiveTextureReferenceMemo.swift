/// The textures a frame's materials use, kept while the materials and their revisions stay the same.
///
/// ``SceneRenderCollector`` gathers every texture the collected materials reference each frame, so
/// the texture cache keeps them resident. That walk hashes every reference of every material, and
/// under a turning camera nothing it reads changes. The memo keeps the last set while the collector
/// hands over the same materials, in the same order, at the same capture revisions
/// (``RasterMaterialCaptureCache/captureRevision(of:)``). It holds on to the materials, so one cannot
/// be freed and replaced by another at the same address.
///
/// Nothing is kept for a material whose references the revisions cannot vouch for (a texture
/// material subclass, a portal backdrop, a bake or stand-in that is not an exact texture material),
/// nor for a set with a dynamic or animated texture, whose frames move on their own.
struct ActiveTextureReferenceMemo {
    private var materials: [AnyObject] = []
    private var revisions: [UInt64] = []
    private var references: Set<TextureReference>?
    /// This frame's revisions, reused across frames.
    private var revisionScratch: [UInt64] = []

    /// The references of `materials`: the kept set when nothing changed, otherwise `make()`, which is
    /// kept when it can be.
    mutating func references(
        for materials: [any Material],
        make: () -> Set<TextureReference>
    ) -> Set<TextureReference> {
        guard fillRevisions(of: materials) else {
            reset()
            return make()
        }
        if let references, revisions == revisionScratch, isSameMaterials(materials) {
            return references
        }

        let made = make()
        guard made.allSatisfy(\.isFrameInvariant) else {
            reset()
            return made
        }
        self.materials = materials.map { $0 as AnyObject }
        swap(&revisions, &revisionScratch)
        references = made
        return made
    }

    /// Forgets the kept set and lets go of its materials.
    mutating func reset() {
        materials.removeAll()
        revisions.removeAll()
        references = nil
    }

    /// Fills ``revisionScratch`` with three revisions per material; `false` when a material's references
    /// cannot be vouched for.
    private mutating func fillRevisions(of materials: [any Material]) -> Bool {
        revisionScratch.removeAll(keepingCapacity: true)
        for material in materials {
            guard let revisions = Self.referenceRevisions(of: material) else { return false }
            revisionScratch.append(revisions.material)
            revisionScratch.append(revisions.baked)
            revisionScratch.append(revisions.fallback)
        }
        return true
    }

    private func isSameMaterials(_ current: [any Material]) -> Bool {
        guard materials.count == current.count else { return false }
        for (kept, material) in zip(materials, current) where kept !== (material as AnyObject) {
            return false
        }
        return true
    }

    /// The revisions that change whenever the texture references
    /// ``SceneRenderCollector/collectTextureReferences(from:into:)`` reads from `material` can, `nil`
    /// when they cannot vouch for them. A material that references no textures has fixed revisions.
    private static func referenceRevisions(
        of material: any Material
    ) -> (material: UInt64, baked: UInt64, fallback: UInt64)? {
        switch material {
        case let material as ShaderMaterial:
            guard let baked = exactRevision(of: material.baked),
                  let fallback = exactRevision(of: material.nonRasterFallback) else { return nil }
            return (material.captureRevision, baked, fallback)
        case let material as TextureMaterial:
            guard let revision = exactRevision(of: material) else { return nil }
            return (revision, 0, 0)
        case is PortalBackdropMaterial:
            return nil
        default:
            return (0, 0, 0)
        }
    }

    /// An exact texture material's revision, `0` for none, `nil` for a subclass.
    private static func exactRevision(of material: TextureMaterial?) -> UInt64? {
        guard let material else { return 0 }
        return type(of: material) == TextureMaterial.self ? material.captureRevision : nil
    }
}

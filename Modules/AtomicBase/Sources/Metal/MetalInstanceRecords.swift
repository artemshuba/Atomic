import Metal
import simd

/// Draw-uniform records for a raster item store whose items may be instance-set clusters (one
/// record per drawn copy, laid out at each item's `instanceBufferIndex`).
extension RasterRenderItemStore {
    /// Whether the items' record ranges follow each other from 0 with no gap or overlap — the layout
    /// one immutable upload indexes by `baseInstance`. A manually assembled store may not; its
    /// passes then draw through the scalar path.
    var hasContiguousInstanceRecords: Bool {
        var next = 0
        for item in hot {
            guard item.instanceBufferIndex == next, item.instanceCount >= 1 else { return false }
            next += item.instanceCount
        }
        return next == instanceRecordCount
    }

    /// Writes every item's records at `destination[offset + instanceBufferIndex + copy]`.
    func writeDrawUniforms(
        to destination: UnsafeMutablePointer<GPUDrawUniforms>,
        offset: Int = 0,
        clipControl: (RasterRenderItemHot) -> SIMD4<Float>
    ) {
        for item in hot {
            let control = clipControl(item)
            let base = offset + item.instanceBufferIndex
            guard item.instanceCount > 1 || cold[item.coldIndex].instances != nil else {
                destination[base] = GPUDrawUniforms(model: item.worldMatrix.metalSIMD,
                                                     normalMatrix: item.normalMatrix, clipControl: control)
                continue
            }
            let record = cold[item.coldIndex]
            if let block = record.instances, control == .zero {
                // The common case (no clip plane): the set's records are built once per block.
                let records = block.drawUniforms
                records.withUnsafeBufferPointer { source in
                    guard let start = source.baseAddress?.advanced(by: record.instanceRange.lowerBound) else { return }
                    (destination + base).update(from: start, count: item.instanceCount)
                }
                continue
            }
            for copy in 0..<item.instanceCount {
                let transform = record.instanceTransform(copy, hot: item)
                destination[base + copy] = GPUDrawUniforms(model: transform.world.metalSIMD,
                                                           normalMatrix: transform.normal, clipControl: control)
            }
        }
    }
}

extension RenderInstanceBlock {
    /// Every instance's forward/shadow draw uniforms without a clip plane, built once per block.
    var drawUniforms: [GPUDrawUniforms] {
        derivedRecords(GPUDrawUniforms.self) {
            zip(worldMatrices, normalMatrices).map { GPUDrawUniforms(model: $0.metalSIMD, normalMatrix: $1) }
        }
    }

    /// Every instance's velocity uniforms for a still node and no clip plane (previous = current),
    /// built once per block.
    var stillVelocityUniforms: [GPUVelocityDrawUniforms] {
        derivedRecords(GPUVelocityDrawUniforms.self) {
            worldMatrices.map { GPUVelocityDrawUniforms(model: $0.metalSIMD, prevModel: $0.metalSIMD, clipPlane: .zero) }
        }
    }
}

import Metal
import XCTest
import simd
@testable import AtomicBase

/// Quantitative correctness harness for the screen-space AO estimators (SSAO world mode and GTAO),
/// deterministic and screenshot-free: analytic view-space scenes (pitched plane, 90° corner, box on
/// a floor) are projected into synthetic depth buffers, the production estimators run over them at
/// pass level, and the output is compared against invariants plus a converged CPU reference.
///
/// The reference is the cosine-weighted horizon integral (the GTAO formulation) evaluated densely
/// (64 slices × 256 steps per side, sub-texel march) with *analytic* normals and a hard world-radius
/// bound, no thickness decay, no jitter — ground truth for "what a depth-buffer estimator with this
/// radius could at best report". Estimator dither is averaged out by comparing block means.
///
/// Invariants pinned here (each was a live viewport artifact when this harness was written):
/// - Planes at any pitch must not self-occlude (grazing false-occlusion smears).
/// - Occlusion must stay local: geometry farther than the world radius contributes nothing.
/// - World-radius mode must be view-distance invariant (same corner, twice as far → same factor).
@MainActor
final class ScreenSpaceEstimatorCorrectnessTests: XCTestCase {

    // MARK: - Harness

    private struct Harness {
        let device: MTLDevice
        let queue: MTLCommandQueue
        let pass: MetalAmbientOcclusionPass
    }

    private enum Technique {
        case ssaoWorld
        case gtao
    }

    /// 60° vertical FOV, square aspect — P11/A/B are read from this exactly like the renderer does.
    private let projection = Matrix4x4.perspective(fovY: 60 * .pi / 180, aspect: 1, near: 0.1, far: 100)
    private var p11: Float { projection[1, 1] }
    private var depthA: Float { projection[2, 2] }
    private var depthB: Float { projection[2, 3] }

    private func makeHarness() throws -> Harness {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal device unavailable") }
        let queue = try XCTUnwrap(device.makeCommandQueue())
        let library = try makeAtomicBaseLibrary(device: device)
        return Harness(device: device, queue: queue, pass: try MetalAmbientOcclusionPass(device: device, library: library))
    }

    private func makeAtomicBaseLibrary(device: MTLDevice) throws -> MTLLibrary {
        for bundle in [Bundle(for: ScreenSpaceEstimatorCorrectnessTests.self), Bundle.main] {
            if let url = bundle.url(forResource: "Atomic_AtomicBase", withExtension: "bundle"),
               let resourceBundle = Bundle(url: url),
               let library = try? device.makeDefaultLibrary(bundle: resourceBundle) {
                return library
            }
            if let library = try? device.makeDefaultLibrary(bundle: bundle) {
                return library
            }
        }
        throw XCTSkip("AtomicBase Metal library unavailable")
    }

    // MARK: - Analytic scenes (view space: camera at origin looking down -Z, y up)

    /// One analytic scene: per-pixel view distance (`viewZ = -P.z`) plus the analytic view-space
    /// normal of the surface each pixel sees (for the CPU reference; the GPU estimators reconstruct
    /// theirs from depth like production).
    private struct Scene {
        let viewZ: (Float, Float) -> Float   // (dx, dy) ray slopes -> positive view distance
        let normal: (Float, Float) -> SIMD3<Float>
    }

    /// Ray slopes for a pixel center: view ray is (dx, dy, -1) · t, so `t` equals viewZ at the hit.
    private func raySlopes(_ x: Int, _ y: Int, size: Int) -> (Float, Float) {
        let uv = SIMD2<Float>((Float(x) + 0.5) / Float(size), (Float(y) + 0.5) / Float(size))
        let ndc = SIMD2<Float>(uv.x * 2 - 1, 1 - uv.y * 2) // y-down uv -> y-up NDC
        let p00 = p11 // square aspect
        return (ndc.x / p00, ndc.y / p11)
    }

    /// Plane through (0, 0, -distance) whose normal pitches away from the view axis: pitch 0 faces
    /// the camera (flat depth), pitch → 90° approaches a grazing floor.
    private func pitchedPlane(pitch: Float, distance: Float) -> Scene {
        let n = SIMD3<Float>(0, sin(pitch), cos(pitch))
        return Scene(
            viewZ: { dx, dy in
                let denominator = n.z - n.x * dx - n.y * dy
                guard denominator > 1e-4 else { return 99 }
                return n.z * distance / denominator
            },
            normal: { _, _ in n }
        )
    }

    /// 90° concave corner: floor y = -height meeting back wall z = -wallZ.
    private func corner(height: Float, wallZ: Float) -> Scene {
        Scene(
            viewZ: { dx, dy in
                let floorT: Float = dy < -1e-4 ? -height / dy : .infinity
                let hitsFloorBeforeWall = floorT <= wallZ
                return hitsFloorBeforeWall ? floorT : wallZ
            },
            normal: { dx, dy in
                let floorT: Float = dy < -1e-4 ? -height / dy : .infinity
                return floorT <= wallZ ? SIMD3<Float>(0, 1, 0) : SIMD3<Float>(0, 0, 1)
            }
        )
    }

    /// Axis-aligned box resting on a floor plane y = -1. Front face at z = -boxNear.
    private func boxOnFloor(boxNear: Float, boxFar: Float, halfWidth: Float, top: Float) -> Scene {
        func hit(_ dx: Float, _ dy: Float) -> (t: Float, n: SIMD3<Float>) {
            let floorT: Float = dy < -1e-4 ? -1 / dy : .infinity
            // Front face (z = -boxNear): inside the face rectangle?
            let frontT = boxNear
            let fx = dx * frontT, fy = dy * frontT
            if abs(fx) <= halfWidth, fy >= -1, fy <= top, frontT < floorT {
                return (frontT, SIMD3<Float>(0, 0, 1))
            }
            // Top face (y = top, only visible when the camera is above): t where dy·t = top.
            if dy < -1e-4 {
                let topT = top / dy
                if topT > 0 {
                    let tx = dx * topT, tz = -topT
                    if abs(tx) <= halfWidth, tz <= -boxNear, tz >= -boxFar, topT < floorT {
                        return (topT, SIMD3<Float>(0, 1, 0))
                    }
                }
            }
            return (min(floorT, 99), SIMD3<Float>(0, 1, 0))
        }
        return Scene(
            viewZ: { dx, dy in hit(dx, dy).t },
            normal: { dx, dy in hit(dx, dy).n }
        )
    }

    // MARK: - GPU dispatch

    private func encodeEstimator(
        harness: Harness,
        technique: Technique,
        size: Int,
        worldRadius: Float,
        scene: Scene,
        temporalFrame: Float = 0,
        quality: RendererAmbientOcclusionQuality = .balanced
    ) throws -> [Float] {
        try readFactors(
            harness: harness,
            texture: encodeEstimatorTexture(
                harness: harness, technique: technique, size: size,
                worldRadius: worldRadius, scene: scene, temporalFrame: temporalFrame, quality: quality),
            size: size)
    }

    private func encodeEstimatorTexture(
        harness: Harness,
        technique: Technique,
        size: Int,
        worldRadius: Float,
        scene: Scene,
        temporalFrame: Float = 0,
        quality: RendererAmbientOcclusionQuality = .balanced
    ) throws -> MTLTexture {
        let device = harness.device
        let depthDescriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .depth32Float, width: size, height: size, mipmapped: false)
        depthDescriptor.usage = [.renderTarget, .shaderRead]
        depthDescriptor.storageMode = .private
        let depth = try XCTUnwrap(device.makeTexture(descriptor: depthDescriptor))
        let factorDescriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .r16Float, width: size, height: size, mipmapped: false)
        factorDescriptor.usage = [.shaderWrite, .shaderRead]
        factorDescriptor.storageMode = .private
        let factor = try XCTUnwrap(device.makeTexture(descriptor: factorDescriptor))

        var depthValues = [Float](repeating: 0, count: size * size)
        for y in 0..<size {
            for x in 0..<size {
                let (dx, dy) = raySlopes(x, y, size: size)
                depthValues[y * size + x] = depthB / scene.viewZ(dx, dy) - depthA
            }
        }
        let bytesPerRow = size * MemoryLayout<Float>.stride
        let staging = try XCTUnwrap(device.makeBuffer(
            bytes: &depthValues, length: bytesPerRow * size, options: .storageModeShared))
        let uploadCmd = try XCTUnwrap(harness.queue.makeCommandBuffer())
        let upload = try XCTUnwrap(uploadCmd.makeBlitCommandEncoder())
        upload.copy(from: staging, sourceOffset: 0, sourceBytesPerRow: bytesPerRow,
                    sourceBytesPerImage: bytesPerRow * size,
                    sourceSize: MTLSize(width: size, height: size, depth: 1),
                    to: depth, destinationSlice: 0, destinationLevel: 0,
                    destinationOrigin: MTLOrigin(x: 0, y: 0, z: 0))
        upload.endEncoding()
        uploadCmd.commit()
        uploadCmd.waitUntilCompleted()

        let settings = RendererAmbientOcclusionSettings(
            isEnabled: true, intensity: 1, radiusMode: .world,
            worldRadius: worldRadius, technique: technique == .gtao ? .gtao : .ssao, quality: quality)
        var uniforms = GPURasterPostUniforms.identity
        uniforms.aoParams = settings.gpuParams
        uniforms.aoWorldParams = settings.gpuWorldParams(projectionMatrix: projection)
        uniforms.aoDepthParams = settings.gpuDepthParams(projectionMatrix: projection)
        uniforms.aoTechniqueParams = settings.gpuTechniqueParams(temporalFrame: temporalFrame)

        let cmd = try XCTUnwrap(harness.queue.makeCommandBuffer())
        let encoder = try XCTUnwrap(harness.pass.makeEncoder(commandBuffer: cmd))
        harness.pass.encode(sceneDepth: depth, target: factor, postUniforms: uniforms, encoder: encoder)
        encoder.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()
        return factor
    }

    private func readFactors(harness: Harness, texture factor: MTLTexture, size: Int) throws -> [Float] {
        let device = harness.device
        let outBytesPerRow = size * MemoryLayout<Float16>.stride
        let buffer = try XCTUnwrap(device.makeBuffer(length: outBytesPerRow * size, options: .storageModeShared))
        let readCmd = try XCTUnwrap(harness.queue.makeCommandBuffer())
        let blit = try XCTUnwrap(readCmd.makeBlitCommandEncoder())
        blit.copy(from: factor, sourceSlice: 0, sourceLevel: 0, sourceOrigin: MTLOrigin(x: 0, y: 0, z: 0),
                  sourceSize: MTLSize(width: size, height: size, depth: 1),
                  to: buffer, destinationOffset: 0, destinationBytesPerRow: outBytesPerRow,
                  destinationBytesPerImage: outBytesPerRow * size)
        blit.endEncoding()
        readCmd.commit()
        readCmd.waitUntilCompleted()
        let pointer = buffer.contents().bindMemory(to: Float16.self, capacity: size * size)
        return (0..<(size * size)).map { Float(pointer[$0]) }
    }

    // MARK: - Converged CPU reference

    /// Converged cosine-weighted horizon integral over the same view-distance field: dense slices
    /// and sub-texel marching, analytic normal, hard radius bound, no jitter, no thickness decay.
    private func referenceVisibility(
        scene: Scene,
        size: Int,
        worldRadius: Float,
        x: Int,
        y: Int,
        slices: Int = 64,
        stepsPerSide: Int = 256
    ) -> Float {
        let (dx, dy) = raySlopes(x, y, size: size)
        let viewZ = scene.viewZ(dx, dy)
        let position = SIMD3<Float>(dx * viewZ, dy * viewZ, -viewZ)
        let normal = scene.normal(dx, dy)
        let viewDirection = -simd_normalize(position)

        let projScale = 0.5 * p11 * Float(size)
        let radiusPixels = max(worldRadius * projScale / viewZ, 1)

        var occlusionSum: Float = 0
        for s in 0..<slices {
            let phi = Float.pi * (Float(s) + 0.5) / Float(slices)
            let dir2 = SIMD2<Float>(cos(phi), sin(phi))            // screen space, y-down pixels
            let dirV = SIMD3<Float>(dir2.x, -dir2.y, 0)            // view space (y up)
            let planeN = simd_normalize(simd_cross(dirV, viewDirection))
            let tangent = simd_cross(viewDirection, planeN)

            var nProj = normal - planeN * simd_dot(normal, planeN)
            let nProjLen = simd_length(nProj)
            if nProjLen < 1e-6 { continue }
            nProj /= nProjLen
            let cosGamma = simd_clamp(simd_dot(nProj, viewDirection), -1, 1)
            let gamma = (simd_dot(nProj, tangent) < 0 ? -1 : 1) * acos(cosGamma)

            var horizonCos = SIMD2<Float>(-1, -1)
            for side in 0..<2 {
                let sideSign: Float = side == 0 ? -1 : 1
                for j in 0..<stepsPerSide {
                    let t = (Float(j) + 0.5) / Float(stepsPerSide)
                    let samplePixel = SIMD2<Float>(Float(x) + 0.5, Float(y) + 0.5)
                        + sideSign * dir2 * (t * radiusPixels)
                    let sx = Int(samplePixel.x.rounded(.down)), sy = Int(samplePixel.y.rounded(.down))
                    guard sx >= 0, sx < size, sy >= 0, sy < size else { continue }
                    let (sdx, sdy) = raySlopes(sx, sy, size: size)
                    let sampleZ = scene.viewZ(sdx, sdy)
                    guard sampleZ < 90 else { continue }
                    let samplePosition = SIMD3<Float>(sdx * sampleZ, sdy * sampleZ, -sampleZ)
                    let delta = samplePosition - position
                    let distance = simd_length(delta)
                    guard distance > 1e-5, distance <= worldRadius else { continue }
                    let cosH = simd_dot(delta, viewDirection) / distance
                    horizonCos[side] = max(horizonCos[side], cosH)
                }
            }

            var h1 = -acos(simd_clamp(horizonCos[0], -1, 1))
            var h2 = acos(simd_clamp(horizonCos[1], -1, 1))
            h1 = gamma + max(h1 - gamma, -.pi / 2)
            h2 = gamma + min(h2 - gamma, .pi / 2)
            let arc = 0.25 * (-cos(2 * h1 - gamma) + cos(gamma) + 2 * h1 * sin(gamma))
                + 0.25 * (-cos(2 * h2 - gamma) + cos(gamma) + 2 * h2 * sin(gamma))
            occlusionSum += nProjLen * arc
        }
        return simd_clamp(occlusionSum / Float(slices), 0, 1)
    }

    // MARK: - Metrics

    private func blockMean(_ factors: [Float], size: Int, x: Int, y: Int, radius: Int = 2) -> Float {
        var sum: Float = 0
        var count = 0
        for by in max(0, y - radius)...min(size - 1, y + radius) {
            for bx in max(0, x - radius)...min(size - 1, x + radius) {
                sum += factors[by * size + bx]
                count += 1
            }
        }
        return sum / Float(count)
    }

    // MARK: - Invariant: planes never self-occlude

    /// A plane — at any pitch up to strongly grazing — has an empty hemisphere above every point:
    /// both estimators must report (near) full visibility. Grazing false occlusion here is exactly
    /// the "giant AO smear on the floor" viewport artifact.
    func testPlanesDoNotSelfOccludeAtAnyPitch() throws {
        let harness = try makeHarness()
        let size = 64
        for technique in [Technique.ssaoWorld, .gtao] {
            for pitchDegrees in [Float(0), 30, 45, 60, 75] {
                let scene = pitchedPlane(pitch: pitchDegrees * .pi / 180, distance: 4)
                let factors = try encodeEstimator(
                    harness: harness, technique: technique, size: size, worldRadius: 1, scene: scene)
                // Interior block means only: the margin exceeds the projected sampling radius
                // (~14 px here), because a march that reaches the clamped border measures the
                // screen-edge effect, not the estimator.
                var worst: Float = 1
                for y in stride(from: 20, to: size - 20, by: 4) {
                    for x in stride(from: 20, to: size - 20, by: 4) {
                        worst = min(worst, blockMean(factors, size: size, x: x, y: y))
                    }
                }
                XCTAssertGreaterThanOrEqual(
                    worst, 0.95,
                    "\(technique) at pitch \(pitchDegrees)°: plane self-occludes (worst block mean \(worst))")
            }
        }
    }

    // MARK: - Invariant: occlusion is local

    /// Floor pixels farther than the world radius from every box surface must stay unoccluded.
    func testOcclusionStaysLocalToTheOccluder() throws {
        let harness = try makeHarness()
        let size = 96
        let worldRadius: Float = 0.5
        let scene = boxOnFloor(boxNear: 4, boxFar: 5, halfWidth: 0.5, top: -0.4)
        for technique in [Technique.ssaoWorld, .gtao] {
            let factors = try encodeEstimator(
                harness: harness, technique: technique, size: size, worldRadius: worldRadius, scene: scene)
            var worst: Float = 1
            var worstAt = (0, 0)
            for y in 26..<(size - 26) {
                for x in 26..<(size - 26) {
                    let (dx, dy) = raySlopes(x, y, size: size)
                    let viewZ = scene.viewZ(dx, dy)
                    guard viewZ < 90, scene.normal(dx, dy).y == 1 else { continue } // floor only
                    let p = SIMD3<Float>(dx * viewZ, dy * viewZ, -viewZ)
                    // Point-to-box distance via the clamped closest point on the box bounds.
                    let clamped = SIMD3<Float>(
                        simd_clamp(p.x, -0.5, 0.5),
                        simd_clamp(p.y, -1, -0.4),
                        simd_clamp(p.z, -5, -4))
                    let boxDistance = simd_length(p - clamped)
                    guard boxDistance > worldRadius * 1.6 else { continue }
                    let mean = blockMean(factors, size: size, x: x, y: y, radius: 1)
                    if mean < worst {
                        worst = mean
                        worstAt = (x, y)
                    }
                }
            }
            // Measured residual: extreme-grazing floor rows keep a ~0.08 systematic from the
            // 2-slice jitter+texel-snap march (the production stack averages it with the AO
            // denoiser and TAA). The bound pins today's quality and catches regressions.
            XCTAssertGreaterThanOrEqual(
                worst, 0.90,
                "\(technique): occlusion leaked beyond the world radius (worst \(worst) at \(worstAt))")
        }
    }

    // MARK: - Reference comparison: 90° corner

    /// GTAO against the converged reference in a 90° corner — the shape the estimator's arc
    /// integral exists to get right. Compared as block means on a sparse interior grid.
    func testCornerMatchesConvergedReference() throws {
        let harness = try makeHarness()
        let size = 64
        let worldRadius: Float = 0.5
        let scene = corner(height: 1.2, wallZ: 5)
        let factors = try encodeEstimator(
            harness: harness, technique: .gtao, size: size, worldRadius: worldRadius, scene: scene)

        var totalError: Float = 0
        var maxError: Float = 0
        var samples = 0
        for y in stride(from: 16, to: size - 16, by: 4) {
            for x in stride(from: 16, to: size - 16, by: 4) {
                let estimated = blockMean(factors, size: size, x: x, y: y)
                let reference = referenceVisibility(
                    scene: scene, size: size, worldRadius: worldRadius, x: x, y: y)
                let error = abs(estimated - reference)
                totalError += error
                maxError = max(maxError, error)
                samples += 1
            }
        }
        let meanError = totalError / Float(samples)
        XCTAssertLessThanOrEqual(meanError, 0.12, "GTAO corner mean |error| vs converged reference")
        // Max is a catastrophe guard: single blocks of a 2-slice dithered estimator legitimately
        // deviate near the crease; the mean is the accuracy metric.
        XCTAssertLessThanOrEqual(maxError, 0.35, "GTAO corner max |error| vs converged reference")
    }


    // MARK: - Projected-radius clamp

    /// The world radius must survive projection near the camera. The march footprint is bounded by
    /// a clamp on the projected radius; that clamp used to be a fixed 64 texels, so at production
    /// resolutions any receiver within a few metres got a 64-texel screen-space band instead of its
    /// world radius — the AO under a large occluder ended on a clean arc one clamp away from the
    /// silhouette, and the world-radius setting had no visible effect there. Here the corner is
    /// rendered at 1024 rows with a 2 m radius (≈ 177 texels at the crease) and the estimator is held
    /// to the converged reference (which has no clamp) on the *wall* band 70–100 texels above the
    /// crease: the floor there is 0.8–1.1 m away — well inside the radius, so it occludes strongly in
    /// the reference — but beyond the old clamp's reach, which reported it fully visible.
    func testProjectedRadiusIsNotClampedAtProductionScale() throws {
        let harness = try makeHarness()
        let size = 1024
        let wallZ: Float = 5
        let height: Float = 1.2
        let worldRadius: Float = 2
        let scene = corner(height: height, wallZ: wallZ)
        let factorsByTier = try [RendererAmbientOcclusionQuality.balanced, .high].map { tier in
            try encodeEstimator(
                harness: harness, technique: .gtao, size: size, worldRadius: worldRadius, scene: scene, quality: tier)
        }

        // Crease row: the floor/wall meeting line (y = -height at z = -wallZ) in this projection.
        let creaseNDC = -height / wallZ * p11
        let creaseRow = Int(((1 - creaseNDC) * 0.5 * Float(size)).rounded())
        let projectedRadius = worldRadius * 0.5 * p11 * Float(size) / wallZ
        XCTAssertGreaterThan(projectedRadius, 150, "the scene must project the radius well past 64 texels")

        var estimatedOcclusion: [Float] = [0, 0]
        var referenceOcclusion: Float = 0
        var samples = 0
        for offset in [70, 85, 100] {
            let y = creaseRow - offset
            for x in stride(from: 192, to: size - 192, by: 64) {
                let reference = referenceVisibility(
                    scene: scene, size: size, worldRadius: worldRadius, x: x, y: y,
                    slices: 32, stepsPerSide: 128)
                referenceOcclusion += 1 - reference
                for (tier, factors) in factorsByTier.enumerated() {
                    estimatedOcclusion[tier] += 1 - blockMean(factors, size: size, x: x, y: y)
                }
                samples += 1
            }
        }
        let count = Float(samples)
        let reference = referenceOcclusion / count
        let balanced = estimatedOcclusion[0] / count
        let high = estimatedOcclusion[1] / count
        // The band is strongly occluded in the reference (otherwise the test proves nothing)…
        XCTAssertGreaterThan(reference, 0.1, "reference occlusion in the 70–100 texel band")
        // …and both tiers report it. The old 64-texel clamp left this band at full visibility
        // (occlusion ≈ 0.001) regardless of the world radius. The ratios pin today's residual: a
        // 177-texel radius sampled with 4 (balanced) / 6 (high) steps per side under-resolves the
        // mid-range horizon — measured 0.18 / 0.22 against a reference of 0.34 — so the bound is a
        // regression guard on the clamp, not an accuracy claim; the corner test above is that.
        XCTAssertGreaterThan(
            balanced, 0.35 * reference,
            "balanced GTAO occlusion beyond 64 texels (\(balanced)) vs reference (\(reference))")
        XCTAssertGreaterThan(
            high, balanced,
            "the high tier must resolve the mid-range horizon better than balanced (\(high) vs \(balanced))")
    }

    // MARK: - Temporal stability (shimmer)

    /// Deterministic shimmer metric: on a static grazing plane with the animated dither advancing
    /// (TAA frames), the per-pixel AO value swings frame to frame — that variance is what reads as
    /// boiling in the viewport, because the color-space TAA clamp downstream rejects the swings
    /// instead of averaging them. The AO temporal accumulation must compress the swing on the
    /// scalar signal itself: this pins the mean per-pixel temporal standard deviation of the
    /// accumulated output to a fraction of the raw estimator's (static camera -> zero motion;
    /// exercises `encodeTemporal`'s history path end to end).
    func testTemporalAccumulationCompressesDitherShimmer() throws {
        let harness = try makeHarness()
        let size = 64
        let frames = 12
        // The corner: after the ratio-normalization fix, unoccluded planes are temporally stable
        // by construction — residual shimmer lives where real occlusion exists and each jitter
        // realization finds different horizons (the crease region).
        let scene = corner(height: 1.2, wallZ: 5)

        // Zero-motion velocity target (static camera).
        let motionDescriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .rg16Float, width: size, height: size, mipmapped: false)
        motionDescriptor.usage = [.renderTarget, .shaderRead]
        motionDescriptor.storageMode = .private
        let motion = try XCTUnwrap(harness.device.makeTexture(descriptor: motionDescriptor))
        let zeroCmd = try XCTUnwrap(harness.queue.makeCommandBuffer())
        let clearPass = MTLRenderPassDescriptor()
        clearPass.colorAttachments[0].texture = motion
        clearPass.colorAttachments[0].loadAction = .clear
        clearPass.colorAttachments[0].storeAction = .store
        try XCTUnwrap(zeroCmd.makeRenderCommandEncoder(descriptor: clearPass)).endEncoding()
        zeroCmd.commit()
        zeroCmd.waitUntilCompleted()

        harness.pass.resetHistory()
        var rawFrames: [[Float]] = []
        var accumulatedFrames: [[Float]] = []
        for frame in 0..<frames {
            let raw = try encodeEstimatorTexture(
                harness: harness, technique: .gtao, size: size, worldRadius: 1, scene: scene,
                temporalFrame: Float(frame))
            rawFrames.append(try readFactors(harness: harness, texture: raw, size: size))

            let targetDescriptor = MTLTextureDescriptor.texture2DDescriptor(
                pixelFormat: .r16Float, width: size, height: size, mipmapped: false)
            targetDescriptor.usage = [.shaderWrite, .shaderRead]
            targetDescriptor.storageMode = .private
            let target = try XCTUnwrap(harness.device.makeTexture(descriptor: targetDescriptor))
            let cmd = try XCTUnwrap(harness.queue.makeCommandBuffer())
            let encoder = try XCTUnwrap(harness.pass.makeEncoder(commandBuffer: cmd))
            harness.pass.encodeTemporal(
                current: raw, motion: motion, target: target,
                feedback: 0.9, postUniforms: .identity, encoder: encoder)
            encoder.endEncoding()
            cmd.commit()
            cmd.waitUntilCompleted()
            accumulatedFrames.append(try readFactors(harness: harness, texture: target, size: size))
        }

        // Temporal stddev per pixel over the settled tail (skips the accumulation ramp).
        func meanTemporalStdDev(_ series: [[Float]]) -> Float {
            let tail = Array(series.suffix(6))
            var total: Float = 0
            var count = 0
            // The crease line sits at y ≈ 45 for this corner/projection — sample across it.
            for y in stride(from: 38, to: 56, by: 2) {
                for x in stride(from: 16, to: size - 16, by: 2) {
                    let values = tail.map { $0[y * size + x] }
                    let mean = values.reduce(0, +) / Float(values.count)
                    let variance = values.reduce(0) { $0 + ($1 - mean) * ($1 - mean) } / Float(values.count)
                    total += sqrt(variance)
                    count += 1
                }
            }
            return total / Float(count)
        }

        let rawShimmer = meanTemporalStdDev(rawFrames)
        let accumulatedShimmer = meanTemporalStdDev(accumulatedFrames)
        XCTAssertGreaterThan(
            rawShimmer, 0.01,
            "the raw animated estimator must actually dither (otherwise this test is vacuous)")
        XCTAssertLessThan(
            accumulatedShimmer, rawShimmer * 0.4,
            "temporal accumulation must compress shimmer (raw \(rawShimmer), accumulated \(accumulatedShimmer))")
        XCTAssertLessThan(
            accumulatedShimmer, 0.02, "accumulated AO must be temporally stable in absolute terms")
    }

    // MARK: - Invariant: world radius is view-distance invariant

    /// The same corner viewed from twice the distance must produce the same world-radius occlusion
    /// where the geometry lands on corresponding pixels (the radius is defined in metres, not
    /// pixels). Catches projected-radius scale bugs.
    func testWorldRadiusIsViewDistanceInvariant() throws {
        let harness = try makeHarness()
        let size = 64
        let near = corner(height: 1.2, wallZ: 4)
        let far = corner(height: 2.4, wallZ: 8) // same shape, doubled distances
        for technique in [Technique.ssaoWorld, .gtao] {
            let nearFactors = try encodeEstimator(
                harness: harness, technique: technique, size: size, worldRadius: 0.8, scene: near)
            let farFactors = try encodeEstimator(
                harness: harness, technique: technique, size: size, worldRadius: 0.8, scene: far)
            // The doubled scene halves angular sizes: pixel (x, y) near maps to the midpoint pixel
            // in the far image. Compare the corner seam region (lower half center).
            var totalDelta: Float = 0
            var samples = 0
            for y in stride(from: 34, to: 60, by: 4) {
                for x in stride(from: 12, to: 52, by: 4) {
                    let farX = 32 + (x - 32) / 2
                    let farY = 32 + (y - 32) / 2
                    let nearMean = blockMean(nearFactors, size: size, x: x, y: y)
                    let farMean = blockMean(farFactors, size: size, x: farX, y: farY, radius: 1)
                    totalDelta += abs(nearMean - farMean)
                    samples += 1
                }
            }
            let meanDelta = totalDelta / Float(samples)
            XCTAssertLessThanOrEqual(
                meanDelta, 0.15,
                "\(technique): world-radius occlusion is not view-distance invariant (mean |Δ| \(meanDelta))")
        }
    }
}

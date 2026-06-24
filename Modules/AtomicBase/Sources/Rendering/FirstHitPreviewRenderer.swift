import Foundation

private let firstHitPreviewFireflyLuminanceLimit: Float = 24

private func firstHitPreviewFireflyClamped(_ color: Vector3) -> Vector3 {
    let safeColor = Vector3(max(color.x, 0), max(color.y, 0), max(color.z, 0))
    let luminance = Vector3.dot(safeColor, Vector3(0.2126, 0.7152, 0.0722))
    guard luminance > firstHitPreviewFireflyLuminanceLimit else {
        return safeColor
    }

    return safeColor * (firstHitPreviewFireflyLuminanceLimit / max(luminance, 0.0001))
}

/// Accumulates progressive preview samples into a running average (linear RGB), so repeated
/// `renderProgressive` calls converge toward a noise-free image. Carry one across frames per preview.
public struct FirstHitPreviewAccumulator: Sendable, Equatable {
    public private(set) var width: Int
    public private(set) var height: Int
    /// Number of samples accumulated so far.
    public private(set) var sampleCount: Int
    private var linearRGB: [Vector3]

    /// Creates an empty accumulator (resized on first use).
    public init() {
        self.width = 0
        self.height = 0
        self.sampleCount = 0
        self.linearRGB = []
    }

    /// Discards accumulated samples (e.g. when the scene or camera changes), keeping capacity.
    public mutating func reset() {
        width = 0
        height = 0
        sampleCount = 0
        linearRGB.removeAll(keepingCapacity: true)
    }

    fileprivate mutating func prepare(width: Int, height: Int) {
        guard self.width != width || self.height != height || linearRGB.count != width * height else {
            return
        }

        self.width = width
        self.height = height
        self.sampleCount = 0
        self.linearRGB = Array(repeating: .zero, count: width * height)
    }

    fileprivate mutating func accumulate(_ color: Vector3, at index: Int) -> Vector3 {
        let nextSampleCount = sampleCount + 1
        let previousWeight = Float(sampleCount)
        let clampedColor = firstHitPreviewFireflyClamped(color)
        let next = (linearRGB[index] * previousWeight + clampedColor) / Float(nextSampleCount)
        linearRGB[index] = next
        return next
    }

    fileprivate mutating func finishSample() {
        sampleCount += 1
    }
}

struct FirstHitPreviewPixelAttributes: Sendable, Equatable {
    var normal: Vector3
    var hitDistance: Float

    static let miss = FirstHitPreviewPixelAttributes(normal: .zero, hitDistance: -1)
}

struct FirstHitPreviewFrame: Sendable {
    var image: RenderedImage
    var attributes: [FirstHitPreviewPixelAttributes]
    var sampleCount: Int
}

/// Minimal CPU first-hit preview used to make `pathTracer` visibly distinct before the
/// full progressive/path-traced Metal backend exists. It shares the same snapshot/BVH contract.
public struct FirstHitPreviewRenderer: Sendable {
    private struct PreviewMaterialProperties {
        var baseColor: Vector3
        var roughness: Float
        var metallic: Float
        var specularStrength: Float
        var clearcoat: Float
        var clearcoatRoughness: Float
        var sheen: Float
        var sheenTint: Vector3
        var sheenRoughness: Float
        var anisotropy: Float
        var anisotropyRotation: Float
        var emission: Vector3
        var ambientOcclusion: Float
        var normal: Vector3
        var tangent: Vector3
        var bitangent: Vector3
        var lightingEnabled: Bool
        var isEmissive: Bool
        // Principled glass/scatter channels (preview-approximate).
        var transmission: Float
        var ior: Float
        var thickness: Float
        var attenuationColor: Vector3
        var attenuationDistance: Float
        var subsurface: Float
        var subsurfaceColor: Vector3
        var subsurfaceRadius: Float
    }

    fileprivate struct Tile: Sendable {
        var minX: Int
        var maxX: Int
        var minY: Int
        var maxY: Int
    }

    fileprivate struct TileRenderResult: Sendable {
        var tile: Tile
        var colors: [Vector3]
        var attributes: [FirstHitPreviewPixelAttributes]
    }

    /// Longest output side in pixels; larger requests are scaled down to this (preview is cheap-ish).
    public var maximumDimension: Int
    /// Angular radius (radians) of the directional light disc, giving soft shadow penumbrae.
    public var directionalLightAngularRadiusRadians: Float
    /// Scales the one-bounce indirect diffuse (cheap GI approximation).
    public var indirectDiffuseBounceIntensity: Float
    /// Scales the preview-only single reflected-specular secondary ray.
    ///
    /// This is not a full specular path tracer: rough surfaces jitter one bounded ray per
    /// progressive sample, and future material-PDF work should replace the approximation.
    public var reflectedSpecularIntensity: Float

    /// Creates a first-hit preview renderer.
    public init(
        maximumDimension: Int = 320,
        directionalLightAngularRadiusRadians: Float = 0.035,
        indirectDiffuseBounceIntensity: Float = 0.35,
        reflectedSpecularIntensity: Float = 1.0
    ) {
        self.maximumDimension = max(32, maximumDimension)
        self.directionalLightAngularRadiusRadians = max(0, directionalLightAngularRadiusRadians)
        self.indirectDiffuseBounceIntensity = max(0, indirectDiffuseBounceIntensity)
        self.reflectedSpecularIntensity = max(0, reflectedSpecularIntensity)
    }

    /// Renders a single-sample preview image, building the acceleration structure from `snapshot`.
    ///
    /// - Performance: This builds a fresh ``RenderAccelerationStructure`` on every call. For
    ///   repeated renders of unchanged geometry, build it once and use the overload that takes a
    ///   prebuilt `accelerationStructure`.
    public func render(snapshot: SceneRenderSnapshot, requestedWidth: Int, requestedHeight: Int) -> RenderedImage {
        renderFrame(
            snapshot: snapshot,
            accelerationStructure: RenderAccelerationStructure(snapshot: snapshot),
            requestedWidth: requestedWidth,
            requestedHeight: requestedHeight
        ).image
    }

    /// Renders a single-sample preview image against a prebuilt `accelerationStructure` (reuse it
    /// across calls when the geometry is unchanged).
    public func render(
        snapshot: SceneRenderSnapshot,
        accelerationStructure: RenderAccelerationStructure,
        requestedWidth: Int,
        requestedHeight: Int
    ) -> RenderedImage {
        renderFrame(
            snapshot: snapshot,
            accelerationStructure: accelerationStructure,
            requestedWidth: requestedWidth,
            requestedHeight: requestedHeight
        ).image
    }

    func renderFrame(
        snapshot: SceneRenderSnapshot,
        accelerationStructure: RenderAccelerationStructure,
        requestedWidth: Int,
        requestedHeight: Int,
        exposure: Float = 0,
        toneMappingMode: RendererToneMappingMode = .none
    ) -> FirstHitPreviewFrame {
        let size = renderSize(requestedWidth: requestedWidth, requestedHeight: requestedHeight)
        let textureSampler = CPUTextureSampler(snapshot: snapshot)
        var pixels = [UInt8](repeating: 255, count: size.width * size.height * 4)
        var attributes = [FirstHitPreviewPixelAttributes](
            repeating: .miss,
            count: size.width * size.height
        )
        var traversalScratch = RenderAccelerationTraversalScratch()

        for y in 0..<size.height {
            for x in 0..<size.width {
                let pixelIndex = y * size.width + x
                let ray = makeCameraRay(
                    snapshot: snapshot,
                    x: x,
                    y: y,
                    width: size.width,
                    height: size.height,
                    jitter: .zero
                )
                let color: Vector3
                if let hit = accelerationStructure.intersect(ray, scratch: &traversalScratch) {
                    let shaded = shadeResult(
                        hit: hit,
                        snapshot: snapshot,
                        accelerationStructure: accelerationStructure,
                        textureSampler: textureSampler,
                        sampleIndex: 0,
                        pixelIndex: pixelIndex,
                        traversalScratch: &traversalScratch
                    )
                    color = applyVolumetricMedium(
                        shaded.color,
                        ray: ray,
                        hitDistance: hit.distance,
                        snapshot: snapshot,
                        sampleIndex: 0,
                        pixelIndex: pixelIndex
                    )
                    attributes[pixelIndex] = FirstHitPreviewPixelAttributes(
                        normal: shaded.normal,
                        hitDistance: hit.distance
                    )
                } else {
                    color = applyVolumetricMedium(
                        backgroundColor(direction: ray.direction, environment: snapshot.environment),
                        ray: ray,
                        hitDistance: nil,
                        snapshot: snapshot,
                        sampleIndex: 0,
                        pixelIndex: pixelIndex
                    )
                }
                write(
                    color: applyViewTransform(
                        firstHitPreviewFireflyClamped(color),
                        exposure: exposure,
                        toneMappingMode: toneMappingMode
                    ),
                    to: &pixels,
                    x: x,
                    y: y,
                    width: size.width
                )
            }
        }

        return FirstHitPreviewFrame(
            image: RenderedImage(width: size.width, height: size.height, rgba8Pixels: pixels),
            attributes: attributes,
            sampleCount: 1
        )
    }

    /// Adds one jittered sample to `accumulator` and returns the current converged image. Call
    /// repeatedly (carrying the same accumulator) to refine; reset the accumulator on scene changes.
    public func renderProgressive(
        snapshot: SceneRenderSnapshot,
        accelerationStructure: RenderAccelerationStructure,
        requestedWidth: Int,
        requestedHeight: Int,
        accumulator: inout FirstHitPreviewAccumulator
    ) -> RenderedImage {
        renderProgressiveFrame(
            snapshot: snapshot,
            accelerationStructure: accelerationStructure,
            requestedWidth: requestedWidth,
            requestedHeight: requestedHeight,
            accumulator: &accumulator,
            shouldCancel: { false }
        )!.image
    }

    /// Cancellable progressive render: renders tiles in parallel, periodically checking
    /// `shouldCancel`. Returns `nil` if cancelled before completing the sample.
    public func renderProgressive(
        snapshot: SceneRenderSnapshot,
        accelerationStructure: RenderAccelerationStructure,
        requestedWidth: Int,
        requestedHeight: Int,
        accumulator: inout FirstHitPreviewAccumulator,
        shouldCancel: @escaping @Sendable () -> Bool
    ) -> RenderedImage? {
        renderProgressiveFrame(
            snapshot: snapshot,
            accelerationStructure: accelerationStructure,
            requestedWidth: requestedWidth,
            requestedHeight: requestedHeight,
            accumulator: &accumulator,
            shouldCancel: shouldCancel
        )?.image
    }

    func renderProgressiveFrame(
        snapshot: SceneRenderSnapshot,
        accelerationStructure: RenderAccelerationStructure,
        requestedWidth: Int,
        requestedHeight: Int,
        accumulator: inout FirstHitPreviewAccumulator,
        exposure: Float = 0,
        toneMappingMode: RendererToneMappingMode = .none,
        shouldCancel: @escaping @Sendable () -> Bool
    ) -> FirstHitPreviewFrame? {
        let size = renderSize(requestedWidth: requestedWidth, requestedHeight: requestedHeight)
        let textureSampler = CPUTextureSampler(snapshot: snapshot)
        accumulator.prepare(width: size.width, height: size.height)

        let sampleIndex = accumulator.sampleCount
        let jitter = pixelJitter(forSample: sampleIndex)
        let tileResults = renderSampleTiles(
            snapshot: snapshot,
            accelerationStructure: accelerationStructure,
            textureSampler: textureSampler,
            width: size.width,
            height: size.height,
            sampleIndex: sampleIndex,
            jitter: jitter,
            shouldCancel: shouldCancel
        )
        guard let tileResults, !shouldCancel() else { return nil }

        var pixels = [UInt8](repeating: 255, count: size.width * size.height * 4)
        var attributes = [FirstHitPreviewPixelAttributes](
            repeating: .miss,
            count: size.width * size.height
        )
        for result in tileResults {
            var localIndex = 0
            for y in result.tile.minY..<result.tile.maxY {
                for x in result.tile.minX..<result.tile.maxX {
                    let accumulationIndex = y * size.width + x
                    let averagedColor = accumulator.accumulate(result.colors[localIndex], at: accumulationIndex)
                    write(
                        color: applyViewTransform(
                            averagedColor,
                            exposure: exposure,
                            toneMappingMode: toneMappingMode
                        ),
                        to: &pixels,
                        x: x,
                        y: y,
                        width: size.width
                    )
                    attributes[accumulationIndex] = result.attributes[localIndex]
                    localIndex += 1
                }
            }
        }

        accumulator.finishSample()
        return FirstHitPreviewFrame(
            image: RenderedImage(width: size.width, height: size.height, rgba8Pixels: pixels),
            attributes: attributes,
            sampleCount: accumulator.sampleCount
        )
    }

    private func renderSampleTiles(
        snapshot: SceneRenderSnapshot,
        accelerationStructure: RenderAccelerationStructure,
        textureSampler: CPUTextureSampler,
        width: Int,
        height: Int,
        sampleIndex: Int,
        jitter: Vector2,
        shouldCancel: @escaping @Sendable () -> Bool
    ) -> [TileRenderResult]? {
        let tiles = makeTiles(width: width, height: height)
        guard !tiles.isEmpty else { return [] }
        if tiles.count == 1 {
            guard !shouldCancel() else { return nil }
            guard let result = renderTile(
                tiles[0],
                snapshot: snapshot,
                accelerationStructure: accelerationStructure,
                textureSampler: textureSampler,
                width: width,
                height: height,
                sampleIndex: sampleIndex,
                jitter: jitter,
                shouldCancel: shouldCancel
            ) else { return nil }
            return [result]
        }

        let resultStore = TileRenderResultStore(count: tiles.count)
        let cancellationFlag = PreviewCancellationFlag()
        DispatchQueue.concurrentPerform(iterations: tiles.count) { tileIndex in
            guard !cancellationFlag.isCancelled, !shouldCancel() else {
                cancellationFlag.cancel()
                return
            }
            guard let result = renderTile(
                tiles[tileIndex],
                snapshot: snapshot,
                accelerationStructure: accelerationStructure,
                textureSampler: textureSampler,
                width: width,
                height: height,
                sampleIndex: sampleIndex,
                jitter: jitter,
                shouldCancel: shouldCancel
            ) else {
                cancellationFlag.cancel()
                return
            }
            resultStore.set(result, at: tileIndex)
        }

        guard !cancellationFlag.isCancelled, !shouldCancel() else { return nil }
        return resultStore.results()
    }

    private func renderTile(
        _ tile: Tile,
        snapshot: SceneRenderSnapshot,
        accelerationStructure: RenderAccelerationStructure,
        textureSampler: CPUTextureSampler,
        width: Int,
        height: Int,
        sampleIndex: Int,
        jitter: Vector2,
        shouldCancel: @escaping @Sendable () -> Bool
    ) -> TileRenderResult? {
        var colors: [Vector3] = []
        var attributes: [FirstHitPreviewPixelAttributes] = []
        let pixelCount = (tile.maxX - tile.minX) * (tile.maxY - tile.minY)
        colors.reserveCapacity(pixelCount)
        attributes.reserveCapacity(pixelCount)
        var traversalScratch = RenderAccelerationTraversalScratch()

        for y in tile.minY..<tile.maxY {
            guard !shouldCancel() else { return nil }
            for x in tile.minX..<tile.maxX {
                let ray = makeCameraRay(
                    snapshot: snapshot,
                    x: x,
                    y: y,
                    width: width,
                    height: height,
                    jitter: jitter
                )
                let pixelIndex = y * width + x
                if let hit = accelerationStructure.intersect(ray, scratch: &traversalScratch) {
                    let shaded = shadeResult(
                        hit: hit,
                        snapshot: snapshot,
                        accelerationStructure: accelerationStructure,
                        textureSampler: textureSampler,
                        sampleIndex: sampleIndex,
                        pixelIndex: pixelIndex,
                        traversalScratch: &traversalScratch
                    )
                    colors.append(applyVolumetricMedium(
                        shaded.color,
                        ray: ray,
                        hitDistance: hit.distance,
                        snapshot: snapshot,
                        sampleIndex: sampleIndex,
                        pixelIndex: pixelIndex
                    ))
                    attributes.append(FirstHitPreviewPixelAttributes(
                        normal: shaded.normal,
                        hitDistance: hit.distance
                    ))
                } else {
                    colors.append(applyVolumetricMedium(
                        backgroundColor(direction: ray.direction, environment: snapshot.environment),
                        ray: ray,
                        hitDistance: nil,
                        snapshot: snapshot,
                        sampleIndex: sampleIndex,
                        pixelIndex: pixelIndex
                    ))
                    attributes.append(.miss)
                }
            }
        }

        return TileRenderResult(tile: tile, colors: colors, attributes: attributes)
    }

    private func makeTiles(width: Int, height: Int) -> [Tile] {
        let tileWidth = 32
        let tileHeight = 16
        var tiles: [Tile] = []
        tiles.reserveCapacity(((width + tileWidth - 1) / tileWidth) * ((height + tileHeight - 1) / tileHeight))
        var minY = 0
        while minY < height {
            let maxY = min(minY + tileHeight, height)
            var minX = 0
            while minX < width {
                let maxX = min(minX + tileWidth, width)
                tiles.append(Tile(minX: minX, maxX: maxX, minY: minY, maxY: maxY))
                minX += tileWidth
            }
            minY += tileHeight
        }
        return tiles
    }

    /// The actual output size for a requested size, scaled so the longest side fits ``maximumDimension``.
    public func renderSize(requestedWidth: Int, requestedHeight: Int) -> (width: Int, height: Int) {
        let width = max(1, requestedWidth)
        let height = max(1, requestedHeight)
        let maxSide = max(width, height)
        guard maxSide > maximumDimension else {
            return (width, height)
        }

        let scale = Float(maximumDimension) / Float(maxSide)
        return (
            max(1, Int((Float(width) * scale).rounded())),
            max(1, Int((Float(height) * scale).rounded()))
        )
    }

    private func makeCameraRay(
        snapshot: SceneRenderSnapshot,
        x: Int,
        y: Int,
        width: Int,
        height: Int,
        jitter: Vector2
    ) -> Ray {
        let camera = snapshot.camera
        let ndcX = ((Float(x) + 0.5 + jitter.x) / Float(width)) * 2 - 1
        let ndcY = 1 - ((Float(y) + 0.5 + jitter.y) / Float(height)) * 2
        let tanHalfFOV = tan(camera.fieldOfViewYRadians * 0.5)
        let viewX = (ndcX + camera.principalPointOffset.x) * tanHalfFOV * camera.aspectRatio
        let viewY = (ndcY + camera.principalPointOffset.y) * tanHalfFOV
        let direction = (camera.forward + camera.right * viewX + camera.up * viewY).normalized()
        return Ray(origin: camera.position, direction: direction)
    }

    private func pixelJitter(forSample sampleIndex: Int) -> Vector2 {
        guard sampleIndex > 0 else { return .zero }
        return Vector2(
            halton(sampleIndex, base: 2) - 0.5,
            halton(sampleIndex, base: 3) - 0.5
        )
    }

    private func halton(_ index: Int, base: Int) -> Float {
        Self.haltonValue(index, base: base)
    }

    private func shade(
        hit: RenderRayHit,
        snapshot: SceneRenderSnapshot,
        accelerationStructure: RenderAccelerationStructure,
        textureSampler: CPUTextureSampler,
        sampleIndex: Int,
        pixelIndex: Int,
        traversalScratch: inout RenderAccelerationTraversalScratch
    ) -> Vector3 {
        shadeResult(
            hit: hit,
            snapshot: snapshot,
            accelerationStructure: accelerationStructure,
            textureSampler: textureSampler,
            sampleIndex: sampleIndex,
            pixelIndex: pixelIndex,
            traversalScratch: &traversalScratch
        ).color
    }

    private func shadeResult(
        hit: RenderRayHit,
        snapshot: SceneRenderSnapshot,
        accelerationStructure: RenderAccelerationStructure,
        textureSampler: CPUTextureSampler,
        sampleIndex: Int,
        pixelIndex: Int,
        traversalScratch: inout RenderAccelerationTraversalScratch
    ) -> (color: Vector3, normal: Vector3) {
        let material = materialProperties(for: hit, textureSampler: textureSampler)
        if material.isEmissive || !material.lightingEnabled {
            return (material.baseColor + material.emission, hit.normal.normalized())
        }

        let viewDirection = (snapshot.camera.position - hit.position).normalized()
        var opaque = componentMultiply(material.baseColor, clampedNonNegative(snapshot.ambientLight)) * material.ambientOcclusion
        opaque = opaque + directLighting(
            hit: hit,
            material: material,
            viewDirection: viewDirection,
            includeSpecular: true,
            snapshot: snapshot,
            accelerationStructure: accelerationStructure,
            textureSampler: textureSampler,
            sampleIndex: sampleIndex,
            pixelIndex: pixelIndex,
            traversalScratch: &traversalScratch
        )
        opaque = opaque + indirectDiffuseLighting(
            from: hit,
            material: material,
            snapshot: snapshot,
            accelerationStructure: accelerationStructure,
            textureSampler: textureSampler,
            sampleIndex: sampleIndex,
            pixelIndex: pixelIndex,
            traversalScratch: &traversalScratch
        )

        // Transmission fades the opaque body toward the refracted background; the Fresnel
        // reflection lobe is added on top afterward so glass keeps its specular highlight.
        var color = opaque
        if material.transmission > 0 {
            let transmitted = transmittedRefractionLighting(
                from: hit,
                material: material,
                viewDirection: viewDirection,
                snapshot: snapshot,
                accelerationStructure: accelerationStructure,
                textureSampler: textureSampler,
                sampleIndex: sampleIndex,
                pixelIndex: pixelIndex,
                traversalScratch: &traversalScratch
            )
            color = mix(opaque, transmitted, min(material.transmission, 1))
        }

        color = color + reflectedSpecularLighting(
            from: hit,
            material: material,
            viewDirection: viewDirection,
            snapshot: snapshot,
            accelerationStructure: accelerationStructure,
            textureSampler: textureSampler,
            sampleIndex: sampleIndex,
            pixelIndex: pixelIndex,
            traversalScratch: &traversalScratch
        )
        color = color + material.emission
        return (color, material.normal.normalized())
    }

    private func applyVolumetricMedium(
        _ linearColor: Vector3,
        ray: Ray,
        hitDistance: Float?,
        snapshot: SceneRenderSnapshot,
        sampleIndex: Int,
        pixelIndex: Int
    ) -> Vector3 {
        let volumetric = snapshot.volumetric.sanitized()
        guard volumetric.isEnabled else { return linearColor }

        let maxDistance = max(volumetric.maxDistance, 0.001)
        let marchDistance = min(hitDistance ?? maxDistance, maxDistance)
        let sampleCount = max(1, min(32, volumetric.sampleCount))
        let stepLength = marchDistance / Float(sampleCount)
        let scattering = max(volumetric.scattering, 0)
        let absorption = max(volumetric.absorption, 0)
        let extinction = scattering + absorption
        guard extinction > 0, stepLength > 0 else { return linearColor }

        let rayDirection = ray.direction.normalized()
        let ambientScatter = clampedNonNegative(volumetric.ambientColor) * max(volumetric.ambientIntensity, 0)
        var opticalDepth: Float = 0
        var inScatter = Vector3.zero

        for sample in 0..<sampleCount {
            let travel = (Float(sample) + 0.5) * stepLength
            let position = ray.origin + rayDirection * travel
            let density = volumetricDensity(at: position, settings: volumetric)
            guard density > 0.00001 else { continue }

            let transmittance = exp(-extinction * opticalDepth)
            var source = ambientScatter
            for light in snapshot.lights {
                source = source + volumetricLightRadiance(
                    light: light,
                    samplePosition: position,
                    rayDirection: rayDirection,
                    settings: volumetric,
                    sampleIndex: sampleIndex,
                    pixelIndex: pixelIndex
                )
            }

            inScatter = inScatter + source * (scattering * density * transmittance * stepLength)
            opticalDepth += density * stepLength
        }

        let surfaceTransmittance = exp(-extinction * opticalDepth)
        return linearColor * surfaceTransmittance + inScatter
    }

    private func volumetricDensity(at position: Vector3, settings: RendererVolumetricSettings) -> Float {
        guard settings.heightFalloff > 0 else { return 1 }
        let altitude = max(position.y - settings.height, 0)
        return exp(-altitude * settings.heightFalloff)
    }

    private func volumetricLightRadiance(
        light: RenderLight,
        samplePosition: Vector3,
        rayDirection: Vector3,
        settings: RendererVolumetricSettings,
        sampleIndex: Int,
        pixelIndex: Int
    ) -> Vector3 {
        guard light.participatesInVolumetrics, light.intensity > 0 else { return .zero }

        let lightDirection: Vector3
        var attenuation: Float = 1
        switch light.type {
        case .directional:
            lightDirection = sampledDirectionalLightDirection(
                baseDirection: (-light.direction).normalized(),
                sampleIndex: sampleIndex,
                pixelIndex: pixelIndex
            )
        case .point, .spot:
            let centerToLight = light.position - samplePosition
            let centerDistance = centerToLight.length()
            guard centerDistance > 0.0001 else { return .zero }

            let centerDirection = centerToLight / centerDistance
            let sampledPosition = sampledLocalLightPosition(
                lightPosition: light.position,
                directionToLight: centerDirection,
                sourceRadius: light.sourceRadius,
                sampleIndex: sampleIndex,
                pixelIndex: pixelIndex
            )
            let toLight = sampledPosition - samplePosition
            let distanceToLight = toLight.length()
            guard distanceToLight > 0.0001 else { return .zero }

            lightDirection = toLight / distanceToLight
            let range = max(light.range, 0.0001)
            let normalizedDistance = min(max(distanceToLight / range, 0), 1)
            attenuation = (1 - normalizedDistance) * (1 - normalizedDistance)

            if light.type == .spot {
                let spotAxis = light.direction.normalized()
                let outerConeAngle = max(light.outerConeAngle, 0)
                let innerConeAngle = min(max(light.innerConeAngle, 0), outerConeAngle)
                let cosAngle = Vector3.dot(spotAxis, -lightDirection)
                attenuation *= smoothstep(
                    edge0: cos(outerConeAngle),
                    edge1: cos(innerConeAngle),
                    value: cosAngle
                )
            }

        case .ambient:
            return .zero
        }

        guard attenuation > 0 else { return .zero }
        let phase = henyeyGreensteinPhase(
            cosTheta: Vector3.dot(lightDirection, -rayDirection),
            anisotropy: settings.anisotropy
        )
        return clampedNonNegative(light.color) * (light.intensity * attenuation * phase)
    }

    private func henyeyGreensteinPhase(cosTheta: Float, anisotropy: Float) -> Float {
        let g = min(max(anisotropy, -0.95), 0.95)
        let gSquared = g * g
        let denominator = max(1 + gSquared - 2 * g * min(max(cosTheta, -1), 1), 0.001)
        return (1 - gSquared) / max(4 * Float.pi * pow(denominator, 1.5), 0.0001)
    }

    private func directLighting(
        hit: RenderRayHit,
        material: PreviewMaterialProperties,
        viewDirection: Vector3,
        includeSpecular: Bool,
        snapshot: SceneRenderSnapshot,
        accelerationStructure: RenderAccelerationStructure,
        textureSampler: CPUTextureSampler,
        sampleIndex: Int,
        pixelIndex: Int,
        traversalScratch: inout RenderAccelerationTraversalScratch
    ) -> Vector3 {
        guard material.lightingEnabled, !material.isEmissive else { return .zero }

        let normal = material.normal.normalized()
        let resolvedViewDirection = viewDirection.length() > 0 ? viewDirection.normalized() : normal
        let nDotV = max(Vector3.dot(normal, resolvedViewDirection), 0.0001)
        var color = Vector3.zero

        for light in snapshot.lights where light.intensity > 0 {
            guard let sample = lightSample(
                for: light,
                from: hit,
                sampleIndex: sampleIndex,
                pixelIndex: pixelIndex
            ) else {
                continue
            }

            let visibility = directLightVisibility(
                from: hit,
                toward: sample.direction,
                light: light,
                maxDistance: sample.maxDistance,
                accelerationStructure: accelerationStructure,
                traversalScratch: &traversalScratch
            )
            let nDotL = max(Vector3.dot(normal, sample.direction), 0)
            let lightScale = sample.attenuation * visibility * light.intensity
            let radiance = clampedNonNegative(light.color) * lightScale
            let f0 = f0(for: material)
            let halfVector = (sample.direction + resolvedViewDirection).normalized()
            let hDotV = max(Vector3.dot(halfVector, resolvedViewDirection), 0)
            let fresnel = includeSpecular ? fresnelSchlick(cosTheta: hDotV, f0: f0) : .zero
            let diffuseWeight = includeSpecular
                ? (Vector3(1, 1, 1) - fresnel) * (1 - material.metallic)
                : Vector3(1 - material.metallic, 1 - material.metallic, 1 - material.metallic)
            let diffuseBRDF = componentMultiply(diffuseWeight, material.baseColor) / Float.pi
            color = color + componentMultiply(diffuseBRDF, radiance) * nDotL

            if includeSpecular, nDotL > 0, material.specularStrength > 0 || material.metallic > 0 {
                let specular = directSpecular(
                    material: material,
                    normal: normal,
                    lightDirection: sample.direction,
                    viewDirection: resolvedViewDirection,
                    nDotL: nDotL,
                    nDotV: nDotV,
                    radiance: radiance
                )
                color = color + specular
            }
            if includeSpecular, nDotL > 0, material.clearcoat > 0 {
                color = color + directClearcoatSpecular(
                    material: material,
                    normal: normal,
                    lightDirection: sample.direction,
                    viewDirection: resolvedViewDirection,
                    nDotL: nDotL,
                    nDotV: nDotV,
                    radiance: radiance
                )
            }
            if includeSpecular, nDotL > 0, material.sheen > 0 {
                color = color + directSheen(
                    material: material,
                    lightDirection: sample.direction,
                    viewDirection: resolvedViewDirection,
                    nDotL: nDotL,
                    radiance: radiance
                )
            }
            if includeSpecular, material.subsurface > 0 {
                // Approximate subsurface translucency: a wrapped front term plus a back-lit glow
                // that ignores the surface's own shadowing so thin objects transmit light through.
                let nDotLSigned = Vector3.dot(normal, sample.direction)
                let wrap: Float = 0.5
                let wrappedFront = max((nDotLSigned + wrap) / (1 + wrap), 0)
                let back = max(-nDotLSigned, 0)
                let unshadowedRadiance = clampedNonNegative(light.color) * (sample.attenuation * light.intensity)
                let scatter = (wrappedFront * 0.25 + back * 0.5) * material.subsurface * (1 - material.metallic)
                color = color + componentMultiply(material.subsurfaceColor, unshadowedRadiance) * scatter
            }
        }

        return color
    }

    private func indirectDiffuseLighting(
        from hit: RenderRayHit,
        material: PreviewMaterialProperties,
        snapshot: SceneRenderSnapshot,
        accelerationStructure: RenderAccelerationStructure,
        textureSampler: CPUTextureSampler,
        sampleIndex: Int,
        pixelIndex: Int,
        traversalScratch: inout RenderAccelerationTraversalScratch
    ) -> Vector3 {
        guard indirectDiffuseBounceIntensity > 0, material.lightingEnabled, !material.isEmissive else { return .zero }

        let bounceDirection = cosineWeightedHemisphereDirection(
            normal: material.normal,
            sampleIndex: sampleIndex,
            pixelIndex: pixelIndex
        )
        let rayBias: Float = 0.001
        let bounceNormal = material.normal.normalized()
        let bounceRay = Ray(origin: hit.position + bounceNormal * rayBias, direction: bounceDirection)
        guard let bounceHit = accelerationStructure.intersect(bounceRay, tMin: rayBias, scratch: &traversalScratch) else {
            return .zero
        }

        let bounceMaterial = materialProperties(for: bounceHit, textureSampler: textureSampler)
        let bounceDirect = directLighting(
            hit: bounceHit,
            material: bounceMaterial,
            viewDirection: -bounceDirection,
            includeSpecular: false,
            snapshot: snapshot,
            accelerationStructure: accelerationStructure,
            textureSampler: textureSampler,
            sampleIndex: sampleIndex,
            pixelIndex: pixelIndex &* 31 &+ 17,
            traversalScratch: &traversalScratch
        )
        let diffuseBaseColor = material.baseColor * (1 - material.metallic)
        return componentMultiply(diffuseBaseColor, bounceDirect) * indirectDiffuseBounceIntensity * material.ambientOcclusion
    }

    private func reflectedSpecularLighting(
        from hit: RenderRayHit,
        material: PreviewMaterialProperties,
        viewDirection: Vector3,
        snapshot: SceneRenderSnapshot,
        accelerationStructure: RenderAccelerationStructure,
        textureSampler: CPUTextureSampler,
        sampleIndex: Int,
        pixelIndex: Int,
        traversalScratch: inout RenderAccelerationTraversalScratch
    ) -> Vector3 {
        guard reflectedSpecularIntensity > 0,
              material.lightingEnabled,
              !material.isEmissive,
              material.roughness < 0.98 ||
              (material.clearcoat > 0 && material.clearcoatRoughness < 0.98) else {
            return .zero
        }

        let normal = material.normal.normalized()
        let resolvedViewDirection = viewDirection.length() > 0 ? viewDirection.normalized() : normal
        let nDotV = max(Vector3.dot(normal, resolvedViewDirection), 0)
        guard nDotV > 0 else { return .zero }

        let hasBaseReflection = material.roughness < 0.98 && (material.specularStrength > 0 || material.metallic > 0)
        let hasClearcoatReflection = material.clearcoat > 0 && material.clearcoatRoughness < 0.98
        guard hasBaseReflection || hasClearcoatReflection else { return .zero }

        let baseRoughness = max(SurfaceProperties.minimumRoughness, min(1, material.roughness))
        let clearcoatRoughness = max(SurfaceProperties.minimumRoughness, min(1, material.clearcoatRoughness))
        let roughness = hasBaseReflection && hasClearcoatReflection
            ? min(baseRoughness, clearcoatRoughness)
            : (hasBaseReflection ? baseRoughness : clearcoatRoughness)
        let mirrorDirection = reflect(-resolvedViewDirection, around: normal).normalized()
        let reflectionDirection = Self.sampledReflectionDirection(
            mirrorDirection: mirrorDirection,
            normal: normal,
            roughness: roughness,
            sampleIndex: sampleIndex,
            pixelIndex: pixelIndex
        )
        guard reflectionDirection.length() > 0,
              Vector3.dot(reflectionDirection, normal) > 0.0001 else {
            return .zero
        }

        let smoothness = max(1 - roughness, 0)
        let baseFresnel = hasBaseReflection ? fresnelSchlick(cosTheta: nDotV, f0: f0(for: material)) : .zero
        let baseWeight = hasBaseReflection ? smoothness * smoothness : 0
        let clearcoatSmoothness = max(1 - clearcoatRoughness, 0)
        let clearcoatFresnel = hasClearcoatReflection
            ? fresnelSchlick(cosTheta: nDotV, f0: Vector3(0.04, 0.04, 0.04))
            : .zero
        let clearcoatWeight = hasClearcoatReflection ? clearcoatSmoothness * clearcoatSmoothness * material.clearcoat : 0
        let reflectionFactor = (baseFresnel * baseWeight + clearcoatFresnel * clearcoatWeight)
            * reflectedSpecularIntensity
            * material.ambientOcclusion
        guard maxComponent(reflectionFactor) > 0.0001 else { return .zero }

        let rayBias: Float = 0.001
        let reflectionRay = Ray(origin: hit.position + reflectionDirection * rayBias, direction: reflectionDirection)
        let reflectedRadiance: Vector3
        if let reflectionHit = accelerationStructure.intersect(reflectionRay, tMin: rayBias, scratch: &traversalScratch) {
            reflectedRadiance = secondarySurfaceRadiance(
                hit: reflectionHit,
                viewDirection: -reflectionDirection,
                snapshot: snapshot,
                accelerationStructure: accelerationStructure,
                textureSampler: textureSampler,
                sampleIndex: sampleIndex,
                pixelIndex: pixelIndex &* 73 &+ 29,
                traversalScratch: &traversalScratch
            )
        } else {
            reflectedRadiance = backgroundColor(direction: reflectionDirection, environment: snapshot.environment)
        }

        return componentMultiply(reflectedRadiance, reflectionFactor)
    }

    /// One refracted secondary ray for transparent (glass) materials: Snell refraction through the
    /// front interface, Beer-Lambert volume attenuation over the traversed segment, and Fresnel
    /// transmittance weighting. The Fresnel-reflected lobe is added by `reflectedSpecularLighting`.
    private func transmittedRefractionLighting(
        from hit: RenderRayHit,
        material: PreviewMaterialProperties,
        viewDirection: Vector3,
        snapshot: SceneRenderSnapshot,
        accelerationStructure: RenderAccelerationStructure,
        textureSampler: CPUTextureSampler,
        sampleIndex: Int,
        pixelIndex: Int,
        traversalScratch: inout RenderAccelerationTraversalScratch
    ) -> Vector3 {
        let normal = material.normal.normalized()
        let resolvedViewDirection = viewDirection.length() > 0 ? viewDirection.normalized() : normal
        let nDotV = max(Vector3.dot(normal, resolvedViewDirection), 0)
        let ior = max(material.ior, 1.0001)

        // Dielectric Fresnel reflectance at normal incidence derived from the IOR.
        let r0 = ((ior - 1) / (ior + 1)) * ((ior - 1) / (ior + 1))
        let fresnel = fresnelSchlick(cosTheta: nDotV, f0: Vector3(r0, r0, r0))
        let transmitWeight = clampedNonNegative(Vector3(1, 1, 1) - fresnel)
        guard maxComponent(transmitWeight) > 0.0001 else { return .zero }

        // Refract the view ray into the denser medium (entering: eta = 1 / ior).
        let incident = -resolvedViewDirection
        let refractionDirection: Vector3
        if let refracted = refract(incident, normal: normal, eta: 1 / ior), refracted.length() > 0 {
            refractionDirection = refracted.normalized()
        } else {
            // Total internal reflection at entry is impossible for eta < 1; degrade to straight-through.
            refractionDirection = incident
        }

        let rayBias: Float = 0.001
        let ray = Ray(origin: hit.position - normal * rayBias, direction: refractionDirection)
        let transmitted: Vector3
        let traveled: Float
        if let refractionHit = accelerationStructure.intersect(ray, tMin: rayBias, scratch: &traversalScratch) {
            transmitted = secondarySurfaceRadiance(
                hit: refractionHit,
                viewDirection: -refractionDirection,
                snapshot: snapshot,
                accelerationStructure: accelerationStructure,
                textureSampler: textureSampler,
                sampleIndex: sampleIndex,
                pixelIndex: pixelIndex &* 97 &+ 41,
                traversalScratch: &traversalScratch
            )
            traveled = refractionHit.distance
        } else {
            transmitted = backgroundColor(direction: refractionDirection, environment: snapshot.environment)
            traveled = max(material.thickness, 0)
        }

        let attenuation = beerLambertTransmittance(
            color: material.attenuationColor,
            distance: material.attenuationDistance,
            traveled: traveled
        )
        return componentMultiply(componentMultiply(transmitted, attenuation), transmitWeight)
    }

    /// Snell refraction (GLSL convention). `incident` points toward the surface; returns `nil` on
    /// total internal reflection.
    private func refract(_ incident: Vector3, normal: Vector3, eta: Float) -> Vector3? {
        let i = incident.normalized()
        let nDotI = Vector3.dot(normal, i)
        let k = 1 - eta * eta * (1 - nDotI * nDotI)
        if k < 0 { return nil }
        return i * eta - normal * (eta * nDotI + sqrt(k))
    }

    /// Per-channel Beer-Lambert transmittance: at `traveled == distance` the result equals
    /// `attenuationColor`. An infinite or zero distance means no volume absorption.
    private func beerLambertTransmittance(color: Vector3, distance: Float, traveled: Float) -> Vector3 {
        guard distance.isFinite, distance > 0, traveled > 0 else { return Vector3(1, 1, 1) }
        let exponent = traveled / distance
        let c = clampedNonNegative(color)
        return Vector3(
            pow(max(c.x, 0.00001), exponent),
            pow(max(c.y, 0.00001), exponent),
            pow(max(c.z, 0.00001), exponent)
        )
    }

    private func secondarySurfaceRadiance(
        hit: RenderRayHit,
        viewDirection: Vector3,
        snapshot: SceneRenderSnapshot,
        accelerationStructure: RenderAccelerationStructure,
        textureSampler: CPUTextureSampler,
        sampleIndex: Int,
        pixelIndex: Int,
        traversalScratch: inout RenderAccelerationTraversalScratch
    ) -> Vector3 {
        let material = materialProperties(for: hit, textureSampler: textureSampler)
        if material.isEmissive || !material.lightingEnabled {
            return material.baseColor
        }

        var color = componentMultiply(material.baseColor, clampedNonNegative(snapshot.ambientLight)) * material.ambientOcclusion
        color = color + directLighting(
            hit: hit,
            material: material,
            viewDirection: viewDirection,
            includeSpecular: false,
            snapshot: snapshot,
            accelerationStructure: accelerationStructure,
            textureSampler: textureSampler,
            sampleIndex: sampleIndex,
            pixelIndex: pixelIndex,
            traversalScratch: &traversalScratch
        )
        return color
    }

    /// Returns the preview reflected-ray direction for the current progressive sample.
    ///
    /// Sample zero stays perfectly sharp for deterministic first-hit previews; later samples jitter
    /// rough surfaces inside a small cone around the mirror direction while staying above the surface.
    static func sampledReflectionDirection(
        mirrorDirection: Vector3,
        normal: Vector3,
        roughness: Float,
        sampleIndex: Int,
        pixelIndex: Int
    ) -> Vector3 {
        let mirror = mirrorDirection.normalized()
        guard mirror.length() > 0 else { return .zero }

        let resolvedRoughness = max(SurfaceProperties.minimumRoughness, min(1, roughness))
        guard sampleIndex > 0, resolvedRoughness > SurfaceProperties.minimumRoughness + 0.0001 else {
            return mirror
        }

        let tangent = perpendicularDirection(to: mirror)
        let bitangent = Vector3.cross(mirror, tangent).normalized()
        guard tangent.length() > 0, bitangent.length() > 0 else { return mirror }

        let rotation = hash2Value(pixelIndex &* 3_742_761 &+ sampleIndex &* 668_265_263)
        let u = fractValue(haltonValue(sampleIndex + 1, base: 11) + rotation.x)
        let v = fractValue(haltonValue(sampleIndex + 1, base: 13) + rotation.y)
        let radius = sqrt(u) * resolvedRoughness * resolvedRoughness
        let angle = 2 * Float.pi * v
        let candidate = (mirror + tangent * (cos(angle) * radius) + bitangent * (sin(angle) * radius)).normalized()
        guard candidate.length() > 0 else { return mirror }

        let resolvedNormal = normal.normalized()
        if resolvedNormal.length() > 0, Vector3.dot(candidate, resolvedNormal) <= 0.0001 {
            return mirror
        }
        return candidate
    }

    private func directSpecular(
        material: PreviewMaterialProperties,
        normal: Vector3,
        lightDirection: Vector3,
        viewDirection: Vector3,
        nDotL: Float,
        nDotV: Float,
        radiance: Vector3
    ) -> Vector3 {
        let halfVector = (lightDirection + viewDirection).normalized()
        guard halfVector.length() > 0 else { return .zero }

        let roughness = max(SurfaceProperties.minimumRoughness, min(1, material.roughness))
        let nDotH = max(Vector3.dot(normal, halfVector), 0)
        let hDotV = max(Vector3.dot(halfVector, viewDirection), 0)
        let distribution: Float
        if material.anisotropy > 0 {
            let frame = anisotropyFrame(for: material, normal: normal)
            distribution = distributionGGXAnisotropic(
                normal: normal,
                halfVector: halfVector,
                tangent: frame.tangent,
                bitangent: frame.bitangent,
                roughness: roughness,
                anisotropy: material.anisotropy
            )
        } else {
            distribution = distributionGGX(nDotH: nDotH, roughness: roughness)
        }
        let geometry = geometrySmith(nDotV: nDotV, nDotL: nDotL, roughness: roughness)
        let fresnel = fresnelSchlick(cosTheta: hDotV, f0: f0(for: material))
        let denominator = max(4 * nDotV * nDotL, 0.0001)
        return componentMultiply(fresnel * (distribution * geometry / denominator), radiance) * nDotL
    }

    private func directSheen(
        material: PreviewMaterialProperties,
        lightDirection: Vector3,
        viewDirection: Vector3,
        nDotL: Float,
        radiance: Vector3
    ) -> Vector3 {
        let halfVector = (lightDirection + viewDirection).normalized()
        guard halfVector.length() > 0 else { return .zero }
        let hDotV = max(Vector3.dot(halfVector, viewDirection), 0)
        let resolvedRoughness = min(max(material.sheenRoughness, 0), 1)
        let exponent: Float = 5 * (1 - resolvedRoughness) + 2 * resolvedRoughness
        let glancing = pow(max(1 - hDotV, 0), exponent)
        let sheenBRDF = material.sheenTint
            * min(max(material.sheen, 0), 1)
            * glancing
            * (1 - material.metallic)
        return componentMultiply(sheenBRDF, radiance) * nDotL
    }

    private func directClearcoatSpecular(
        material: PreviewMaterialProperties,
        normal: Vector3,
        lightDirection: Vector3,
        viewDirection: Vector3,
        nDotL: Float,
        nDotV: Float,
        radiance: Vector3
    ) -> Vector3 {
        let halfVector = (lightDirection + viewDirection).normalized()
        guard halfVector.length() > 0 else { return .zero }

        let roughness = max(SurfaceProperties.minimumRoughness, min(1, material.clearcoatRoughness))
        let nDotH = max(Vector3.dot(normal, halfVector), 0)
        let hDotV = max(Vector3.dot(halfVector, viewDirection), 0)
        let distribution = distributionGGX(nDotH: nDotH, roughness: roughness)
        let geometry = geometrySmith(nDotV: nDotV, nDotL: nDotL, roughness: roughness)
        let fresnel = fresnelSchlick(cosTheta: hDotV, f0: Vector3(0.04, 0.04, 0.04))
        let denominator = max(4 * nDotV * nDotL, 0.0001)
        return componentMultiply(fresnel * (distribution * geometry / denominator), radiance)
            * nDotL
            * material.clearcoat
    }

    private func distributionGGX(nDotH: Float, roughness: Float) -> Float {
        let alpha = roughness * roughness
        let alphaSquared = alpha * alpha
        let denominator = nDotH * nDotH * (alphaSquared - 1) + 1
        return alphaSquared / max(Float.pi * denominator * denominator, 0.0001)
    }

    private func distributionGGXAnisotropic(
        normal: Vector3,
        halfVector: Vector3,
        tangent: Vector3,
        bitangent: Vector3,
        roughness: Float,
        anisotropy: Float
    ) -> Float {
        let alpha = max(SurfaceProperties.minimumRoughness, min(1, roughness * roughness))
        let aspect = sqrt(max(0.1, 1 - 0.9 * min(max(anisotropy, 0), 1)))
        let alphaX = max(alpha / aspect, 0.001)
        let alphaY = max(alpha * aspect, 0.001)
        let tDotH = Vector3.dot(tangent, halfVector)
        let bDotH = Vector3.dot(bitangent, halfVector)
        let nDotH = max(Vector3.dot(normal, halfVector), 0)
        let denominator = (tDotH * tDotH) / (alphaX * alphaX)
            + (bDotH * bDotH) / (alphaY * alphaY)
            + nDotH * nDotH
        return 1 / max(Float.pi * alphaX * alphaY * denominator * denominator, 0.0001)
    }

    private func anisotropyFrame(for material: PreviewMaterialProperties, normal: Vector3) -> (tangent: Vector3, bitangent: Vector3) {
        var tangent = material.tangent.normalized()
        var bitangent = material.bitangent.normalized()
        if tangent.length() <= 0.000001 || bitangent.length() <= 0.000001 {
            tangent = perpendicular(to: normal)
            bitangent = Vector3.cross(normal, tangent).normalized()
        }
        let rotation = material.anisotropyRotation
        let rotatedTangent = (tangent * cos(rotation) + bitangent * sin(rotation)).normalized()
        let rotatedBitangent = (tangent * -sin(rotation) + bitangent * cos(rotation)).normalized()
        return (rotatedTangent, rotatedBitangent)
    }

    private func geometrySmith(nDotV: Float, nDotL: Float, roughness: Float) -> Float {
        geometrySchlickGGX(nDotV: nDotV, roughness: roughness)
            * geometrySchlickGGX(nDotV: nDotL, roughness: roughness)
    }

    private func geometrySchlickGGX(nDotV: Float, roughness: Float) -> Float {
        let r = roughness + 1
        let k = (r * r) / 8
        return nDotV / max(nDotV * (1 - k) + k, 0.0001)
    }

    private func fresnelSchlick(cosTheta: Float, f0: Vector3) -> Vector3 {
        let factor = pow(max(1 - cosTheta, 0), 5)
        return f0 + (Vector3(1, 1, 1) - f0) * factor
    }

    private func reflect(_ direction: Vector3, around normal: Vector3) -> Vector3 {
        direction - normal * (2 * Vector3.dot(direction, normal))
    }

    private func maxComponent(_ vector: Vector3) -> Float {
        max(vector.x, max(vector.y, vector.z))
    }

    private func f0(for material: PreviewMaterialProperties) -> Vector3 {
        let dielectric = Vector3(0.08, 0.08, 0.08) * material.specularStrength
        return mix(dielectric, material.baseColor, material.metallic)
    }

    private func lightSample(
        for light: RenderLight,
        from hit: RenderRayHit,
        sampleIndex: Int,
        pixelIndex: Int
    ) -> (direction: Vector3, attenuation: Float, maxDistance: Float?)? {
        switch light.type {
        case .directional:
            let lightDirection = sampledDirectionalLightDirection(
                baseDirection: (-light.direction).normalized(),
                sampleIndex: sampleIndex,
                pixelIndex: pixelIndex
            )
            return (direction: lightDirection, attenuation: 1, maxDistance: nil)

        case .point, .spot:
            let centerToLight = light.position - hit.position
            let centerDistance = centerToLight.length()
            guard centerDistance > 0.0001 else { return nil }

            let centerDirection = centerToLight / centerDistance
            let sampledPosition = sampledLocalLightPosition(
                lightPosition: light.position,
                directionToLight: centerDirection,
                sourceRadius: light.sourceRadius,
                sampleIndex: sampleIndex,
                pixelIndex: pixelIndex
            )
            let toLight = sampledPosition - hit.position
            let distance = toLight.length()
            guard distance > 0.0001 else { return nil }

            let lightDirection = toLight / distance
            let range = max(light.range, 0.0001)
            let normalizedDistance = min(max(distance / range, 0), 1)
            var attenuation = (1 - normalizedDistance) * (1 - normalizedDistance)

            if light.type == .spot {
                let spotAxis = light.direction.normalized()
                let outerConeAngle = max(light.outerConeAngle, 0)
                let innerConeAngle = min(max(light.innerConeAngle, 0), outerConeAngle)
                let cosAngle = Vector3.dot(spotAxis, -lightDirection)
                attenuation *= smoothstep(
                    edge0: cos(outerConeAngle),
                    edge1: cos(innerConeAngle),
                    value: cosAngle
                )
            }

            guard attenuation > 0 else { return nil }
            return (direction: lightDirection, attenuation: attenuation, maxDistance: max(distance - 0.001, 0.0001))

        case .ambient:
            return nil
        }
    }

    private func cosineWeightedHemisphereDirection(
        normal: Vector3,
        sampleIndex: Int,
        pixelIndex: Int
    ) -> Vector3 {
        let normalizedNormal = normal.normalized()
        guard normalizedNormal.length() > 0 else {
            return Vector3(0, 1, 0)
        }

        let tangent = perpendicular(to: normalizedNormal)
        let bitangent = Vector3.cross(normalizedNormal, tangent).normalized()
        let rotation = hash2(pixelIndex &* 1_664_525 &+ sampleIndex &* 1_013_904_223)
        let u = fract(halton(sampleIndex + 1, base: 5) + rotation.x)
        let v = fract(halton(sampleIndex + 1, base: 7) + rotation.y)
        let radius = sqrt(u)
        let angle = 2 * Float.pi * v
        let localX = cos(angle) * radius
        let localZ = sin(angle) * radius
        let localY = sqrt(max(0, 1 - u))
        return (tangent * localX + normalizedNormal * localY + bitangent * localZ).normalized()
    }

    private func sampledLocalLightPosition(
        lightPosition: Vector3,
        directionToLight: Vector3,
        sourceRadius: Float,
        sampleIndex: Int,
        pixelIndex: Int
    ) -> Vector3 {
        guard sampleIndex > 0, sourceRadius > 0 else { return lightPosition }

        let diskNormal = directionToLight.normalized()
        let tangent = perpendicular(to: diskNormal)
        let bitangent = Vector3.cross(diskNormal, tangent).normalized()
        let rotation = hash2(pixelIndex &* 2_246_822_519 &+ sampleIndex &* 3_266_489_917)
        let u = fract(halton(sampleIndex, base: 5) + rotation.x)
        let v = fract(halton(sampleIndex, base: 7) + rotation.y)
        let diskRadius = sqrt(u) * sourceRadius
        let angle = 2 * Float.pi * v
        let offset = tangent * (cos(angle) * diskRadius) + bitangent * (sin(angle) * diskRadius)
        return lightPosition + offset
    }

    private func sampledDirectionalLightDirection(
        baseDirection: Vector3,
        sampleIndex: Int,
        pixelIndex: Int
    ) -> Vector3 {
        guard sampleIndex > 0, directionalLightAngularRadiusRadians > 0 else {
            return baseDirection
        }

        let tangent = perpendicular(to: baseDirection)
        let bitangent = Vector3.cross(baseDirection, tangent).normalized()
        let rotation = hash2(pixelIndex)
        let u = fract(halton(sampleIndex, base: 2) + rotation.x)
        let v = fract(halton(sampleIndex, base: 3) + rotation.y)
        let diskRadius = sqrt(u) * tan(directionalLightAngularRadiusRadians)
        let angle = 2 * Float.pi * v
        let offset = tangent * (cos(angle) * diskRadius) + bitangent * (sin(angle) * diskRadius)
        return (baseDirection + offset).normalized()
    }

    private func perpendicular(to direction: Vector3) -> Vector3 {
        Self.perpendicularDirection(to: direction)
    }

    private static func perpendicularDirection(to direction: Vector3) -> Vector3 {
        let reference = abs(direction.y) < 0.9 ? Vector3(0, 1, 0) : Vector3(1, 0, 0)
        return Vector3.cross(reference, direction).normalized()
    }

    private func hash2(_ value: Int) -> Vector2 {
        Self.hash2Value(value)
    }

    private static func hash2Value(_ value: Int) -> Vector2 {
        let seed = UInt32(truncatingIfNeeded: value)
        return Vector2(
            hashUnitValue(seed &* 747_796_405 &+ 2_891_336_453),
            hashUnitValue(seed &* 277_803_737 &+ 1_013_904_223)
        )
    }

    private static func hashUnitValue(_ value: UInt32) -> Float {
        var state = value
        state = ((state >> ((state >> 28) &+ 4)) ^ state) &* 277_803_737
        state = (state >> 22) ^ state
        return Float(state) / Float(UInt32.max)
    }

    private func fract(_ value: Float) -> Float {
        Self.fractValue(value)
    }

    private static func fractValue(_ value: Float) -> Float {
        value - floor(value)
    }

    private static func haltonValue(_ index: Int, base: Int) -> Float {
        var result: Float = 0
        var fraction = 1 / Float(base)
        var value = index
        while value > 0 {
            result += Float(value % base) * fraction
            value /= base
            fraction /= Float(base)
        }
        return result
    }

    private func directLightVisibility(
        from hit: RenderRayHit,
        toward lightDirection: Vector3,
        light: RenderLight,
        maxDistance: Float?,
        accelerationStructure: RenderAccelerationStructure,
        traversalScratch: inout RenderAccelerationTraversalScratch
    ) -> Float {
        guard light.castsShadows else { return 1 }

        let shadowBias: Float = 0.001
        let ray = Ray(origin: hit.position + lightDirection * shadowBias, direction: lightDirection)
        let tMax = maxDistance ?? .greatestFiniteMagnitude
        return accelerationStructure.intersect(ray, tMin: shadowBias, tMax: tMax, scratch: &traversalScratch) == nil ? 1 : 0
    }

    private func materialProperties(for hit: RenderRayHit, textureSampler: CPUTextureSampler) -> PreviewMaterialProperties {
        let normal = materialNormal(for: hit, textureSampler: textureSampler)
        return materialProperties(
            for: hit.material,
            uv: hit.uv,
            normal: normal,
            tangent: hit.tangent,
            bitangent: hit.bitangent,
            textureSampler: textureSampler
        )
    }

    private func materialProperties(
        for material: RenderMaterialSnapshot,
        uv: Vector2,
        normal: Vector3,
        tangent: Vector3,
        bitangent: Vector3,
        textureSampler: CPUTextureSampler
    ) -> PreviewMaterialProperties {
        switch material {
        case .basic(let material):
            return PreviewMaterialProperties(
                baseColor: material.surface.colorEncoding.decodeToLinear(material.surface.baseColor),
                roughness: material.surface.roughness,
                metallic: material.surface.metallic,
                specularStrength: material.surface.specularStrength,
                clearcoat: material.surface.clearcoat,
                clearcoatRoughness: material.surface.clearcoatRoughness,
                sheen: material.surface.sheen,
                sheenTint: material.surface.colorEncoding.decodeToLinear(material.surface.sheenTint),
                sheenRoughness: material.surface.sheenRoughness,
                anisotropy: material.surface.anisotropy,
                anisotropyRotation: material.surface.anisotropyRotation,
                emission: emissionRadiance(for: material.surface),
                ambientOcclusion: 1,
                normal: normal,
                tangent: tangent,
                bitangent: bitangent,
                lightingEnabled: material.lightingEnabled,
                isEmissive: material.isEmissive,
                transmission: material.surface.transmission,
                ior: material.surface.ior,
                thickness: material.surface.thickness,
                attenuationColor: material.surface.colorEncoding.decodeToLinear(material.surface.attenuationColor),
                attenuationDistance: material.surface.attenuationDistance,
                subsurface: material.surface.subsurface,
                subsurfaceColor: material.surface.colorEncoding.decodeToLinear(material.surface.subsurfaceColor),
                subsurfaceRadius: material.surface.subsurfaceRadius
            )
        case .grid(let material):
            return PreviewMaterialProperties(
                baseColor: material.surface.colorEncoding.decodeToLinear(material.surface.baseColor),
                roughness: material.surface.roughness,
                metallic: material.surface.metallic,
                specularStrength: material.surface.specularStrength,
                clearcoat: material.surface.clearcoat,
                clearcoatRoughness: material.surface.clearcoatRoughness,
                sheen: material.surface.sheen,
                sheenTint: material.surface.colorEncoding.decodeToLinear(material.surface.sheenTint),
                sheenRoughness: material.surface.sheenRoughness,
                anisotropy: material.surface.anisotropy,
                anisotropyRotation: material.surface.anisotropyRotation,
                emission: emissionRadiance(for: material.surface),
                ambientOcclusion: 1,
                normal: normal,
                tangent: tangent,
                bitangent: bitangent,
                lightingEnabled: material.lightingEnabled,
                isEmissive: false,
                transmission: material.surface.transmission,
                ior: material.surface.ior,
                thickness: material.surface.thickness,
                attenuationColor: material.surface.colorEncoding.decodeToLinear(material.surface.attenuationColor),
                attenuationDistance: material.surface.attenuationDistance,
                subsurface: material.surface.subsurface,
                subsurfaceColor: material.surface.colorEncoding.decodeToLinear(material.surface.subsurfaceColor),
                subsurfaceRadius: material.surface.subsurfaceRadius
            )
        case .texture(let material):
            let baseColor = textureBaseColor(material: material, uv: uv, textureSampler: textureSampler)
            let materialMaps = sampledMaterialMaps(material: material, uv: uv, textureSampler: textureSampler)
            return PreviewMaterialProperties(
                baseColor: baseColor,
                roughness: materialMaps.roughness,
                metallic: materialMaps.metallic,
                specularStrength: materialMaps.specularStrength,
                clearcoat: material.surface.clearcoat,
                clearcoatRoughness: material.surface.clearcoatRoughness,
                sheen: material.surface.sheen,
                sheenTint: material.surface.colorEncoding.decodeToLinear(material.surface.sheenTint),
                sheenRoughness: material.surface.sheenRoughness,
                anisotropy: material.surface.anisotropy,
                anisotropyRotation: material.surface.anisotropyRotation,
                emission: emissionRadiance(for: material, uv: uv, textureSampler: textureSampler),
                ambientOcclusion: materialMaps.ambientOcclusion,
                normal: normal,
                tangent: tangent,
                bitangent: bitangent,
                lightingEnabled: material.lightingEnabled,
                isEmissive: false,
                transmission: material.surface.transmission,
                ior: material.surface.ior,
                thickness: material.surface.thickness,
                attenuationColor: material.surface.colorEncoding.decodeToLinear(material.surface.attenuationColor),
                attenuationDistance: material.surface.attenuationDistance,
                subsurface: material.surface.subsurface,
                subsurfaceColor: material.surface.colorEncoding.decodeToLinear(material.surface.subsurfaceColor),
                subsurfaceRadius: material.surface.subsurfaceRadius
            )
        case .fallback:
            return PreviewMaterialProperties(
                baseColor: Vector3(0.78, 0.80, 0.84),
                roughness: 0.5,
                metallic: 0,
                specularStrength: 0.5,
                clearcoat: 0,
                clearcoatRoughness: 0.1,
                sheen: 0,
                sheenTint: Vector3(1, 1, 1),
                sheenRoughness: 0.5,
                anisotropy: 0,
                anisotropyRotation: 0,
                emission: .zero,
                ambientOcclusion: 1,
                normal: normal,
                tangent: tangent,
                bitangent: bitangent,
                lightingEnabled: true,
                isEmissive: false,
                transmission: 0,
                ior: 1.5,
                thickness: 0,
                attenuationColor: Vector3(1, 1, 1),
                attenuationDistance: .infinity,
                subsurface: 0,
                subsurfaceColor: Vector3(0.78, 0.80, 0.84),
                subsurfaceRadius: 0
            )
        }
    }

    private func emissionRadiance(for surface: SurfaceProperties) -> Vector3 {
        surface.colorEncoding.decodeToLinear(surface.emissionColor) * surface.emissionStrength
    }

    private func emissionRadiance(
        for material: RenderTextureMaterialSnapshot,
        uv: Vector2,
        textureSampler: CPUTextureSampler
    ) -> Vector3 {
        var radiance = emissionRadiance(for: material.surface)
        if let emissionTexture = material.emissionTexture,
           let sample = textureSampler.sample(reference: emissionTexture, uv: uv) {
            radiance = Vector3(
                radiance.x * max(0, sample.x),
                radiance.y * max(0, sample.y),
                radiance.z * max(0, sample.z)
            )
        }
        return radiance
    }

    private func materialNormal(for hit: RenderRayHit, textureSampler: CPUTextureSampler) -> Vector3 {
        let surfaceNormal = hit.normal.normalized()
        guard case .texture(let material) = hit.material else { return surfaceNormal }

        if let normalTexture = material.normalTexture,
           let sample = textureSampler.sample(reference: normalTexture, uv: hit.uv) {
            let tangentNormal = Vector3(sample.x * 2 - 1, sample.y * 2 - 1, sample.z * 2 - 1).normalized()
            return mappedNormal(tangentNormal: tangentNormal, hit: hit, surfaceNormal: surfaceNormal)
        }

        if let displacementTexture = material.displacementTexture,
           material.textureFactors.displacementScale > 0,
           let tangentNormal = heightBumpTangentNormal(
            texture: displacementTexture,
            scale: material.textureFactors.displacementScale,
            uv: hit.uv,
            textureSampler: textureSampler
           ) {
            return mappedNormal(tangentNormal: tangentNormal, hit: hit, surfaceNormal: surfaceNormal)
        }

        return surfaceNormal
    }

    private func mappedNormal(tangentNormal: Vector3, hit: RenderRayHit, surfaceNormal: Vector3) -> Vector3 {
        guard tangentNormal.length() > 0 else { return surfaceNormal }

        let tangent = hit.tangent.normalized()
        let bitangent = hit.bitangent.normalized()
        guard tangent.length() > 0, bitangent.length() > 0 else { return surfaceNormal }

        let mapped = tangent * tangentNormal.x + bitangent * tangentNormal.y + surfaceNormal * tangentNormal.z
        let mappedLength = mapped.length()
        return mappedLength > 0.000001 ? mapped / mappedLength : surfaceNormal
    }

    private func heightBumpTangentNormal(
        texture: TextureReference,
        scale: Float,
        uv: Vector2,
        textureSampler: CPUTextureSampler
    ) -> Vector3? {
        guard let dimensions = textureSampler.dimensions(reference: texture),
              dimensions.width > 0, dimensions.height > 0 else { return nil }

        let texel = Vector2(1 / Float(dimensions.width), 1 / Float(dimensions.height))
        let hL = textureSampler.sampleScalar(reference: texture, uv: uv - Vector2(texel.x, 0)) ?? 0
        let hR = textureSampler.sampleScalar(reference: texture, uv: uv + Vector2(texel.x, 0)) ?? 0
        let hD = textureSampler.sampleScalar(reference: texture, uv: uv - Vector2(0, texel.y)) ?? 0
        let hU = textureSampler.sampleScalar(reference: texture, uv: uv + Vector2(0, texel.y)) ?? 0
        let bumpStrength = min(max(scale, 0) * 25, 2.5)
        let tangentNormal = Vector3((hL - hR) * bumpStrength, (hD - hU) * bumpStrength, 1)
        let length = tangentNormal.length()
        return length > 0.000001 ? tangentNormal / length : nil
    }

    private func textureBaseColor(
        material: RenderTextureMaterialSnapshot,
        uv: Vector2,
        textureSampler: CPUTextureSampler
    ) -> Vector3 {
        let tint = material.surface.colorEncoding.decodeToLinear(material.surface.baseColor)
        guard let diffuseTexture = material.diffuseTexture,
              let sample = textureSampler.sampleDiffuse(reference: diffuseTexture, uv: uv) else {
            return tint
        }
        return componentMultiply(tint, sample)
    }

    private func sampledMaterialMaps(
        material: RenderTextureMaterialSnapshot,
        uv: Vector2,
        textureSampler: CPUTextureSampler
    ) -> (roughness: Float, metallic: Float, ambientOcclusion: Float, specularStrength: Float) {
        let factors = material.textureFactors
        var roughness = material.surface.roughness
        var metallic = material.surface.metallic
        var ambientOcclusion: Float = 1
        var specularStrength = material.surface.specularStrength

        if let reference = material.occlusionRoughnessMetallicTexture,
           let orm = textureSampler.sample(reference: reference, uv: uv) {
            ambientOcclusion = (1 + (max(0, min(1, orm.x)) - 1) * factors.ambientOcclusionStrength)
            roughness = max(SurfaceProperties.minimumRoughness, min(1, orm.y * max(0, factors.roughness)))
            metallic = max(0, min(1, orm.z * max(0, factors.metallic)))
        }
        if let reference = material.roughnessTexture,
           let sampled = textureSampler.sampleScalar(reference: reference, uv: uv) {
            roughness = max(SurfaceProperties.minimumRoughness, min(1, sampled * max(0, factors.roughness)))
        }
        if let reference = material.metallicTexture,
           let sampled = textureSampler.sampleScalar(reference: reference, uv: uv) {
            metallic = max(0, min(1, sampled * max(0, factors.metallic)))
        }
        if let reference = material.ambientOcclusionTexture,
           let sampled = textureSampler.sampleScalar(reference: reference, uv: uv) {
            ambientOcclusion = (1 + (max(0, min(1, sampled)) - 1) * factors.ambientOcclusionStrength)
        }
        if let reference = material.specularTexture,
           let sampled = textureSampler.sampleScalar(reference: reference, uv: uv) {
            specularStrength *= max(0, sampled)
        }

        return (roughness, metallic, ambientOcclusion, specularStrength)
    }

    private func backgroundColor(direction: Vector3, environment: SceneEnvironment) -> Vector3 {
        switch environment.background {
        case .rendererDefault:
            return Vector3(0.07, 0.07, 0.09)
        case .color(let color, let encoding):
            return encoding.decodeToLinear(color)
        case .proceduralSky(let sky):
            let zenith = sky.colorEncoding.decodeToLinear(sky.zenithColor)
            let horizon = sky.colorEncoding.decodeToLinear(sky.horizonColor)
            let ground = sky.colorEncoding.decodeToLinear(sky.groundColor)
            if direction.y >= 0 {
                let t = sqrt(min(max(direction.y, 0), 1))
                return mix(horizon, zenith, t)
            } else {
                let t = min(max(-direction.y * 2, 0), 1)
                return mix(horizon, ground, t)
            }
        }
    }

    private func smoothstep(edge0: Float, edge1: Float, value: Float) -> Float {
        guard edge0 != edge1 else {
            return value < edge0 ? 0 : 1
        }
        let t = min(max((value - edge0) / (edge1 - edge0), 0), 1)
        return t * t * (3 - 2 * t)
    }

    private func write(color: Vector3, to pixels: inout [UInt8], x: Int, y: Int, width: Int) {
        let index = (y * width + x) * 4
        pixels[index] = encodeSRGB(color.x)
        pixels[index + 1] = encodeSRGB(color.y)
        pixels[index + 2] = encodeSRGB(color.z)
        pixels[index + 3] = 255
    }

    private func applyViewTransform(
        _ linearColor: Vector3,
        exposure: Float,
        toneMappingMode: RendererToneMappingMode
    ) -> Vector3 {
        let exposureMultiplier = pow(2, min(max(exposure, -10), 10))
        let exposed = clampedNonNegative(linearColor) * exposureMultiplier
        switch toneMappingMode {
        case .none:
            return exposed
        case .reinhard:
            return Vector3(
                exposed.x / (exposed.x + 1),
                exposed.y / (exposed.y + 1),
                exposed.z / (exposed.z + 1)
            )
        case .acesApproximation:
            return acesFittedApproximation(exposed)
        }
    }

    private func acesFittedApproximation(_ color: Vector3) -> Vector3 {
        let a: Float = 2.51
        let b: Float = 0.03
        let c: Float = 2.43
        let d: Float = 0.59
        let e: Float = 0.14
        return Vector3(
            acesChannel(color.x, a: a, b: b, c: c, d: d, e: e),
            acesChannel(color.y, a: a, b: b, c: c, d: d, e: e),
            acesChannel(color.z, a: a, b: b, c: c, d: d, e: e)
        )
    }

    private func acesChannel(_ value: Float, a: Float, b: Float, c: Float, d: Float, e: Float) -> Float {
        let mapped = (value * (a * value + b)) / (value * (c * value + d) + e)
        return min(max(mapped, 0), 1)
    }

    private func encodeSRGB(_ linear: Float) -> UInt8 {
        let clamped = min(max(linear, 0), 1)
        let value: Float
        if clamped <= 0.0031308 {
            value = clamped * 12.92
        } else {
            value = 1.055 * pow(clamped, 1 / 2.4) - 0.055
        }
        return UInt8(min(max((value * 255).rounded(), 0), 255))
    }

    private func mix(_ a: Vector3, _ b: Vector3, _ t: Float) -> Vector3 {
        a * (1 - t) + b * t
    }

    private func componentMultiply(_ lhs: Vector3, _ rhs: Vector3) -> Vector3 {
        Vector3(lhs.x * rhs.x, lhs.y * rhs.y, lhs.z * rhs.z)
    }

    private func clampedNonNegative(_ value: Vector3) -> Vector3 {
        Vector3(max(value.x, 0), max(value.y, 0), max(value.z, 0))
    }
}


private final class TileRenderResultStore: @unchecked Sendable {
    private let lock = NSLock()
    private var storage: [FirstHitPreviewRenderer.TileRenderResult?]

    init(count: Int) {
        self.storage = Array(repeating: nil, count: count)
    }

    func set(_ result: FirstHitPreviewRenderer.TileRenderResult, at index: Int) {
        lock.lock()
        storage[index] = result
        lock.unlock()
    }

    func results() -> [FirstHitPreviewRenderer.TileRenderResult]? {
        lock.lock()
        let snapshot = storage
        lock.unlock()
        guard snapshot.allSatisfy({ $0 != nil }) else { return nil }
        return snapshot.compactMap { $0 }
    }
}

private final class PreviewCancellationFlag: @unchecked Sendable {
    private let lock = NSLock()
    private var value = false

    var isCancelled: Bool {
        lock.lock()
        let result = value
        lock.unlock()
        return result
    }

    func cancel() {
        lock.lock()
        value = true
        lock.unlock()
    }
}

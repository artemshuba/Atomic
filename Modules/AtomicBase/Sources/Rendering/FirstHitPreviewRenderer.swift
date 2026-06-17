import Foundation

/// Minimal CPU first-hit preview used to make `realisticPreview` visibly distinct before the
/// full progressive/path-traced Metal backend exists. It shares the same snapshot/BVH contract.
public struct FirstHitPreviewRenderer: Sendable {
    public var maximumDimension: Int

    public init(maximumDimension: Int = 320) {
        self.maximumDimension = max(32, maximumDimension)
    }

    public func render(snapshot: SceneRenderSnapshot, requestedWidth: Int, requestedHeight: Int) -> RenderedImage {
        render(
            snapshot: snapshot,
            accelerationStructure: RenderAccelerationStructure(snapshot: snapshot),
            requestedWidth: requestedWidth,
            requestedHeight: requestedHeight
        )
    }

    public func render(
        snapshot: SceneRenderSnapshot,
        accelerationStructure: RenderAccelerationStructure,
        requestedWidth: Int,
        requestedHeight: Int
    ) -> RenderedImage {
        let size = renderSize(requestedWidth: requestedWidth, requestedHeight: requestedHeight)
        var pixels = [UInt8](repeating: 255, count: size.width * size.height * 4)

        for y in 0..<size.height {
            for x in 0..<size.width {
                let ray = makeCameraRay(snapshot: snapshot, x: x, y: y, width: size.width, height: size.height)
                let color: Vector3
                if let hit = accelerationStructure.intersect(ray) {
                    color = shade(hit: hit, snapshot: snapshot, accelerationStructure: accelerationStructure)
                } else {
                    color = backgroundColor(direction: ray.direction, environment: snapshot.environment)
                }
                write(color: color, to: &pixels, x: x, y: y, width: size.width)
            }
        }

        return RenderedImage(width: size.width, height: size.height, rgba8Pixels: pixels)
    }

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

    private func makeCameraRay(snapshot: SceneRenderSnapshot, x: Int, y: Int, width: Int, height: Int) -> Ray {
        let camera = snapshot.camera
        let ndcX = ((Float(x) + 0.5) / Float(width)) * 2 - 1
        let ndcY = 1 - ((Float(y) + 0.5) / Float(height)) * 2
        let tanHalfFOV = tan(camera.fieldOfViewYRadians * 0.5)
        let viewX = (ndcX + camera.principalPointOffset.x) * tanHalfFOV * camera.aspectRatio
        let viewY = (ndcY + camera.principalPointOffset.y) * tanHalfFOV
        let direction = (camera.forward + camera.right * viewX + camera.up * viewY).normalized()
        return Ray(origin: camera.position, direction: direction)
    }

    private func shade(
        hit: RenderRayHit,
        snapshot: SceneRenderSnapshot,
        accelerationStructure: RenderAccelerationStructure
    ) -> Vector3 {
        let base = baseColor(for: hit.material)
        let directionalLight = snapshot.lights.first { $0.type == .directional }
        let lightDirection = directionalLight.map { (-$0.direction).normalized() } ?? Vector3(0.4, 0.8, 0.2).normalized()
        let visibility = directLightVisibility(
            from: hit,
            toward: lightDirection,
            light: directionalLight,
            accelerationStructure: accelerationStructure
        )
        let diffuse = max(Vector3.dot(hit.normal, lightDirection), 0) * visibility
        let ambient = max(max(snapshot.ambientLight.x, snapshot.ambientLight.y), snapshot.ambientLight.z)
        let intensity = min(1.25, max(0.25, ambient + diffuse * 0.85))
        return base * intensity
    }

    private func directLightVisibility(
        from hit: RenderRayHit,
        toward lightDirection: Vector3,
        light: RenderLight?,
        accelerationStructure: RenderAccelerationStructure
    ) -> Float {
        guard light?.castsShadows == true else { return 1 }

        let shadowBias: Float = 0.001
        let ray = Ray(origin: hit.position + lightDirection * shadowBias, direction: lightDirection)
        return accelerationStructure.intersect(ray, tMin: shadowBias) == nil ? 1 : 0
    }

    private func baseColor(for material: RenderMaterialSnapshot) -> Vector3 {
        switch material {
        case .basic(let material):
            return material.surface.colorEncoding.decodeToLinear(material.surface.baseColor)
        case .grid(let material):
            return material.surface.colorEncoding.decodeToLinear(material.surface.baseColor)
        case .texture(let material):
            return material.surface.colorEncoding.decodeToLinear(material.surface.baseColor)
        case .fallback:
            return Vector3(0.78, 0.80, 0.84)
        }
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

    private func write(color: Vector3, to pixels: inout [UInt8], x: Int, y: Int, width: Int) {
        let index = (y * width + x) * 4
        pixels[index] = encodeSRGB(color.x)
        pixels[index + 1] = encodeSRGB(color.y)
        pixels[index + 2] = encodeSRGB(color.z)
        pixels[index + 3] = 255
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
}

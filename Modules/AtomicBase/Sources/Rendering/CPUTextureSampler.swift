import CoreGraphics
import Foundation
import ImageIO

struct CPUTextureSampler: Sendable {
    private struct Image: Sendable {
        var width: Int
        var height: Int
        var pixels: [UInt8]
        var colorEncoding: ColorEncoding

        func sample(uv: Vector2) -> Vector3 {
            guard width > 0, height > 0, !pixels.isEmpty else { return Vector3(1, 1, 1) }

            let wrappedU = uv.x - floor(uv.x)
            let wrappedV = uv.y - floor(uv.y)
            let x = min(width - 1, max(0, Int(wrappedU * Float(width))))
            let y = min(height - 1, max(0, Int(wrappedV * Float(height))))
            let index = (y * width + x) * 4
            let color = Vector3(
                Float(pixels[index]) / 255,
                Float(pixels[index + 1]) / 255,
                Float(pixels[index + 2]) / 255
            )
            return colorEncoding.decodeToLinear(color)
        }
    }

    private let images: [TextureReference: Image]

    init(snapshot: SceneRenderSnapshot) {
        var images: [TextureReference: Image] = [:]
        for item in snapshot.items {
            guard case .texture(let material) = item.material else { continue }
            for reference in Self.textureReferences(from: material) where images[reference] == nil {
                guard let image = Self.loadImage(reference: reference) else { continue }
                images[reference] = image
            }
        }
        self.images = images
    }

    func sample(reference: TextureReference, uv: Vector2) -> Vector3? {
        images[reference]?.sample(uv: uv)
    }

    func sampleDiffuse(reference: TextureReference, uv: Vector2) -> Vector3? {
        sample(reference: reference, uv: uv)
    }

    func sampleScalar(reference: TextureReference, uv: Vector2, channel: Int = 0) -> Float? {
        guard let color = sample(reference: reference, uv: uv) else { return nil }
        switch channel {
        case 1: return color.y
        case 2: return color.z
        default: return color.x
        }
    }

    func dimensions(reference: TextureReference) -> (width: Int, height: Int)? {
        guard let image = images[reference] else { return nil }
        return (image.width, image.height)
    }

    private static func textureReferences(from material: RenderTextureMaterialSnapshot) -> [TextureReference] {
        [
            material.diffuseTexture,
            material.specularTexture,
            material.normalTexture,
            material.roughnessTexture,
            material.metallicTexture,
            material.ambientOcclusionTexture,
            material.occlusionRoughnessMetallicTexture,
            material.displacementTexture
        ].compactMap { $0 }
    }

    private static func loadImage(reference: TextureReference) -> Image? {
        guard let source = CGImageSourceCreateWithURL(reference.url as CFURL, nil),
              let cgImage = CGImageSourceCreateImageAtIndex(source, 0, nil),
              cgImage.width > 0, cgImage.height > 0,
              let colorSpace = CGColorSpace(name: CGColorSpace.sRGB) else {
            return nil
        }

        let width = cgImage.width
        let height = cgImage.height
        let bytesPerRow = width * 4
        var pixels = [UInt8](repeating: 0, count: width * height * 4)
        let bitmapInfo = CGImageAlphaInfo.premultipliedLast.rawValue
            | CGImageByteOrderInfo.order32Big.rawValue

        let drew = pixels.withUnsafeMutableBytes { rawBuffer -> Bool in
            guard let context = CGContext(
                data: rawBuffer.baseAddress,
                width: width,
                height: height,
                bitsPerComponent: 8,
                bytesPerRow: bytesPerRow,
                space: colorSpace,
                bitmapInfo: bitmapInfo
            ) else {
                return false
            }
            context.draw(cgImage, in: CGRect(x: 0, y: 0, width: width, height: height))
            return true
        }
        guard drew else { return nil }

        return Image(width: width, height: height, pixels: pixels, colorEncoding: reference.colorEncoding)
    }
}

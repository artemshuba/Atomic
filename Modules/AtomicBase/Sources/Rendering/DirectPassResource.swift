/// What a host pass reads or writes: the stock picture, the frame's output, or a version of a texture of
/// the graph (``DirectPassTexture/version(_:)``).
public struct DirectPassResource: Hashable, Sendable, CustomStringConvertible {
    enum Content: Hashable {
        case sceneColor
        case output
        case texture(DirectPassTexture, version: Int)
    }

    /// The picture the stock passes drew: opaque and transparent items over the background, exposed and
    /// tone mapped, one sample per pixel, at the size and in the format of the output. Read only.
    public static let sceneColor = DirectPassResource(content: .sceneColor)
    /// What the view shows or the still returns. One pass writes it; when none does, the stock picture is
    /// drawn into it. Write only.
    public static let output = DirectPassResource(content: .output)

    let content: Content

    /// How reports name it.
    public var description: String {
        switch content {
        case .sceneColor: "scene color"
        case .output: "output"
        case .texture(let texture, let version): "\(texture.name) version \(version)"
        }
    }
}

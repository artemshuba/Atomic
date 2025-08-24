/// Abstract texture interface
public protocol Texture: Sendable {
    var width: Int { get }
    var height: Int { get }
    var isLoaded: Bool { get }
}

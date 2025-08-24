
/// Shader types supported by the graphics device
public enum ShaderType: Sendable {
    case vertex
    case fragment
    case compute
}

/// Abstract shader interface
public protocol Shader {
    var type: ShaderType { get }
    var isCompiled: Bool { get }
    
    func bind()
    func setUniform(_ name: String, value: Any)
}

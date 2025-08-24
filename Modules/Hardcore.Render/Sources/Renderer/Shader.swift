
/// Shader types supported by the graphics device
enum ShaderType {
    case vertex
    case fragment
    case compute
}

/// Abstract shader interface
protocol Shader {
    var type: ShaderType { get }
    var isCompiled: Bool { get }
    
    func bind()
    func setUniform(_ name: String, value: Any)
}

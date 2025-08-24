/// Abstract shader interface
protocol Shader {
    var type: ShaderType { get }
    var isCompiled: Bool { get }
    
    func bind()
    func setUniform(_ name: String, value: Any)
}
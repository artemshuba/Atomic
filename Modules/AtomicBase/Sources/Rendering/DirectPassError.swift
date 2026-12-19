/// Why a ``DirectPassGraph`` cannot run, with the pass and the resource at fault. Names are those the host gave.
public enum DirectPassError: Error, Hashable, Sendable {
    /// The pass reads what no pass writes.
    case missingProducer(pass: String, resource: String)
    /// More than one pass writes the resource. The stock passes are the producer of the scene colour.
    case severalProducers(resource: String, passes: [String])
    /// The passes wait for each other's results, or one for its own.
    case cycle(passes: [String])
    /// The pass names a texture that was not made by this graph.
    case foreignTexture(pass: String, resource: String)
    /// The pass reads the output, which can only be written.
    case outputIsWriteOnly(pass: String)
    /// The pass writes nothing.
    case writesNothing(pass: String)
    /// The pass writes textures of unequal scale. One pass draws into targets of one size.
    case unequalTargetSizes(pass: String)
    /// The pass writes more than ``DirectPassGraph/maximumTargetCount`` textures.
    case tooManyTargets(pass: String)
    /// The texture's scale is not above 0 and at most 1.
    case invalidScale(texture: String)
    /// While it was encoded, the pass asked for a resource it does not declare as read.
    case undeclaredRead(pass: String, resource: String)
}

extension DirectPassError: CustomStringConvertible {
    public var description: String {
        switch self {
        case .missingProducer(let pass, let resource):
            "Pass '\(pass)' reads \(resource), which no pass writes."
        case .severalProducers(let resource, let passes):
            "Several passes write \(resource): \(passes.joined(separator: ", "))."
        case .cycle(let passes):
            "The passes wait for each other: \(passes.joined(separator: ", "))."
        case .foreignTexture(let pass, let resource):
            "Pass '\(pass)' names \(resource), a texture of another graph."
        case .outputIsWriteOnly(let pass):
            "Pass '\(pass)' reads the output, which can only be written."
        case .writesNothing(let pass):
            "Pass '\(pass)' writes nothing."
        case .unequalTargetSizes(let pass):
            "Pass '\(pass)' writes targets of unequal sizes."
        case .tooManyTargets(let pass):
            "Pass '\(pass)' writes more than \(DirectPassGraph.maximumTargetCount) targets."
        case .invalidScale(let texture):
            "Texture '\(texture)' needs a scale above 0 and at most 1."
        case .undeclaredRead(let pass, let resource):
            "Pass '\(pass)' asked for \(resource) without declaring that it reads it."
        }
    }
}

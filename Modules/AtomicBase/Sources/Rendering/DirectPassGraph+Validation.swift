extension DirectPassGraph {
    /// Finds the first fault of the graph, pass by pass, before it is handed to the compiler.
    ///
    /// The compiler orders whatever it is given: it does not mind a read nobody wrote, and cannot tell a
    /// handle of another graph.
    func validate() throws(DirectPassError) {
        for declaration in textures.values.sorted(by: { $0.texture.id < $1.texture.id })
        where !(declaration.scale > 0 && declaration.scale <= 1) {
            throw .invalidScale(texture: declaration.texture.name)
        }
        for pass in passes { try validateDeclarations(of: pass) }

        let producers = try makeProducers()
        for pass in passes {
            for resource in pass.reads where resource != .sceneColor && producers[resource] == nil {
                throw .missingProducer(pass: pass.name, resource: "\(resource)")
            }
        }
        try validateOrder(producers: producers)
    }

    /// Checks what can be told from one pass alone.
    private func validateDeclarations(of pass: DirectFramePass) throws(DirectPassError) {
        for resource in pass.reads + pass.writes where scale(of: resource) == nil {
            throw .foreignTexture(pass: pass.name, resource: "\(resource)")
        }
        guard !pass.reads.contains(.output) else { throw .outputIsWriteOnly(pass: pass.name) }
        guard !pass.writes.isEmpty else { throw .writesNothing(pass: pass.name) }
        guard pass.writes.count <= Self.maximumTargetCount else { throw .tooManyTargets(pass: pass.name) }
        guard Set(pass.writes.map { scale(of: $0) }).count == 1 else { throw .unequalTargetSizes(pass: pass.name) }
    }

    /// The index of the pass that writes each resource.
    private func makeProducers() throws(DirectPassError) -> [DirectPassResource: Int] {
        var producers: [DirectPassResource: Int] = [:]
        for (index, pass) in passes.enumerated() {
            for resource in pass.writes {
                if resource == .sceneColor {
                    throw .severalProducers(resource: "\(resource)", passes: [DirectPassOrder.stockPassName, pass.name])
                }
                if let other = producers.updateValue(index, forKey: resource) {
                    throw .severalProducers(resource: "\(resource)", passes: [passes[other].name, pass.name])
                }
            }
        }
        return producers
    }

    /// Takes away the passes whose inputs are all made, until none is left or the rest wait for each other.
    private func validateOrder(producers: [DirectPassResource: Int]) throws(DirectPassError) {
        var waiting = Set(passes.indices)
        while true {
            let ready = waiting.filter { index in
                passes[index].reads.allSatisfy { resource in
                    guard let producer = producers[resource] else { return true }
                    return !waiting.contains(producer)
                }
            }
            guard !ready.isEmpty else { break }
            waiting.subtract(ready)
        }
        guard !waiting.isEmpty else { return }

        // What only waits for the cycle is no part of it: take away the passes nobody left reads.
        while true {
            let read = Set(waiting.flatMap { passes[$0].reads }.compactMap { producers[$0] })
            let bystanders = waiting.subtracting(read)
            guard !bystanders.isEmpty else { break }
            waiting.subtract(bystanders)
        }
        throw .cycle(passes: waiting.sorted().map { passes[$0].name })
    }
}

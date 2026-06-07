//
//  Scene.swift
//  AtomicFoundation
//
//  Created by Artem Shuba on 31/08/2025.
//

import Foundation

@MainActor
public class Scene {
    public var root: Node
    public var activeCamera: Node?
    public var environment: SceneEnvironment
    
    public init(
        root: Node = Node(name: "Root"),
        environment: SceneEnvironment = SceneEnvironment()
    ) {
        self.root = root
        self.environment = environment
    }
    
    func update(_ deltaTime: Float) {
        root.update(deltaTime: deltaTime)
    }
}

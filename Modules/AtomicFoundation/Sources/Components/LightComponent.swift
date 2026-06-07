//
//  LightComponent.swift
//  AtomicFoundation
//
//  Created by Artem Shuba on 27/11/2025.
//

import Foundation

public enum LightType: Equatable, Sendable {
    case point
    case directional
    case ambient
}

public class LightComponent: Component {
    public weak var node: Node?
    public var type: LightType
    public var color: Vector3
    public var intensity: Float
    public var range: Float
    
    public init(type: LightType = .point, color: Vector3 = Vector3(1, 1, 1), intensity: Float = 1.0, range: Float = 10.0) {
        self.type = type
        self.color = color
        self.intensity = intensity
        self.range = range
    }
}

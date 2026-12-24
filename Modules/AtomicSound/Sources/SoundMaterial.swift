/// What an occluder is made of. It decides how much sound passes through.
public enum SoundMaterial: Sendable, CaseIterable {
    case brick
    case cardboard
    case concrete
    case drywall
    case glass
    case wood

    /// What passes through a usual thickness. Rough values: walls of one material differ by several decibels.
    var transmission: SoundLoss {
        switch self {
        case .brick: SoundLoss(lowDecibels: 40, highDecibels: 60)
        case .cardboard: SoundLoss(lowDecibels: 3, highDecibels: 12)
        case .concrete: SoundLoss(lowDecibels: 45, highDecibels: 65)
        case .drywall: SoundLoss(lowDecibels: 20, highDecibels: 35)
        case .glass: SoundLoss(lowDecibels: 22, highDecibels: 35)
        case .wood: SoundLoss(lowDecibels: 18, highDecibels: 30)
        }
    }
}

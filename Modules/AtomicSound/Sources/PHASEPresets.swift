import PHASE

extension SoundRendering {
    var spatializationMode: PHASESpatializationMode {
        switch self {
        case .automatic: .automatic
        case .headphones: .alwaysUseBinaural
        case .speakers: .alwaysUseChannelBased
        }
    }
}

extension SoundReverb {
    var preset: PHASEReverbPreset {
        switch self {
        case .none: .none
        case .smallRoom: .smallRoom
        case .mediumRoom: .mediumRoom
        case .largeRoom: .largeRoom
        case .mediumChamber: .mediumChamber
        case .largeChamber: .largeChamber
        case .mediumHall: .mediumHall
        case .largeHall: .largeHall
        case .cathedral: .cathedral
        }
    }
}

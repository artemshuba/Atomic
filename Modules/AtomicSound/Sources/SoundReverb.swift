/// The room every positioned source is heard in. These are the system's presets, not a simulation of the scene.
public enum SoundReverb: Sendable, CaseIterable {
    case none
    case smallRoom
    case mediumRoom
    case largeRoom
    case mediumChamber
    case largeChamber
    case mediumHall
    case largeHall
    case cathedral
}

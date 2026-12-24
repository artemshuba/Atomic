/// The system's renderer behind an output. Tests replace it, so that none of them opens a device.
@MainActor
protocol SoundBackend: AnyObject {
    func start() throws
    func pause()
    func stop()
    func add(_ source: SoundSource) throws
    func remove(_ source: SoundSource)
    /// Passes the poses and settings of one frame.
    func update(_ output: SoundOutput)
}

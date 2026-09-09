/// Keeps teardown unconditional while native capture determines whether companions are useful.
@MainActor
enum CaptureFollowUp {
    static func run(nativeTermination: String, capture: () async throws -> Void,
                    teardown: () -> Void) async rethrows {
        defer { teardown() }
        // Missing native evidence already rejects this attempt. Do not spend another 100 cycles
        // rendering offscreen after occlusion, setup failure or a stalled display. The explicit
        // --offscreen-output mode remains available for independent image/memory diagnosis.
        guard nativeTermination == "capture-complete" else { return }
        try await capture()
    }
}

import Testing

@Suite("Demo App Smoke Tests")
struct AtomicDemoAppTests {
    @Test("Demo app test target builds")
    func demoAppTestTargetBuilds() {
        #expect(true)
    }
}

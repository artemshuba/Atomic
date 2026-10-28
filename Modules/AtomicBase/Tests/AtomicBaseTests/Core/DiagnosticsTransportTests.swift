import XCTest
@testable import AtomicBase

// Note: these tests are intentionally NOT @MainActor. The client's send() is blocking; running it on
// a background queue while wait(for:) spins the main runloop lets the endpoint's @MainActor handler
// execute. Calling send() on the main thread would deadlock against that handler.
final class DiagnosticsTransportTests: XCTestCase {
    private func socketPath() -> String {
        // Unix socket paths are length-limited (~104), so keep it short and in /tmp.
        "/tmp/atomic-diag-\(ProcessInfo.processInfo.globallyUniqueString.prefix(8)).sock"
    }

    func testRoundTripThroughTheMainActorHandler() throws {
        let path = socketPath()
        let endpoint = DiagnosticsEndpoint(socketPath: path, token: "secret") { request in
            Data(("pong:" + String(decoding: request, as: UTF8.self)).utf8)
        }
        try endpoint.start()
        defer { endpoint.stop() }

        let done = expectation(description: "response")
        let response = ResponseBox()
        DispatchQueue.global().async {
            response.value = try? DiagnosticsClient.send(request: Data("ping".utf8), toSocketPath: path, token: "secret")
            done.fulfill()
        }
        wait(for: [done], timeout: 5)

        XCTAssertEqual(response.value, Data("pong:ping".utf8))
    }

    private final class ResponseBox: @unchecked Sendable {
        var value: Data?
    }

    private final class Flag: @unchecked Sendable {
        var value = false
    }

    func testWrongTokenIsRejected() throws {
        let path = socketPath()
        let handlerRan = Flag()
        let endpoint = DiagnosticsEndpoint(socketPath: path, token: "secret") { _ in
            handlerRan.value = true
            return Data("should-not-run".utf8)
        }
        try endpoint.start()
        defer { endpoint.stop() }

        let done = expectation(description: "response")
        let response = ResponseBox()
        DispatchQueue.global().async {
            response.value = try? DiagnosticsClient.send(request: Data("ping".utf8), toSocketPath: path, token: "WRONG")
            done.fulfill()
        }
        wait(for: [done], timeout: 5)

        XCTAssertEqual(response.value.map { String(decoding: $0, as: UTF8.self) }, #"{"error":"unauthorized"}"#)
        XCTAssertFalse(handlerRan.value, "the handler must not run for a bad token")
    }

    func testConnectToMissingEndpointThrows() {
        XCTAssertThrowsError(try DiagnosticsClient.send(request: Data("x".utf8), toSocketPath: socketPath(), token: "t")) { error in
            XCTAssertTrue(error is DiagnosticsTransportError)
        }
    }

    func testFramingRoundTripsBinaryPayload() throws {
        let path = socketPath()
        let payload = Data((0..<5000).map { UInt8($0 % 256) }) // > one read, arbitrary bytes
        let endpoint = DiagnosticsEndpoint(socketPath: path, token: "t") { request in request }
        try endpoint.start()
        defer { endpoint.stop() }

        let done = expectation(description: "response")
        let response = ResponseBox()
        DispatchQueue.global().async {
            response.value = try? DiagnosticsClient.send(request: payload, toSocketPath: path, token: "t")
            done.fulfill()
        }
        wait(for: [done], timeout: 5)

        XCTAssertEqual(response.value, payload)
    }
}

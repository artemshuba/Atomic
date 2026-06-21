import XCTest
@testable import AtomicBase

final class EventSourceTests: XCTestCase {
    private final class Probe {}

    func testSendDeliversValueToAllObserversInOrder() {
        let source = EventSource<Int>()
        var first: [Int] = []
        var second: [Int] = []
        let t1 = source.addObserver { first.append($0) }
        let t2 = source.addObserver { second.append($0) }

        source.send(7)
        source.send(9)

        XCTAssertEqual(first, [7, 9])
        XCTAssertEqual(second, [7, 9])
        withExtendedLifetime((t1, t2)) {}
    }

    func testCancelStopsDelivery() {
        let source = EventSource<Int>()
        var received: [Int] = []
        let token = source.addObserver { received.append($0) }

        source.send(1)
        token.cancel()
        source.send(2)

        XCTAssertEqual(received, [1])
        XCTAssertEqual(source.observerCount, 0)
    }

    func testDeallocatingSubscriptionRemovesObserver() {
        let source = EventSource<Void>()
        var token: EventSubscription? = source.addObserver {}
        XCTAssertEqual(source.observerCount, 1)

        token = nil
        XCTAssertEqual(source.observerCount, 0)
        _ = token
    }

    func testCancelIsIdempotent() {
        let source = EventSource<Void>()
        let token = source.addObserver {}
        token.cancel()
        token.cancel()
        XCTAssertEqual(source.observerCount, 0)
    }

    func testVoidConvenienceSend() {
        let source = EventSource<Void>()
        var count = 0
        let token = source.addObserver { count += 1 }
        source.send()
        source.send()
        XCTAssertEqual(count, 2)
        withExtendedLifetime(token) {}
    }

    // MARK: - Leak / lifetime

    func testObserverIsReleasedWhenSubscriptionCancelled() {
        let source = EventSource<Void>()
        weak var weakProbe: Probe?
        var token: EventSubscription?
        do {
            let probe = Probe()
            weakProbe = probe
            token = source.addObserver { [probe] in _ = probe } // strong capture
        }
        // The source retains the probe through the observer closure.
        XCTAssertNotNil(weakProbe)

        token = nil // releasing the subscription must remove the observer...
        XCTAssertNil(weakProbe) // ...and release everything it captured.
        _ = token
    }

    func testSourceDeinitReleasesObservers() {
        weak var weakProbe: Probe?
        var token: EventSubscription?
        do {
            var source: EventSource<Void>? = EventSource<Void>()
            let probe = Probe()
            weakProbe = probe
            token = source!.addObserver { [probe] in _ = probe }
            source = nil // source dies while the subscription is still alive
            _ = source
        }
        XCTAssertNil(weakProbe) // dropping the source drops its observers -> probe released
        withExtendedLifetime(token) {}
    }

    func testCancelAfterSourceDeinitDoesNotCrash() {
        var source: EventSource<Void>? = EventSource<Void>()
        let token = source!.addObserver {}
        source = nil
        token.cancel() // subscription holds the source weakly -> safe no-op
        _ = source
    }

    func testSubscriptionDoesNotRetainSource() {
        weak var weakSource: EventSource<Void>?
        var token: EventSubscription?
        do {
            let source = EventSource<Void>()
            weakSource = source
            token = source.addObserver {}
        }
        // The subscription captures the source weakly, so it must not keep it alive.
        XCTAssertNil(weakSource)
        withExtendedLifetime(token) {}
    }

    // MARK: - Reentrancy

    func testObserverCanCancelItselfDuringSend() {
        let source = EventSource<Void>()
        var token: EventSubscription?
        var fires = 0
        token = source.addObserver {
            fires += 1
            token?.cancel() // mutate the observer set mid-dispatch
        }

        source.send() // snapshot dispatch -> must not crash
        source.send() // observer already cancelled

        XCTAssertEqual(fires, 1)
        XCTAssertEqual(source.observerCount, 0)
    }
}

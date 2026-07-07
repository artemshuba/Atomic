import Foundation
import XCTest
@testable import AtomicBase

private final class AtomicLogRecordBox: @unchecked Sendable {
    private let lock = NSLock()
    private var records: [AtomicLogRecord] = []

    func append(_ record: AtomicLogRecord) {
        lock.lock()
        records.append(record)
        lock.unlock()
    }

    func snapshot() -> [AtomicLogRecord] {
        lock.lock()
        defer { lock.unlock() }
        return records
    }
}

final class AtomicLogTests: XCTestCase {
    func testLoggerPublishesToInProcessHub() {
        let box = AtomicLogRecordBox()
        let subscription = AtomicLogHub.subscribe { box.append($0) }
        let logger = AtomicLogger(subsystem: "AtomicBaseTests", category: "Test")

        logger.warning("hello 42")

        let records = box.snapshot()
        XCTAssertEqual(records.count, 1)
        XCTAssertEqual(records.first?.level, .warning)
        XCTAssertEqual(records.first?.category, "Test")
        XCTAssertEqual(records.first?.message, "hello 42")
        withExtendedLifetime(subscription) {}
    }
}

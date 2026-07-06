import Foundation
import OSLog
import os

public enum AtomicLogLevel: Sendable, Equatable {
    case debug
    case info
    case notice
    case warning
    case error
    case fault
}

public struct AtomicLogRecord: Sendable, Equatable {
    public let date: Date
    public let level: AtomicLogLevel
    public let category: String
    public let message: String

    public init(date: Date = Date(), level: AtomicLogLevel, category: String, message: String) {
        self.date = date
        self.level = level
        self.category = category
        self.message = message
    }
}

public final class AtomicLogSubscription: @unchecked Sendable {
    private let cancellation: @Sendable () -> Void

    init(cancellation: @escaping @Sendable () -> Void) {
        self.cancellation = cancellation
    }

    deinit {
        cancellation()
    }

    public func cancel() {
        cancellation()
    }
}

public enum AtomicLogHub {
    public typealias Handler = @Sendable (AtomicLogRecord) -> Void

    private struct State {
        var nextID: UInt64 = 0
        var subscribers: [UInt64: Handler] = [:]
    }

    private static let state = OSAllocatedUnfairLock(initialState: State())

    public static func subscribe(_ handler: @escaping Handler) -> AtomicLogSubscription {
        let id = state.withLock { state in
            let id = state.nextID
            state.nextID += 1
            state.subscribers[id] = handler
            return id
        }
        return AtomicLogSubscription {
            state.withLock { state in
                state.subscribers[id] = nil
            }
        }
    }

    public static func emit(_ record: AtomicLogRecord) {
        let handlers = state.withLock { Array($0.subscribers.values) }
        for handler in handlers {
            handler(record)
        }
    }
}

public struct AtomicLogger: Sendable {
    private let osLogger: Logger
    private let category: String

    public init(subsystem: String, category: String) {
        self.osLogger = Logger(subsystem: subsystem, category: category)
        self.category = category
    }

    public func debug(_ message: @autoclosure () -> String) {
        emit(.debug, message())
    }

    public func info(_ message: @autoclosure () -> String) {
        emit(.info, message())
    }

    public func notice(_ message: @autoclosure () -> String) {
        emit(.notice, message())
    }

    public func warning(_ message: @autoclosure () -> String) {
        emit(.warning, message())
    }

    public func error(_ message: @autoclosure () -> String) {
        emit(.error, message())
    }

    public func fault(_ message: @autoclosure () -> String) {
        emit(.fault, message())
    }

    private func emit(_ level: AtomicLogLevel, _ message: String) {
        switch level {
        case .debug:
            osLogger.debug("\(message, privacy: .public)")
        case .info:
            osLogger.info("\(message, privacy: .public)")
        case .notice:
            osLogger.notice("\(message, privacy: .public)")
        case .warning:
            osLogger.warning("\(message, privacy: .public)")
        case .error:
            osLogger.error("\(message, privacy: .public)")
        case .fault:
            osLogger.fault("\(message, privacy: .public)")
        }
        AtomicLogHub.emit(AtomicLogRecord(level: level, category: category, message: message))
    }
}

/// Centralized `os.Logger` factory for AtomicBase. The subsystem is
/// derived from the embedding host's bundle identifier so logs are attributed
/// to whichever app links the package (falling back to a neutral name in
/// contexts without a main bundle identifier, such as tests).
enum AtomicLog {
    static let subsystem = Bundle.main.bundleIdentifier ?? "AtomicBase"

    static func logger(_ category: String) -> AtomicLogger {
        AtomicLogger(subsystem: subsystem, category: category)
    }
}

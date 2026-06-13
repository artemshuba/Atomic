import Foundation
import OSLog

/// Centralized `os.Logger` factory for AtomicFoundation. The subsystem is
/// derived from the embedding host's bundle identifier so logs are attributed
/// to whichever app links the package (falling back to a neutral name in
/// contexts without a main bundle identifier, such as tests).
enum AtomicLog {
    static let subsystem = Bundle.main.bundleIdentifier ?? "AtomicFoundation"

    static func logger(_ category: String) -> Logger {
        Logger(subsystem: subsystem, category: category)
    }
}

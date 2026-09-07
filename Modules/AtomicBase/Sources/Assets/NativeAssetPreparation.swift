import Foundation

// atomic-feature: assets.native_preparation

/// One synchronous native decode/import at a time, shared by legacy and value-first entry points.
/// Actor hops preserve cancellation and TaskLocal containment without moving live scene state or
/// custom main-actor loaders. The closure cannot suspend/reenter, bounding simultaneous temporary
/// decoder memory. Queued requests check cancellation before opening files. Opaque I/O/decoders are
/// cooperative only at their boundaries; this queue does not promise preemptive cancellation.
actor NativeAssetPreparation {
    static let shared = NativeAssetPreparation()

    func run<Value: Sendable>(_ operation: @Sendable () throws -> Value) throws -> Value {
        try Task.checkCancellation()
        let value = try autoreleasepool(invoking: operation)
        try Task.checkCancellation()
        return value
    }
}
